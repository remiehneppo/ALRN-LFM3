from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import median
import gc
import time

import torch
from accelerate.utils import set_seed
from datasets import Dataset
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer
from trl.trainer.grpo_trainer import add_fused_lm_head

from ..common import digest, file_hash, read_json, write_json
from ..data import tokenizer_for
from ..model import adapter_parameters, environment, load_adapter, load_model, require_gpu, save_adapter
from . import scoring
from .data import split_rows
from .phase1 import (accuracy, free_metrics, journal, knockout, load_verified_selection,
                     score_cases, selections, variants_for)
from .runtime import Budget, checkpoint_step, provenance
from .scoring import paired, render_problem, reward, rollout, verify_completion

ROLLOUT_CAP = 1024
GROUP = 4
GROUPS = 256
PENALTY_START = 64
SAMPLING = {"temperature": .8, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}


def runtime():
    return {**environment(), "trl": version("trl"), "datasets": version("datasets"),
            "verifier_sha256": file_hash(Path(scoring.__file__)),
            "trainer_sha256": file_hash(Path(__file__))}


def primary_seed(cfg):
    return int(cfg["seeds"][0])


def smoke_variant(cfg):
    variants = variants_for(cfg)
    return next((v for v in ("alrn_kvshare", "alrn_mlp", "alrn") if v in variants), variants[-1])


def phase1_checkpoint(cfg, locked):
    seed = primary_seed(cfg)
    for stage in ("distill", "solver"):
        path = cfg["work_dir"] / f"{stage}-gate.json"
        if not path.exists():
            continue
        gate = read_json(path)
        if gate["provenance"] != locked:
            raise ValueError("Phase 1 gate provenance changed")
        if gate["passed"]:
            selected = selections(cfg, stage)
            paths = {f"{v}-{s}": str(p) for (v, s), p in selected.items()}
            if paths != gate["checkpoints"] or any(
                file_hash(Path(paths[key]) / "adapter.safetensors") != checksum
                for key, checksum in gate["checkpoint_sha256"].items()
            ) or set(paths) != set(gate["checkpoint_sha256"]):
                raise ValueError("Phase 1 gate checkpoint mismatch")
            winner = gate.get("winner_variant") or smoke_variant(cfg)
            return winner, selected[winner, seed]
    raise ValueError("GRPO is waiting for a passed Phase 1 gate")


def valid_checkpoints(path):
    checkpoints = sorted(path.glob("checkpoint-*/complete.json"), key=checkpoint_step)
    return [p.parent for p in checkpoints]


def branch_signature(locked, variant, source, rows, penalty, smoke):
    return dict(locked, runtime=runtime(), variant=variant,
                source_sha256=file_hash(source / "adapter.safetensors"),
                rows_sha256=digest(rows), penalty=penalty, smoke=smoke, groups=len(rows))


def checked_checkpoint(path, signature):
    marker = read_json(path / "complete.json")
    manifest = read_json(path / "manifest.json")
    if (marker["step"] != checkpoint_step(path)
            or any(file_hash(path / name) != sha for name, sha in marker["sha256"].items())
            or any(manifest.get(key) != value for key, value in signature.items())):
        raise ValueError(f"GRPO checkpoint content or provenance changed: {path}")
    return marker


def publish_branch_metrics(path, checkpoint, signature):
    marker = checked_checkpoint(checkpoint, signature)
    groups = [read_json(path / "rollout-groups" / f"{step:03}.json") for step in range(marker["step"])]
    logs = read_json(checkpoint / "trainer_state.json")["log_history"]
    write_json(path / "groups.json", groups)
    write_json(path / "metrics.json", {"provenance": signature, "step": marker["step"],
                                       **marker["measurements"],
                                       "step_seconds": [log["step_time"] for log in logs if "step_time" in log],
                                       "all_wrong_rate": sum(g["all_wrong"] for g in groups) / len(groups)})


class AdapterTrainer(GRPOTrainer):
    def __init__(self, cfg, variant, policy, source, args, dataset, tokenizer, reward_fn, metadata, budget):
        self.pilot_cfg, self.variant, self.metadata, self.budget = cfg, variant, metadata, budget
        # This version of TRL creates an unadapted reference when beta is nonzero at init.
        beta = args.beta
        args.beta = 0.0
        super().__init__(model=policy, args=args, train_dataset=dataset, processing_class=tokenizer,
                         reward_funcs=reward_fn)
        self.beta = args.beta = beta
        reference = load_model(cfg, variant).eval()
        load_adapter(reference, cfg, variant, source)
        reference.requires_grad_(False)
        add_fused_lm_head(reference, temperature=self.temperature, cast_lm_head_to_fp32=args.cast_lm_head_to_fp32)
        self.ref_model = self.accelerator.prepare_model(reference, evaluation_mode=True)
        self.group_rewards = None

    def create_optimizer(self, *args, **kwargs):
        optimizer = super().create_optimizer(*args, **kwargs)
        expected = {id(p) for p in adapter_parameters(self.model).values()}
        actual = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if expected != actual:
            raise ValueError("TRL optimizer must contain exactly the custom adapter and gate parameters")
        return optimizer

    def _generate_single_turn(self, *args, **kwargs):
        remaining = self.budget.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("GRPO budget exhausted")
        self.generation_config.max_time = remaining
        try:
            result = super()._generate_single_turn(*args, **kwargs)
        finally:
            self.generation_config.max_time = None
        if not self.budget.available():
            raise TimeoutError("GRPO budget reached during rollout")
        return result

    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        rewards = torch.tensor(self.group_rewards, device=self.model.device)
        torch.testing.assert_close(output["advantages"].reshape(-1), rewards - rewards.mean(),
                                   rtol=0, atol=1e-6)
        return output

    def _save(self, output_dir=None, state_dict=None):
        save_adapter(self.model, self.pilot_cfg, self.variant, Path(output_dir), self.metadata)

    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)
        path = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
        names = ("adapter.safetensors", "manifest.json", "optimizer.pt", "scheduler.pt",
                 "rng_state.pth", "trainer_state.json")
        write_json(path / "complete.json", {"step": self.state.global_step,
                                            "sha256": {name: file_hash(path / name) for name in names},
                                            "measurements": {"resumed_at": self.resumed_at,
                                                             "seconds": time.monotonic() - self.run_started,
                                                             "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                                             "peak_reserved_bytes": torch.cuda.max_memory_reserved()}})

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        path = Path(resume_from_checkpoint)
        checked_checkpoint(path, self.metadata)
        load_adapter(model if model is not None else self.model, self.pilot_cfg, self.variant, path)


def greedy_group(cfg, path, signature, model, tokenizer, rows, budget, *, prompt_key="prompt"):
    cap = int(cfg["long_cap"])

    def score(batch):
        return [dict(id=row["id"], family=row["family"], depth=row.get("depth"),
                     **rollout(model, tokenizer, dict(row, prompt=row[prompt_key]), cap,
                               deadline=budget.deadline)[0]) for row in batch]

    training, use_cache = model.training, model.config.use_cache
    model.eval()
    model.config.use_cache = True
    try:
        return journal(path, signature, ([r] for r in rows), score, budget)
    finally:
        model.train(training)
        model.config.use_cache = use_cache


class Boundaries(TrainerCallback):
    def __init__(self, budget, validation, stop_at):
        self.budget = budget
        self.validation, self.stop_at = validation, stop_at
        self.step_start = time.monotonic()

    def on_step_begin(self, args, state, control, **kwargs):
        self.step_start = time.monotonic()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        step = state.global_step
        if self.validation and step % 64 == 0:
            control.should_save = True
            # Save the update before validation. The branch driver finishes validation from the checkpoint.
            control.should_training_stop = True
        if step == self.stop_at or not self.budget.available(max(90, (time.monotonic() - self.step_start) * 1.2)):
            control.should_save = control.should_training_stop = True
        return control


def branch(cfg, variant, source, rows, path, locked, budget, *, penalty=False, smoke=False, stop_at=None):
    seed = primary_seed(cfg)
    maximum = len(rows)
    signature = branch_signature(locked, variant, source, rows, penalty, smoke)
    latest = valid_checkpoints(path)
    last = checked_checkpoint(latest[-1], signature)["step"] if latest else 0
    if last >= (stop_at or maximum):
        publish_branch_metrics(path, latest[-1], signature)
        return
    tokenizer = tokenizer_for(cfg)
    set_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    policy = load_model(cfg, variant)
    load_adapter(policy, cfg, variant, source)
    policy.config.use_cache = False
    dataset = Dataset.from_list([{"prompt": render_problem(tokenizer, row), "case_id": row["id"],
                                  "expected": row["answer"]} for row in rows])
    order = {row["id"]: i for i, row in enumerate(rows)}
    seen_groups = []

    def score(completion_ids, case_id, expected, trainer_state, **kwargs):
        step = trainer_state.global_step
        if len(case_id) != GROUP or len(set(case_id)) != 1 or order[case_id[0]] != step:
            raise ValueError(f"TRL group/order mismatch at step {step}: {case_id}")
        strength = .05 if penalty and (smoke or step >= PENALTY_START) else 0.0
        results = [verify_completion(tokenizer, ids, dict(id=case_id[0], family="gsm8k", answer=value),
                                     ROLLOUT_CAP) for ids, value in zip(completion_ids, expected, strict=True)]
        rewards = [reward(result, strength) for result in results]
        trainer.group_rewards = rewards
        record = {"group": step, "id": case_id[0], "lambda": strength, "rollouts": len(results),
                  "all_wrong": not any(rewards), "rewards": rewards,
                  "cap_hits": sum(r["stop_reason"] == "token_cap" for r in results)}
        seen_groups.append(record)
        write_json(path / "rollout-groups" / f"{step:03}.json", record)
        return rewards

    args = GRPOConfig(output_dir=str(path), max_steps=maximum, per_device_train_batch_size=1,
                      gradient_accumulation_steps=GROUP, steps_per_generation=GROUP, num_generations=GROUP,
                      max_completion_length=ROLLOUT_CAP, **SAMPLING,
                      num_iterations=1, learning_rate=5e-6, max_grad_norm=1.0, beta=.02,
                      loss_type="dr_grpo", scale_rewards=False, use_vllm=False, shuffle_dataset=False,
                      bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                      generation_kwargs={"use_cache": True},
                      seed=seed, data_seed=seed, logging_steps=1, save_steps=1 if smoke else 32,
                      report_to=[], remove_unused_columns=False, disable_tqdm=True)
    trainer = AdapterTrainer(cfg, variant, policy, source, args, dataset, tokenizer, score, signature, budget)
    trainer.add_callback(Boundaries(budget, not smoke, stop_at))
    trainer.run_started = time.monotonic()
    trainer.resumed_at = last
    try:
        trainer.train(resume_from_checkpoint=str(latest[-1]) if latest else None)
    except TimeoutError:
        print("GRPO stopped at GPU deadline; rerun resumes the last complete checkpoint", flush=True)
    torch.cuda.synchronize()
    progress = trainer.state.global_step
    if progress < last or [g["group"] for g in seen_groups if g["group"] < progress] != list(range(last, progress)):
        raise ValueError("TRL optimizer groups do not match rollout groups")
    checkpoints = valid_checkpoints(path)
    if checkpoints:
        publish_branch_metrics(path, checkpoints[-1], signature)
    del trainer, policy
    gc.collect()
    torch.cuda.empty_cache()


def run_smoke(cfg, budget, locked):
    seed = primary_seed(cfg)
    variant = smoke_variant(cfg)
    source = cfg["work_dir"] / "phase1-smoke" / variant / str(seed) / "step-1"
    phase1 = read_json(cfg["work_dir"] / "phase1-smoke" / "metrics.json")
    if phase1["provenance"] != locked or phase1["environment"] != environment():
        raise ValueError("Phase 1 smoke must pass with the current locked data and CUDA environment")
    root = cfg["work_dir"] / "grpo-smoke"
    rows = split_rows(cfg, "grpo_probe")[:2]
    branch(cfg, variant, source, rows, root, locked, budget, penalty=True, smoke=True, stop_at=1)
    if not (root / "checkpoint-1" / "complete.json").exists():
        raise RuntimeError("GRPO did not produce the first complete GPU checkpoint")
    branch(cfg, variant, source, rows, root, locked, budget, penalty=True, smoke=True)
    metrics = read_json(root / "metrics.json")
    groups = read_json(root / "groups.json")
    if metrics["resumed_at"] != 1 or metrics["step"] != 2 or not (root / "checkpoint-2" / "complete.json").exists():
        raise RuntimeError("GRPO rollout/update/resume smoke is incomplete")
    if [g["id"] for g in groups] != [r["id"] for r in rows] or any(g["rollouts"] != GROUP for g in groups):
        raise RuntimeError("GRPO smoke did not advance through the next locked group")
    weights = [file_hash(checkpoint / "adapter.safetensors")
               for checkpoint in (source, root / "checkpoint-1", root / "checkpoint-2")]
    if len(set(weights)) != 3:
        raise RuntimeError("GRPO smoke did not update adapter tensors at both steps")
    result = {"passed": True, "variant": variant, "runtime": runtime(), "provenance": locked,
              "groups": groups, "metrics": metrics}
    write_json(root / "compatibility.json", result)


def run_probe(cfg, budget, locked, variant, source, probe_dir, *, exploratory=False):
    seed = primary_seed(cfg)
    set_seed(seed)
    tokenizer = tokenizer_for(cfg)
    model = load_model(cfg, variant).eval()
    load_adapter(model, cfg, variant, source)
    rows = split_rows(cfg, "grpo_probe")
    signature = dict(locked, variant=variant, reference=file_hash(source / "adapter.safetensors"), runtime=runtime())

    def score(batch):
        result = []
        for row in batch:
            # Per-prompt seed makes interrupted and resumed probe rollouts identical.
            set_seed(seed + ordinality[row["id"]])
            rollouts = rollout(model, tokenizer, row, ROLLOUT_CAP, sampling=SAMPLING, copies=GROUP,
                               deadline=budget.deadline)
            result.append({"id": row["id"], "rollouts": rollouts})
        return result

    ordinality = {row["id"]: i for i, row in enumerate(rows)}
    results = journal(probe_dir, signature, ([r] for r in rows), score, budget)
    if results is None:
        return
    mixed = sum(0 < sum(c["correct"] for c in r["rollouts"]) < GROUP for r in results)
    cap_rate = sum(c["stop_reason"] == "token_cap" for r in results for c in r["rollouts"]) / (32 * GROUP)
    write_json(probe_dir / "gate.json", {
        "passed": mixed >= 8 and cap_rate < .5,
        "exploratory": exploratory,
        "variant": variant,
        "mixed_groups": mixed,
        "cap_rate": cap_rate,
        "provenance": signature,
    })


def compare_accuracy(cfg, left, right):
    seed = primary_seed(cfg)

    def by_id(rows):
        return {(seed, r["id"]): r for r in rows}

    return paired(by_id(left), by_id(right), "correct", cfg["bootstrap_draws"], cfg["data_seed"])


def compare_thinking(cfg, left, right):
    accuracy_delta = compare_accuracy(cfg, left, right)
    by_id = {row["id"]: row for row in right}
    common = [(row["thinking_tokens"], by_id[row["id"]]["thinking_tokens"])
              for row in left if row["correct"] and by_id[row["id"]]["correct"]]
    baseline = median(b for a, b in common) if common else 0
    reduction = 1 - median(a for a, b in common) / baseline if baseline else None
    return {"shared_correct": len(common), "thinking_reduction": reduction, "accuracy": accuracy_delta}


def selection_steps():
    return range(PENALTY_START + 64, GROUPS + 1, 64)


def pick_branch_checkpoint(candidates, *, penalty):
    eligible = [c for c in candidates if c["eligible"]]
    if not eligible:
        return None
    if penalty:
        return min(eligible, key=lambda r: (r["correct_median_thinking"], r["step"]))
    return min(eligible, key=lambda r: (-r["accuracy"], r["step"]))


def validate_branch(cfg, budget, locked, variant, source, root, path, train_rows, penalty):
    tokenizer = tokenizer_for(cfg)
    rows = split_rows(cfg, "grpo_validation")
    signature = branch_signature(locked, variant, source, train_rows, penalty, False)
    candidates = [p for p in valid_checkpoints(path) if checkpoint_step(p) in selection_steps()]
    if not candidates:
        return False
    model = load_model(cfg, variant).eval()
    load_adapter(model, cfg, variant, source)
    base = greedy_group(cfg, root / "grpo-validation-base", dict(locked, runtime=runtime(),
                        checkpoint=file_hash(source / "adapter.safetensors")), model, tokenizer, rows, budget)
    if base is None:
        return False
    evaluated = []
    for checkpoint in candidates:
        checked_checkpoint(checkpoint, signature)
        load_adapter(model, cfg, variant, checkpoint)
        results = greedy_group(cfg, checkpoint / "validation", dict(locked, runtime=runtime(),
                               checkpoint=file_hash(checkpoint / "adapter.safetensors")), model, tokenizer, rows, budget)
        if results is None:
            return False
        comparison = compare_accuracy(cfg, results, base)
        valid_correct = [r["thinking_tokens"] for r in results if r["correct"]]
        metrics = {**free_metrics(results), "comparison": comparison, "checkpoint": str(checkpoint),
                   "eligible": comparison["ci95"][0] >= -.02 and bool(valid_correct),
                   "correct_median_thinking": median(valid_correct) if valid_correct else None,
                   "step": checkpoint_step(checkpoint)}
        write_json(checkpoint / "validation" / "metrics.json", metrics)
        evaluated.append(metrics)
    best = pick_branch_checkpoint(evaluated, penalty=penalty)
    if best is not None:
        write_json(path / "selected.json", {**best, "eligible": True, "provenance": signature,
                                           "checkpoint_sha256": file_hash(Path(best["checkpoint"]) / "adapter.safetensors")})
    else:
        write_json(path / "selected.json", {"eligible": False, "provenance": signature, "candidates": evaluated})
    return True


def _stratified_ood(rows, per_stratum=12):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["family"], row["depth"]].append(row)
    return [row for key in sorted(buckets) for row in buckets[key][:per_stratum]]


def evaluate_grpo(cfg, budget, locked, variant, source, root, *, exploratory=False):
    seed = primary_seed(cfg)
    paths = {"phase1": source}
    training = split_rows(cfg, "grpo_train")[:GROUPS]
    steps = {}
    complete = True
    for name in ("correctness", "length"):
        selected = root / name / "selected.json"
        if not selected.exists():
            return
        info = read_json(selected)
        if not info.get("eligible", True):
            write_json(root / "gate.json", {
                "passed": False, "exploratory": exploratory, "status": "chưa đủ bằng chứng",
                "seed": seed, "variant": variant, "provenance": locked,
                "reason": f"No eligible checkpoint for GRPO branch {name}",
            })
            return
        paths[name] = Path(info["checkpoint"])
        signature = branch_signature(locked, variant, source, training, name == "length", False)
        step = checked_checkpoint(paths[name], signature)["step"]
        if (step not in selection_steps() or step != info["step"] or info["provenance"] != signature
                or file_hash(paths[name] / "adapter.safetensors") != info["checkpoint_sha256"]):
            raise ValueError(f"GRPO selection changed: {selected}")
        steps[name] = step
        last = root / name / f"checkpoint-{GROUPS}"
        if (last / "complete.json").exists():
            checked_checkpoint(last, signature)
        else:
            complete = False
    tokenizer = tokenizer_for(cfg)
    model = load_model(cfg, variant).eval()
    metrics = {}
    gsm = {}
    ood = {}
    ood_greedy = {}
    ood_subset = _stratified_ood(split_rows(cfg, "ood"), per_stratum=12)
    for mode, checkpoint in paths.items():
        load_adapter(model, cfg, variant, checkpoint)
        knockout(model, cfg, "full")
        signature = dict(locked, variant=variant, runtime=runtime(),
                         checkpoint=file_hash(checkpoint / "adapter.safetensors"))
        path = root / "evaluation" / mode
        metrics[mode] = {}
        for split in ("gsm_test", "svamp", "bbh"):
            results = greedy_group(cfg, path / split, signature, model, tokenizer, split_rows(cfg, split), budget)
            if results is None:
                return
            metrics[mode][split] = free_metrics(results)
            if split == "gsm_test":
                gsm[mode] = results
        rows = split_rows(cfg, "ood")
        for intervention in ("full", "identity", "zero"):
            knockout(model, cfg, intervention)
            tag = "alrn" if intervention == "full" else intervention
            scored = journal(path / f"ood-{tag}", dict(signature, intervention=tag),
                             (rows[i:i + 16] for i in range(0, len(rows), 16)),
                             lambda batch: score_cases(model, tokenizer, batch), budget)
            if scored is None:
                return
            metrics[mode][f"ood-{tag}"] = accuracy(scored)
            ood[mode, tag] = {(seed, r["id"]): r for r in scored}

            greedy_ood = greedy_group(
                cfg, path / f"ood-greedy-{tag}",
                dict(signature, intervention=tag, cap=cfg["long_cap"]),
                model, tokenizer, ood_subset, budget, prompt_key="multi_prompt",
            )
            if greedy_ood is None:
                return
            metrics[mode][f"ood-greedy-{tag}"] = free_metrics(greedy_ood)
            ood_greedy[mode, tag] = greedy_ood
    final = gsm["length"]
    selected_comparison = compare_thinking(cfg, final, gsm["correctness"])
    matched = None
    matched_checkpoint = root / "correctness" / f"checkpoint-{steps['length']}"
    if steps["length"] == steps["correctness"]:
        matched = selected_comparison
    elif (matched_checkpoint / "complete.json").is_file():
        checked_checkpoint(matched_checkpoint, branch_signature(locked, variant, source, training, False, False))
        load_adapter(model, cfg, variant, matched_checkpoint)
        knockout(model, cfg, "full")
        same_step = greedy_group(
            cfg, root / "evaluation" / "correctness-matched" / str(steps["length"]),
            dict(locked, variant=variant, runtime=runtime(),
                 checkpoint=file_hash(matched_checkpoint / "adapter.safetensors")),
            model, tokenizer, split_rows(cfg, "gsm_test"), budget)
        if same_step is None:
            return
        matched = compare_thinking(cfg, final, same_step)
    comparisons = {"phase1": compare_accuracy(cfg, final, gsm["phase1"]),
                   "correctness": selected_comparison["accuracy"]}
    ood_comparisons = {}
    for mode in paths:
        current = ood[mode, "alrn"]
        ood_comparisons[mode] = {
            "full_minus_identity": paired(current, ood[mode, "identity"], "state",
                                          cfg["bootstrap_draws"], cfg["data_seed"]),
            "full_minus_zero": paired(current, ood[mode, "zero"], "state",
                                      cfg["bootstrap_draws"], cfg["data_seed"]),
            "full_minus_phase1": paired(current, ood["phase1", "alrn"], "state",
                                        cfg["bootstrap_draws"], cfg["data_seed"]),
            "multi_full_minus_identity": paired(current, ood[mode, "identity"], "multi",
                                                cfg["bootstrap_draws"], cfg["data_seed"]),
            "greedy_full_minus_identity": compare_accuracy(cfg, ood_greedy[mode, "alrn"], ood_greedy[mode, "identity"]),
            "greedy_full_minus_zero": compare_accuracy(cfg, ood_greedy[mode, "alrn"], ood_greedy[mode, "zero"]),
        }
    reduction = selected_comparison["thinking_reduction"]
    passed = bool(complete and matched and reduction is not None and reduction >= .1
                  and matched["thinking_reduction"] is not None and matched["thinking_reduction"] >= .1
                  and matched["accuracy"]["ci95"][0] >= -.02
                  and all(value["ci95"][0] >= -.02 for value in comparisons.values()))
    status = "exploratory" if (exploratory or not complete) and not passed else ("passed" if passed else "chưa đủ bằng chứng")
    write_json(root / "gate.json", {"passed": passed, "exploratory": exploratory, "status": status,
                                    "seed": seed, "variant": variant, "provenance": locked,
                                    "shared_correct": selected_comparison["shared_correct"], "thinking_reduction": reduction,
                                    "selected_steps": steps, "matched_step": matched,
                                    "comparisons": comparisons, "ood_comparisons": ood_comparisons,
                                    "metrics": metrics})


def run(cfg, *, smoke, probe, evaluate, exploratory_variant=None):
    require_gpu()
    locked = provenance(cfg)
    if smoke:
        with Budget(cfg, "smoke") as budget:
            run_smoke(cfg, budget, locked)
        return
    exploratory = exploratory_variant is not None
    compat = read_json(cfg["work_dir"] / "grpo-smoke" / "compatibility.json")
    if exploratory:
        sel = load_verified_selection(cfg, exploratory_variant, primary_seed(cfg), allow_source_drift=True)
        variant, source = exploratory_variant, sel["checkpoint"]
        if (not compat["passed"]
                or compat["provenance"]["config_sha256"] != locked["config_sha256"]
                or compat["provenance"]["manifest_sha256"] != locked["manifest_sha256"]
                or compat["runtime"]["trl"] != runtime()["trl"]):
            raise ValueError("Run the pinned TRL compatibility smoke on this config/data first")
        base_root = cfg["work_dir"] / "grpo-exploratory" / variant
        probe_dir = base_root / "grpo-probe"
        grpo_root = base_root
        val_base_root = base_root
    else:
        variant, source = phase1_checkpoint(cfg, locked)
        if not compat["passed"] or compat["runtime"] != runtime() or compat["provenance"] != locked:
            raise ValueError("Run the pinned TRL compatibility smoke first")
        probe_dir = cfg["work_dir"] / "grpo-probe"
        grpo_root = cfg["work_dir"] / "grpo"
        val_base_root = cfg["work_dir"]
    if probe:
        with Budget(cfg, "train") as budget:
            run_probe(cfg, budget, locked, variant, source, probe_dir, exploratory=exploratory)
        return
    gate = read_json(probe_dir / "gate.json")
    expected = dict(locked, variant=variant, reference=file_hash(source / "adapter.safetensors"), runtime=runtime())
    if not gate["passed"] or gate["provenance"] != expected:
        raise ValueError("GRPO mixed-reward probe gate has not passed")
    if evaluate:
        with Budget(cfg, "evaluation") as budget:
            evaluate_grpo(cfg, budget, locked, variant, source, grpo_root, exploratory=exploratory)
        return
    rows = split_rows(cfg, "grpo_train")[:GROUPS]
    with Budget(cfg, "train") as budget:
        for name in ("correctness", "length"):
            path = grpo_root / name
            while budget.available(90):
                checkpoints = valid_checkpoints(path)
                step = checkpoint_step(checkpoints[-1]) if checkpoints else 0
                if step in selection_steps() and not validate_branch(cfg, budget, locked, variant, source,
                                                                     val_base_root, path, rows,
                                                                     penalty=name == "length"):
                    return
                if step == len(rows):
                    break
                branch(cfg, variant, source, rows, path, locked, budget, penalty=name == "length")
                progress = valid_checkpoints(path)
                if not progress or checkpoint_step(progress[-1]) <= step:
                    return
