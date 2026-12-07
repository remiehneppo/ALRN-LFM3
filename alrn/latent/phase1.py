from collections import defaultdict
from contextlib import closing
import gc
import json
from pathlib import Path
import random
import sqlite3
import time

import numpy as np
import torch
from accelerate.utils import set_seed
from transformers import get_linear_schedule_with_warmup

from ..common import canonical, digest, file_hash, read_json, read_rows, write_json, write_rows
from ..data import render, tokenizer_for, training_example
from ..model import (LOOPED_VARIANTS, adapter_parameters, bypass_adapters, capture_router_features,
                     collect_gate_traces, environment, gate_stats, get_router, load_adapter, load_model,
                     record_router_decisions, require_gpu, save_adapter, set_active_loops, set_knockout,
                     set_use_router)
from ..train import optimizer_for
from .data import forbidden_prompts, split_rows, split_size, stream, summary
from .runtime import checkpoint_step, provenance, verify_checkpoint_sha
from .scoring import paired, rollout

VARIANTS = ("b3", "alrn", "identity")
TASK_FIELDS = {
    "state": ("state_prompt", "state"),
    "answer": ("final_prompt", "answer"),
    "multi": ("multi_prompt", "answer"),
}


def variants_for(cfg):
    return tuple(cfg.get("variants", VARIANTS))


def knockout(model, cfg, mode):
    set_knockout(model, cfg, mode)


def answer_inputs(tokenizer, prompt, answer, *, include_eos=True):
    batch = training_example(tokenizer, prompt, answer)
    ids, labels = batch["input_ids"], batch["labels"]
    indices = [
        i - 1 for i, label in enumerate(labels)
        if label != -100 and (include_eos or label != tokenizer.eos_token_id)
    ]
    if not indices or min(indices) < 0:
        raise ValueError("Missing supervised answer tokens")
    return ids, indices, [ids[i + 1] for i in indices]


def logits_for(model, example):
    ids, indices, targets = example
    logits = model(input_ids=torch.tensor([ids], device=model.device), use_cache=False,
                   logits_to_keep=torch.tensor(indices, device=model.device)).logits[0]
    return logits.float(), torch.tensor(targets, device=model.device)


def loss_for(model, tokenizer, row, task):
    try:
        prompt_key, target_key = TASK_FIELDS[task]
        logits, labels = logits_for(model, answer_inputs(tokenizer, row[prompt_key], row[target_key], include_eos=True))
        return torch.nn.functional.cross_entropy(logits, labels)
    except (KeyError, ValueError) as error:
        raise ValueError(f"Invalid solver example {row.get('id')}") from error


def _cot_anchor_row(tokenizer, row, max_len=256):
    prompt_str = render(tokenizer, row["prompt"] + "\nAfter thinking, give only the final answer.")
    reasoning = row["solution"].split("####", 1)[0].strip()
    full_str = f"{prompt_str}{reasoning}</think>\n{row['answer']}{tokenizer.eos_token}"
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    ids = tokenizer.encode(full_str, add_special_tokens=False)[:max_len]
    if len(ids) < 2:
        raise ValueError(f"Truncated CoT anchor row too short: {row['id']}")
    cot_start = min(max(0, len(prompt_ids) - 1), len(ids) - 2)
    return {"id": f"cot-{row['id']}", "family": "cot_anchor", "tokens": ids, "cot_start": cot_start}


def _router_loss(router, z6, *, pos_indices=None, target_run, target_multi=None, target_extra=None):
    feats = z6[:, pos_indices, :] if pos_indices is not None else z6
    logit_run, logit_multi, raw_extra = router(feats)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logit_run, torch.full_like(logit_run, float(target_run)))
    if target_multi is not None:
        loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(
            logit_multi, torch.full_like(logit_multi, float(target_multi)),
        )
    if target_extra is not None:
        loss = loss + torch.nn.functional.smooth_l1_loss(raw_extra, torch.full_like(raw_extra, float(target_extra)))
    return loss


def _summarize_routed(recorded, *, last_token_only):
    if not recorded:
        return None
    vals = [t[:, -1].reshape(-1) if last_token_only else t.reshape(-1) for t in recorded]
    flat = torch.cat(vals, dim=0).tolist()
    if not flat:
        return None
    counts = {}
    for k in flat:
        key = str(int(k))
        counts[key] = counts.get(key, 0) + 1
    return {"mean_T": sum(flat) / len(flat), "dist": dict(sorted(counts.items(), key=lambda kv: int(kv[0])))}


def _train_loops(cfg, seed, step, row, task):
    max_loops = int(cfg.get("max_extra_loops", 1))
    need = 1 if task == "state" else min(max_loops, row["depth"] - 1)
    if cfg.get("train_loop_schedule", "matched") != "overshoot":
        return need
    train_max = int(cfg.get("train_max_loops", max_loops))
    if need >= train_max:
        return train_max
    rng = random.Random(f"{cfg['data_seed']}:{seed}:{step}:{row['id']}:{task}")
    return need if rng.random() < 0.5 else rng.randint(need + 1, train_max)


def _summarize_step_traces(adapters, loops=None):
    if not adapters or not adapters[0].last_step_betas:
        return []
    total = len(adapters[0].last_step_betas)
    stride = loops if loops is not None and loops > 0 else total
    if total % stride != 0:
        stride = total
    summary = []
    for t in range(stride):
        vals = [float(a.last_step_betas[pos]) for a in adapters for pos in range(t, len(a.last_step_betas), stride)]
        summary.append(sum(vals) / len(vals))
    return summary


def _mean_beta_tensor(adapters):
    betas = [b for a in adapters for b in a.last_step_betas]
    if not betas:
        return None
    return sum(betas) / len(betas)


def anchor_kl_nll_and_beta(model, row, *, keep_grad=False):
    tokens = row["tokens"]
    example = (tokens, list(range(len(tokens) - 1)), tokens[1:])
    with bypass_adapters(model):
        with torch.no_grad():
            base, _ = logits_for(model, example)
    with collect_gate_traces(model, keep_grad=keep_grad) as adapters:
        student, labels = logits_for(model, example)
        if keep_grad:
            beta_mean = _mean_beta_tensor(adapters)
            beta_by_step = None
        else:
            beta_by_step = _summarize_step_traces(adapters)
            beta_mean = (sum(beta_by_step) / len(beta_by_step)) if beta_by_step else None
    kl_loss = torch.nn.functional.kl_div(
        student.log_softmax(dim=-1),
        base.softmax(dim=-1),
        reduction="batchmean",
    )
    nll = torch.nn.functional.cross_entropy(student, labels)
    return kl_loss, nll, beta_mean, beta_by_step


def anchor_kl_and_nll(model, row):
    tokens = row["tokens"]
    example = (tokens, list(range(len(tokens) - 1)), tokens[1:])
    with bypass_adapters(model):
        with torch.no_grad():
            base, _ = logits_for(model, example)
    student, labels = logits_for(model, example)
    kl_loss = torch.nn.functional.kl_div(
        student.log_softmax(dim=-1),
        base.softmax(dim=-1),
        reduction="batchmean",
    )
    nll = torch.nn.functional.cross_entropy(student, labels)
    return kl_loss, nll


@torch.inference_mode()
def evaluate_anchor_retention(model, anchors):
    if not anchors:
        return None
    kls, nlls, beta_means, step_lists = [], [], [], []
    for row in anchors:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
            kl_val, nll_val, beta_mean, beta_steps = anchor_kl_nll_and_beta(model, row, keep_grad=False)
        kls.append(float(kl_val.item()))
        nlls.append(float(nll_val.item()))
        if beta_mean is not None:
            beta_means.append(float(beta_mean))
        if beta_steps:
            step_lists.append(beta_steps)
    out = {"anchor_kl": sum(kls) / len(kls), "anchor_nll": sum(nlls) / len(nlls)}
    if beta_means:
        out["anchor_beta_mean"] = sum(beta_means) / len(beta_means)
    if step_lists:
        width = min(len(s) for s in step_lists)
        out["anchor_beta_by_step"] = [sum(s[t] for s in step_lists) / len(step_lists) for t in range(width)]
    return out


@torch.inference_mode()
def constrained(model, tokenizer, rows, *, targets=("state_prompt",)):
    results = []
    label_ids = {}
    prompts = []
    for row in rows:
        for label in row["labels"]:
            if label not in label_ids:
                ids = tokenizer.encode(label, add_special_tokens=False)
                if len(ids) != 1:
                    raise ValueError(f"Non-atomic state label {label} in {row['id']}")
                label_ids[label] = ids[0]
        for target in targets:
            prompt = render(tokenizer, row[target]) + "</think>"
            expected = row["state" if target == "state_prompt" else "answer"]
            prompts.append((row, expected, tokenizer.encode(prompt, add_special_tokens=False)))
    for begin in range(0, len(prompts), 16):
        subset = prompts[begin:begin + 16]
        width = max(len(ids) for _, _, ids in subset)
        padded = [[tokenizer.pad_token_id] * (width - len(ids)) + ids for _, _, ids in subset]
        mask = [[0] * (width - len(ids)) + [1] * len(ids) for _, _, ids in subset]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
            logits = model(input_ids=torch.tensor(padded, device=model.device),
                           attention_mask=torch.tensor(mask, device=model.device),
                           use_cache=False, logits_to_keep=1).logits[:, 0]
        for (row, expected, _), output in zip(subset, logits, strict=True):
            output = output[[label_ids[label] for label in row["labels"]]]
            results.append(row["labels"][output.argmax().item()] == expected)
    return results


def score_cases(model, tokenizer, rows):
    targets = ("state_prompt", "final_prompt", "multi_prompt")
    hits = constrained(model, tokenizer, rows, targets=targets)
    return [dict(id=row["id"], family=row["family"], depth=row["depth"],
                 state=hits[3 * i], answer=hits[3 * i + 1], multi=hits[3 * i + 2]) for i, row in enumerate(rows)]


def _trace_constrained_betas(model, tokenizer, rows, target, loops):
    with collect_gate_traces(model.eval(), keep_grad=False) as adapters:
        constrained(model.eval(), tokenizer, rows, targets=(target,))
        return _summarize_step_traces(adapters, loops=loops)


def _trace_routed_eval(model, tokenizer, rows, target):
    with record_router_decisions(model.eval()) as recorded:
        constrained(model.eval(), tokenizer, rows, targets=(target,))
        return _summarize_routed(recorded, last_token_only=True)


def _trace_routed_anchors(model, anchors):
    if not anchors:
        return None
    with record_router_decisions(model.eval()) as recorded:
        evaluate_anchor_retention(model.eval(), anchors)
        return _summarize_routed(recorded, last_token_only=False)


def _validate_solver(
    model,
    tokenizer,
    rows,
    cfg,
    *,
    anchor_val=None,
    base_anchor_nll=None,
    cot_anchor_val=None,
    base_cot_nll=None,
):
    max_loops = int(cfg.get("max_extra_loops", 1))
    overshoot = cfg.get("train_loop_schedule", "matched") == "overshoot"
    train_max = int(cfg.get("train_max_loops", max_loops))
    has_router = get_router(model, cfg) is not None
    state_beta_steps = []
    multi_beta_steps = []
    val_state_routing = None
    val_multi_routing = None
    anchor_routing = None
    cot_routing = None
    if has_router:
        set_use_router(model, cfg, True)
        with record_router_decisions(model.eval()) as state_rec:
            state_hits = constrained(model.eval(), tokenizer, rows, targets=("state_prompt",))
            val_state_routing = _summarize_routed(state_rec, last_token_only=True)
        with record_router_decisions(model.eval()) as multi_rec:
            multi_hits = constrained(model.eval(), tokenizer, rows, targets=("multi_prompt",))
            val_multi_routing = _summarize_routed(multi_rec, last_token_only=True)
    elif overshoot:
        set_active_loops(model, cfg, train_max)
        state_loops = multi_loops = train_max
        state_hits = constrained(model.eval(), tokenizer, rows, targets=("state_prompt",))
        state_beta_steps = _trace_constrained_betas(model, tokenizer, rows[:16], "state_prompt", state_loops)
        multi_hits = constrained(model.eval(), tokenizer, rows, targets=("multi_prompt",))
        multi_beta_steps = _trace_constrained_betas(model, tokenizer, rows[:16], "multi_prompt", multi_loops)
    else:
        if max_loops > 1:
            set_active_loops(model, cfg, 1)
        state_hits = constrained(model.eval(), tokenizer, rows, targets=("state_prompt",))
        if max_loops > 1:
            set_active_loops(model, cfg, max_loops)
        multi_hits = constrained(model.eval(), tokenizer, rows, targets=("multi_prompt",))
    state_acc = sum(state_hits) / len(state_hits)
    multi_acc = sum(multi_hits) / len(multi_hits)
    out = {
        "state_accuracy": state_acc,
        "multi_accuracy": multi_acc,
        "combined_accuracy": (state_acc + multi_acc) / 2,
        "gates": gate_stats(model, cfg),
    }
    if state_beta_steps:
        out["val_state_beta_by_step"] = state_beta_steps
    if multi_beta_steps:
        out["val_multi_beta_by_step"] = multi_beta_steps
    if val_state_routing:
        out["val_state_routing"] = val_state_routing
    if val_multi_routing:
        out["val_multi_routing"] = val_multi_routing
    if anchor_val:
        if has_router:
            with record_router_decisions(model.eval()) as anc_rec:
                ret = evaluate_anchor_retention(model.eval(), anchor_val)
                anchor_routing = _summarize_routed(anc_rec, last_token_only=False)
        else:
            ret = evaluate_anchor_retention(model.eval(), anchor_val)
        ratio = ret["anchor_nll"] / base_anchor_nll if base_anchor_nll else 1.0
        max_ratio = float(cfg.get("anchor_nll_max_ratio", 1.05))
        out.update(ret)
        out["anchor_nll_ratio"] = ratio
        out["retention_ok"] = ratio <= max_ratio
        if anchor_routing:
            out["anchor_routing"] = anchor_routing
    if cot_anchor_val:
        if has_router:
            with record_router_decisions(model.eval()) as cot_rec:
                cot_ret = evaluate_anchor_retention(model.eval(), cot_anchor_val)
                cot_routing = _summarize_routed(cot_rec, last_token_only=False)
        else:
            cot_ret = evaluate_anchor_retention(model.eval(), cot_anchor_val)
        out["cot_anchor_kl"] = cot_ret["anchor_kl"]
        out["cot_anchor_nll"] = cot_ret["anchor_nll"]
        out["cot_anchor_nll_ratio"] = cot_ret["anchor_nll"] / base_cot_nll if base_cot_nll else 1.0
        if cot_routing:
            out["cot_anchor_routing"] = cot_routing
    if has_router:
        set_use_router(model, cfg, False)
    return out


def save_training(model, cfg, variant, optimizer, scheduler, path, step, metadata, *, cursor=None, smoke_metrics=None):
    directory = path / f"step-{step}"
    save_adapter(model, cfg, variant, directory, {**metadata, "step": step})
    temp = directory / "resume.tmp"
    numpy_rng = list(np.random.get_state())
    numpy_rng[1] = numpy_rng[1].tolist()
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                "python_rng": random.getstate(), "numpy_rng": numpy_rng,
                "stream_position": step * cfg["batch_size"] if cursor is None else cursor}, temp)
    temp.replace(directory / "resume.pt")
    marker = {"step": step, "resume_sha256": file_hash(directory / "resume.pt")}
    if smoke_metrics is not None:
        marker["smoke_metrics"] = smoke_metrics
    write_json(directory / "complete.json", marker)


def resume_training(model, cfg, variant, optimizer, scheduler, path, metadata, *, cursors=None):
    markers = sorted(path.glob("step-*/complete.json"), key=checkpoint_step)
    if not markers:
        return 0
    marker = read_json(markers[-1])
    directory = markers[-1].parent
    manifest = load_adapter(model, cfg, variant, directory)
    if any(manifest.get(key) != value for key, value in metadata.items()):
        raise ValueError(f"Unmatched checkpoint: {directory}")
    if marker["resume_sha256"] != file_hash(directory / "resume.pt") or marker["step"] != manifest["step"]:
        raise ValueError(f"Invalid resume state: {directory}")
    state = torch.load(directory / "resume.pt", map_location="cpu", weights_only=True)
    expected_cursor = marker["step"] * cfg["batch_size"] if cursors is None else cursors[marker["step"]]
    if state["stream_position"] != expected_cursor:
        raise ValueError(f"Incorrect stream position: {directory}")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    if "python_rng" in state:
        random.setstate(state["python_rng"])
        numpy_rng = state["numpy_rng"]
        numpy_rng[1] = np.array(numpy_rng[1], dtype=np.uint32)
        np.random.set_state(tuple(numpy_rng))
    return marker["step"]


def setup(cfg, variant, seed, *, dropout=None):
    set_seed(seed)
    drop = cfg.get("bottleneck_dropout", 0.0) if dropout is None else dropout
    model = load_model({**cfg, "bottleneck_dropout": drop}, variant)
    model.config.use_cache = False
    model.activation_checkpointing_enable({"use_reentrant": False})
    return model, optimizer_for(model, cfg)


def update(
    model,
    optimizer,
    scheduler,
    cfg,
    examples,
    objective,
    *,
    anchor_row=None,
    anchor_rows=None,
    anchor_weight=0.0,
    anchor_beta_weight=0.0,
    router_loss_weight=1.0,
):
    model.train()
    total = 0.0
    for row in examples:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective(row)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss: {row['id']}")
        (loss / len(examples)).backward()
        total += loss.item() / len(examples)
    anchor_batch = list(anchor_rows) if anchor_rows is not None else ([anchor_row] if anchor_row is not None else [])
    router = get_router(model, cfg)
    if anchor_batch and (anchor_weight > 0 or anchor_beta_weight > 0 or router is not None):
        for a_row in anchor_batch:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with capture_router_features(model) as a_box:
                    if anchor_beta_weight > 0:
                        kl_loss, _, beta_mean, _ = anchor_kl_nll_and_beta(model, a_row, keep_grad=True)
                    else:
                        kl_loss, _ = anchor_kl_and_nll(model, a_row)
                        beta_mean = None
                    z6_anc = a_box.get("z6")
            weighted = anchor_weight * kl_loss
            if beta_mean is not None and anchor_beta_weight > 0:
                weighted = weighted + anchor_beta_weight * beta_mean
            if router is not None and z6_anc is not None and router_loss_weight > 0:
                if a_row.get("family") == "cot_anchor":
                    cot_pos = list(range(int(a_row.get("cot_start", 0)), z6_anc.shape[1]))
                    r_anc = _router_loss(
                        router, z6_anc, pos_indices=cot_pos,
                        target_run=1.0, target_multi=0.0, target_extra=0.0,
                    )
                else:
                    r_anc = _router_loss(router, z6_anc, target_run=0.0)
                weighted = weighted + router_loss_weight * r_anc
            weighted = weighted / len(anchor_batch)
            if not torch.isfinite(weighted):
                raise ValueError(f"Nonfinite anchor loss: {a_row['id']}")
            weighted.backward()
            total += float(weighted.item())
    gradient = torch.nn.utils.clip_grad_norm_(adapter_parameters(model).values(), cfg["clip"], error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return total, gradient.item()


def splits(cfg):
    return {name: split_rows(cfg, name) for name in ("validation", "test", "ood")}


def train(cfg, budget, *, smoke=False):
    require_gpu()
    locked = provenance(cfg)
    held = splits(cfg)
    forbidden = forbidden_prompts(held)
    validation = held["validation"]
    variants = variants_for(cfg)
    anchor_weight = float(cfg.get("anchor_kl_weight", 0.0))
    anchor_beta_weight = float(cfg.get("anchor_beta_weight", 0.0))
    cot_anchor_ratio = float(cfg.get("cot_anchor_ratio", 0.0))
    router_loss_weight = float(cfg.get("router_loss_weight", 1.0))
    anchors = split_rows(cfg, "anchor_train") if (anchor_weight > 0 or anchor_beta_weight > 0) else []
    anchor_val = split_rows(cfg, "anchor_validation")[:(4 if smoke else 32)] if (anchor_weight > 0 or anchor_beta_weight > 0) else []
    path = cfg["work_dir"] / ("phase1-smoke" if smoke else "solver")
    tokenizer = tokenizer_for(cfg)
    cot_anchors = [_cot_anchor_row(tokenizer, r) for r in split_rows(cfg, "grpo_train")] if cot_anchor_ratio > 0 else []
    cot_anchor_val = (
        [_cot_anchor_row(tokenizer, r) for r in split_rows(cfg, "grpo_validation")[:(4 if smoke else 16)]]
        if cot_anchor_ratio > 0 else []
    )
    statistics = {}
    if not smoke:
        smoke_path = cfg["work_dir"] / "phase1-smoke" / "metrics.json"
        smoke_result = read_json(smoke_path)
        if (smoke_result["provenance"] != locked or smoke_result["environment"] != environment()
                or set(smoke_result["variants"]) != set(variants)):
            raise ValueError("GPU smoke provenance changed")
    total_samples = split_size(cfg, "train")
    v3_objective = bool(cfg.get("multi_template_train", False))
    max_loops = int(cfg.get("max_extra_loops", 1))
    train_max_loops = int(cfg.get("train_max_loops", max_loops))
    anchor_loops = int(cfg.get("anchor_loops", train_max_loops))
    for seed in cfg["seeds"][:1] if smoke else cfg["seeds"]:
        rows = list(stream(cfg, "train", seed, forbidden))
        manifest = read_json(cfg["work_dir"] / "data" / "manifest.json")
        if summary(rows) != manifest["online"][str(seed)]:
            raise ValueError(f"Online stream differs at seed {seed}")
        for variant in variants:
            directory = path / variant / str(seed)
            metadata = {**locked, "environment": environment(), "seed": seed,
                        "stream_sha256": digest(rows), "smoke": smoke}
            if not smoke and (directory / "selected.json").exists():
                if read_json(directory / "selected.json")["provenance"] != metadata:
                    raise ValueError(f"Selection provenance changed: {directory}")
                continue
            if not budget.available(1):
                return
            torch.cuda.reset_peak_memory_stats()
            model, optimizer = setup(cfg, variant, seed)
            base_anchor_nll = None
            if anchor_val:
                with bypass_adapters(model):
                    base_anchor_nll = evaluate_anchor_retention(model.eval(), anchor_val)["anchor_nll"]
            base_cot_nll = None
            if cot_anchor_val:
                with bypass_adapters(model):
                    base_cot_nll = evaluate_anchor_retention(model.eval(), cot_anchor_val)["anchor_nll"]
            size = cfg["batch_size"]
            steps = 1 if smoke else total_samples // size
            scheduler = get_linear_schedule_with_warmup(optimizer, round(steps * cfg["warmup"]), steps)
            start = resume_training(model, cfg, variant, optimizer, scheduler, directory, metadata)
            estimate = 0.0 if smoke else smoke_result["variants"][variant]["step_seconds"]
            if not smoke:
                for marker in sorted(directory.glob("step-*/complete.json"), key=checkpoint_step):
                    step_number = read_json(marker)["step"]
                    metric = marker.parent / "validation.json"
                    if (step_number % 64 == 0 or step_number == steps) and not metric.exists():
                        if not budget.available():
                            return
                        load_adapter(model, cfg, variant, marker.parent)
                        val_metrics = _validate_solver(
                            model, tokenizer, validation, cfg,
                            anchor_val=anchor_val, base_anchor_nll=base_anchor_nll,
                            cot_anchor_val=cot_anchor_val, base_cot_nll=base_cot_nll,
                        )
                        write_json(metric, {"step": step_number, **val_metrics})
                if start:
                    resume_training(model, cfg, variant, optimizer, scheduler, directory, metadata)
            for step in range(start + 1, steps + 1):
                if not budget.available(estimate * 1.1):
                    if step - 1 > start and not (directory / f"step-{step - 1}" / "complete.json").exists():
                        save_training(model, cfg, variant, optimizer, scheduler, directory, step - 1, metadata)
                    return
                t0 = time.monotonic()
                second_task = "multi" if v3_objective else "answer"

                def objective(row):
                    router = get_router(model, cfg)
                    if router is not None:
                        set_use_router(model, cfg, False)
                    if max_loops > 1 or train_max_loops > 1:
                        set_active_loops(model, cfg, _train_loops(cfg, seed, step, row, "state"))
                    with capture_router_features(model) as state_box:
                        state_ex = answer_inputs(tokenizer, row["state_prompt"], row["state"], include_eos=True)
                        s_logits, s_labels = logits_for(model, state_ex)
                        l_state = torch.nn.functional.cross_entropy(s_logits, s_labels)
                        z6_state = state_box.get("z6")
                    if max_loops > 1 or train_max_loops > 1:
                        set_active_loops(model, cfg, _train_loops(cfg, seed, step, row, second_task))
                    with capture_router_features(model) as second_box:
                        s_field, s_target = TASK_FIELDS[second_task]
                        second_ex = answer_inputs(tokenizer, row[s_field], row[s_target], include_eos=True)
                        m_logits, m_labels = logits_for(model, second_ex)
                        l_second = torch.nn.functional.cross_entropy(m_logits, m_labels)
                        z6_second = second_box.get("z6")
                    total_loss = (l_state + l_second) / 2
                    if router is not None and z6_state is not None and z6_second is not None and router_loss_weight > 0:
                        r_state = _router_loss(
                            router, z6_state, pos_indices=[state_ex[1][0]],
                            target_run=1.0, target_multi=0.0,
                        )
                        r_second = _router_loss(
                            router, z6_second, pos_indices=[second_ex[1][0]],
                            target_run=1.0,
                            target_multi=1.0 if second_task == "multi" else 0.0,
                            target_extra=float(row["depth"] - 2) if second_task == "multi" else None,
                        )
                        total_loss = total_loss + router_loss_weight * (r_state + r_second) / 2
                    if max_loops > 1 or train_max_loops > 1:
                        set_active_loops(model, cfg, anchor_loops)
                    return total_loss

                if smoke and anchors and cot_anchors:
                    anchor_batch = [anchors[0], cot_anchors[0]]
                elif cot_anchors and (not anchors or step % 2 == 0):
                    idx = ((step // 2) - 1) if anchors else (step - 1)
                    anchor_batch = [cot_anchors[idx % len(cot_anchors)]]
                elif anchors:
                    idx = ((step - 1) // 2) if cot_anchors else (step - 1)
                    anchor_batch = [anchors[idx % len(anchors)]]
                else:
                    anchor_batch = []
                loss, grad = update(model, optimizer, scheduler, cfg,
                                    rows[(step - 1) * size:step * size], objective,
                                    anchor_rows=anchor_batch, anchor_weight=anchor_weight,
                                    anchor_beta_weight=anchor_beta_weight,
                                    router_loss_weight=router_loss_weight)
                torch.cuda.synchronize()
                seconds = time.monotonic() - t0
                estimate = max(estimate, seconds)
                if step % 64 == 0 or step == steps or not budget.available(estimate * 1.1):
                    measurements = {"step_seconds": seconds, "loss": loss, "gradient_norm": grad,
                                    "gates": gate_stats(model, cfg),
                                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                    "peak_reserved_bytes": torch.cuda.max_memory_reserved()} if smoke else None
                    save_training(model, cfg, variant, optimizer, scheduler, directory, step, metadata,
                                  smoke_metrics=measurements)
                if smoke:
                    break
                if step % 64 == 0 or step == steps:
                    if not budget.available():
                        return
                    val_metrics = _validate_solver(
                        model, tokenizer, validation, cfg,
                        anchor_val=anchor_val, base_anchor_nll=base_anchor_nll,
                        cot_anchor_val=cot_anchor_val, base_cot_nll=base_cot_nll,
                    )
                    write_json(directory / f"step-{step}" / "validation.json", {"step": step, **val_metrics})
                    betas = {k: v["beta"] for k, v in val_metrics["gates"].items() if "beta" in v}
                    anchor_str = (
                        f" anc_ratio={val_metrics['anchor_nll_ratio']:.4f}"
                        if "anchor_nll_ratio" in val_metrics else ""
                    )
                    print(
                        f"{variant} seed {seed} step {step} state={val_metrics['state_accuracy']:.4f} "
                        f"multi={val_metrics['multi_accuracy']:.4f} combined={val_metrics['combined_accuracy']:.4f}"
                        f"{anchor_str} betas={betas}",
                        flush=True,
                    )
            if smoke:
                recovered = resume_training(model, cfg, variant, optimizer, scheduler, directory, metadata)
                if recovered != 1:
                    raise ValueError(f"Incomplete smoke checkpoint: {directory}")
                checkpoint = directory / "step-1"
                metric = checkpoint / "validation.json"
                if not metric.exists():
                    if not budget.available():
                        return
                    t0 = time.monotonic()
                    check = validation[:16]
                    val_metrics = _validate_solver(
                        model, tokenizer, check, cfg,
                        anchor_val=anchor_val, base_anchor_nll=base_anchor_nll,
                        cot_anchor_val=cot_anchor_val, base_cot_nll=base_cot_nll,
                    )
                    torch.cuda.synchronize()
                    write_json(metric, {"step": 1, **val_metrics, "validation_16_seconds": time.monotonic() - t0})
                statistics[variant] = {**read_json(checkpoint / "complete.json")["smoke_metrics"], **read_json(metric)}
            else:
                metrics = [read_json(p) for p in directory.glob("step-*/validation.json")]
                retained = [m for m in metrics if m.get("retention_ok", True)]
                pool = retained or metrics
                best = min(pool, key=lambda m: (-m.get("combined_accuracy", m["state_accuracy"]), m["step"]))
                write_json(directory / "selected.json", {
                    **best, "retention_passed": bool(retained), "provenance": metadata, "sample_count": size * steps,
                })
            del model, optimizer, scheduler
            gc.collect()
            torch.cuda.empty_cache()
    if smoke:
        metric_path = path / "metrics.json"
        eval_checks = max(1, (total_samples // cfg["batch_size"]) // 64)
        estimate = sum(v["step_seconds"] * (total_samples // cfg["batch_size"]) +
                       v["validation_16_seconds"] * (len(validation) / 16) * eval_checks
                       for v in statistics.values())
        write_json(metric_path, {"provenance": locked, "environment": environment(), "variants": statistics,
                                 "estimated_solver_seconds": estimate * len(cfg["seeds"])})


def load_verified_selection(cfg, variant, seed, *, stage="solver", allow_source_drift=False):
    """Load and verify a selected Phase 1 checkpoint path and provenance."""
    locked = provenance(cfg)
    path = cfg["work_dir"] / stage / variant / str(seed)
    sel_path = path / "selected.json"
    if not sel_path.exists():
        raise FileNotFoundError(f"Missing selection file: {sel_path}")
    choice = read_json(sel_path)
    checkpoint = Path(choice["fallback"]) if choice.get("fallback") else path / f"step-{choice['step']}"
    checked_keys = ("config_sha256", "manifest_sha256") if allow_source_drift else tuple(locked.keys())
    if any(choice["provenance"].get(k) != locked[k] for k in checked_keys):
        raise ValueError(f"Selection provenance changed: {path}")
    manifest, weights_sha = verify_checkpoint_sha(checkpoint)
    if (not (checkpoint / "complete.json").is_file()
            or any(manifest.get(k) != locked[k] for k in checked_keys)
            or manifest["seed"] != seed or manifest["environment"] != environment()):
        raise ValueError(f"Selected checkpoint changed: {checkpoint}")
    return {
        "checkpoint": checkpoint,
        "weights_sha256": weights_sha,
        "checkpoint_phase1_source_sha256": manifest.get("phase1_source_sha256"),
        "current_phase1_source_sha256": locked["phase1_source_sha256"],
        "selection": choice,
    }


def selections(cfg, stage="solver"):
    selected = {}
    for variant in variants_for(cfg):
        for seed in cfg["seeds"]:
            path = cfg["work_dir"] / stage / variant / str(seed)
            if not (path / "selected.json").exists():
                return {}
            info = load_verified_selection(cfg, variant, seed, stage=stage, allow_source_drift=False)
            selected[variant, seed] = info["checkpoint"]
    return selected


def journal(path, signature, batches, score, budget):
    path.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path / "progress.sqlite")) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS provenance (hash TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS result (id TEXT PRIMARY KEY, row TEXT NOT NULL)")
        prior = conn.execute("SELECT hash FROM provenance").fetchone()
        key = digest(signature)
        if prior is None:
            with conn:
                conn.execute("INSERT INTO provenance VALUES (?)", (key,))
        elif prior[0] != key:
            raise ValueError(f"Evaluation provenance changed: {path}")
        done = {i: json.loads(row) for i, row in conn.execute("SELECT id, row FROM result")}
        for batch in batches:
            pending = [r for r in batch if r["id"] not in done]
            if pending and not budget.available():
                return None
            try:
                rows = score(pending) if pending else []
            except TimeoutError:
                return None
            if [r["id"] for r in rows] != [r["id"] for r in pending]:
                raise ValueError(f"Misaligned evaluation results: {path}")
            with conn:
                conn.executemany("INSERT INTO result VALUES (?, ?)", [(r["id"], canonical(r)) for r in rows])
            done.update((r["id"], r) for r in rows)
    result = list(done.values())
    write_rows(path / "results.jsonl", result)
    write_json(path / "manifest.json", {"count": len(result), "sha256": file_hash(path / "results.jsonl"),
                                        "provenance": signature})
    return result


def _eval_modes(variants):
    modes = [("b0", "b0", "full")]
    for variant in variants:
        modes.append((variant, variant, "full"))
    for variant in variants:
        if variant in LOOPED_VARIANTS:
            mode_name = "knockout_identity" if variant == "alrn" else f"knockout_{variant}"
            modes.append((mode_name, variant, "identity"))
    primary = next((v for v in ("alrn_kvshare", "alrn_mlp", "alrn") if v in variants), None)
    if primary is not None:
        modes.append(("zero", primary, "zero"))
    return modes


def _gate_checks(comparisons, prefix, identity_key=None):
    state = comparisons[f"state_{prefix}_minus_b3"]
    assisted = (
        state["difference"] >= 0.03 and state["ci95"][0] > 0
        and comparisons[f"state_{prefix}_minus_knockout"]["ci95"][0] > 0
        and comparisons[f"answer_{prefix}_minus_b3"]["ci95"][0] >= -0.02
    )
    multi = (
        comparisons[f"multi_{prefix}_minus_b3"]["ci95"][0] > 0
        and comparisons[f"multi_{prefix}_minus_knockout"]["ci95"][0] > 0
    )
    if identity_key and identity_key in comparisons:
        multi = multi and comparisons[identity_key]["ci95"][0] > 0
    return assisted, multi, assisted and multi


def evaluate(cfg, budget, stage="solver"):
    require_gpu()
    locked = provenance(cfg)
    result_path = cfg["work_dir"] / f"{stage}-gate.json"
    picked = selections(cfg, stage)
    if not picked:
        write_json(result_path, {"status": "chưa đủ bằng chứng", "passed": False, "provenance": locked,
                                 "reason": "Incomplete matched training"})
        return
    variants = variants_for(cfg)
    tokenizer = tokenizer_for(cfg)
    held = splits(cfg)
    report = defaultdict(dict)
    ood = defaultdict(dict)
    ood_by_loop = defaultdict(dict)
    selected_gates = {}
    gate_traces = {}
    routing_stats = {}
    eval_loops = [int(t) for t in cfg.get("eval_loop_counts", [])]
    max_loops = int(cfg.get("max_extra_loops", 1))
    eval_default_loops = int(cfg.get("eval_default_loops", max_loops))
    for mode, variant, ko_mode in _eval_modes(variants):
        seeds = cfg["seeds"] if mode != "b0" else cfg["seeds"][:1]
        for seed in seeds:
            if not budget.available():
                return
            model = load_model(cfg, variant).eval()
            checkpoint = picked.get((variant, seed))
            signature = dict(locked, mode=mode, seed=seed, environment=environment(),
                             checkpoint=file_hash(checkpoint / "adapter.safetensors") if checkpoint else None)
            if checkpoint:
                load_adapter(model, cfg, variant, checkpoint)
                if mode == variant:
                    selected_gates[f"{variant}-{seed}"] = gate_stats(model, cfg)
            has_router = variant != "b0" and get_router(model, cfg) is not None
            if variant != "b0":
                knockout(model, cfg, ko_mode)
                set_active_loops(model, cfg, eval_default_loops)
                if has_router:
                    set_use_router(model, cfg, ko_mode != "zero")
            for split in ("ood", "test"):
                source = held[split]
                directory = cfg["work_dir"] / f"{stage}-eval" / mode / str(seed) / split
                rows = journal(directory, signature, (source[i:i + 16] for i in range(0, len(source), 16)),
                               lambda batch: score_cases(model, tokenizer, batch), budget)
                if rows is None:
                    return
                if split == "ood":
                    ood[mode].update({(seed, row["id"]): row for row in rows})
                report[f"{mode}-{seed}"][split] = accuracy(rows)
                # Free generation is a matched, fixed subset covering every stratum.
                free = journal(directory / "free", {**signature, "cap": cfg["long_cap"]},
                               ([r] for r in source[:12]),
                               lambda batch: [dict(id=r["id"], **rollout(
                                   model, tokenizer, dict(r, prompt=r["multi_prompt"]), cfg["long_cap"],
                                   deadline=budget.deadline)[0]) for r in batch], budget)
                if free is None:
                    return
                report[f"{mode}-{seed}"][f"{split}_free"] = free_metrics(free)
            if mode == variant and has_router:
                set_use_router(model, cfg, True)
                p5 = [r for r in held["ood"] if r["family"] == "pointer" and r["depth"] == 5][:48]
                p6 = [r for r in held["ood"] if r["family"] == "pointer" and r["depth"] == 6][:48]
                test_ptr = {d: [r for r in held["test"] if r["family"] == "pointer" and r["depth"] == d][:48] for d in (2, 3, 4)}
                anc_sample = split_rows(cfg, "anchor_validation")[:16]
                cot_sample = [_cot_anchor_row(tokenizer, r) for r in split_rows(cfg, "grpo_validation")[:16]]
                routing_stats[f"{variant}-{seed}"] = {
                    "ood_state": _trace_routed_eval(model, tokenizer, held["ood"][:64], "state_prompt"),
                    "ood_pointer_d5": _trace_routed_eval(model, tokenizer, p5, "multi_prompt"),
                    "ood_pointer_d6": _trace_routed_eval(model, tokenizer, p6, "multi_prompt"),
                    **{f"test_pointer_d{d}": _trace_routed_eval(model, tokenizer, rows_d, "multi_prompt") for d, rows_d in test_ptr.items()},
                    "anchor_wiki": _trace_routed_anchors(model, anc_sample),
                    "anchor_cot": _trace_routed_anchors(model, cot_sample),
                }
                set_use_router(model, cfg, ko_mode != "zero")
            if mode == variant and variant != "b3" and cfg.get("gate_mode", "scalar") == "state_gated":
                set_active_loops(model, cfg, eval_default_loops)
                anchor_sample = split_rows(cfg, "anchor_validation")[:16]
                anchor_trace = evaluate_anchor_retention(model.eval(), anchor_sample) or {}
                gate_traces[f"{variant}-{seed}"] = {
                    "active_loops": eval_default_loops,
                    "ood_state_beta_by_step": _trace_constrained_betas(model, tokenizer, held["ood"][:32], "state_prompt", eval_default_loops),
                    "ood_multi_beta_by_step": _trace_constrained_betas(model, tokenizer, held["ood"][:32], "multi_prompt", eval_default_loops),
                    "anchor_beta_mean": anchor_trace.get("anchor_beta_mean"),
                    "anchor_beta_by_step": anchor_trace.get("anchor_beta_by_step", []),
                }
            if eval_loops and mode in LOOPED_VARIANTS:
                if has_router:
                    set_use_router(model, cfg, False)
                ood_rows = held["ood"]
                loop_report = {}
                for t in eval_loops:
                    set_active_loops(model, cfg, t)
                    l_dir = cfg["work_dir"] / f"{stage}-eval" / mode / str(seed) / f"ood-loops-{t}"
                    l_rows = journal(l_dir, {**signature, "active_loops": t},
                                     (ood_rows[i:i + 16] for i in range(0, len(ood_rows), 16)),
                                     lambda batch: score_cases(model, tokenizer, batch), budget)
                    if l_rows is None:
                        return
                    ood_by_loop[mode, t].update({(seed, row["id"]): row for row in l_rows})
                    loop_report[str(t)] = accuracy(l_rows)
                set_active_loops(model, cfg, eval_default_loops)
                if has_router:
                    set_use_router(model, cfg, ko_mode != "zero")
                report[f"{mode}-{seed}"]["ood_loop_scaling"] = loop_report
            if mode in variants:
                natural = journal(cfg["work_dir"] / f"{stage}-eval" / mode / str(seed) / "gsm-free",
                                  {**signature, "cap": cfg["long_cap"]},
                                  ([r] for r in split_rows(cfg, "gsm_test")[:12]),
                                  lambda batch: [dict(id=r["id"], **rollout(
                                      model, tokenizer, r, cfg["long_cap"], deadline=budget.deadline)[0]) for r in batch],
                                  budget)
                if natural is None:
                    return
                report[f"{mode}-{seed}"]["gsm_free"] = free_metrics(natural)
            del model
            torch.cuda.empty_cache()

    draws = cfg["bootstrap_draws"]
    seed = cfg["data_seed"]
    comparisons = {}
    if variants == VARIANTS:
        comparisons = {
            "state_alrn_minus_b3": paired(ood["alrn"], ood["b3"], "state", draws, seed),
            "state_full_minus_knockout": paired(ood["alrn"], ood["knockout_identity"], "state", draws, seed),
            "state_alrn_minus_trained_identity": paired(ood["alrn"], ood["identity"], "state", draws, seed),
            "answer_alrn_minus_b3": paired(ood["alrn"], ood["b3"], "answer", draws, seed),
            "multi_alrn_minus_b3": paired(ood["alrn"], ood["b3"], "multi", draws, seed),
            "multi_alrn_minus_trained_identity": paired(ood["alrn"], ood["identity"], "multi", draws, seed),
            "multi_full_minus_knockout": paired(ood["alrn"], ood["knockout_identity"], "multi", draws, seed),
        }
        state = comparisons["state_alrn_minus_b3"]
        solver_passed = (state["difference"] >= .03 and state["ci95"][0] > 0
                         and comparisons["state_full_minus_knockout"]["ci95"][0] > 0
                         and comparisons["answer_alrn_minus_b3"]["ci95"][0] >= -.02)
        multi_passed = all(result["ci95"][0] > 0 for name, result in comparisons.items() if name.startswith("multi_"))
        passed = solver_passed and multi_passed
        winner = "alrn" if passed else None
    else:
        variant_gates = {}
        for variant, tag, id_variant in (
            ("alrn_kvshare", "kvshare", "identity_kvshare"),
            ("alrn_mlp", "mlp", "identity_mlp"),
        ):
            if variant not in variants:
                continue
            ko_mode = f"knockout_{variant}"
            comparisons[f"state_{tag}_minus_b3"] = paired(ood[variant], ood["b3"], "state", draws, seed)
            comparisons[f"state_{tag}_minus_knockout"] = paired(ood[variant], ood[ko_mode], "state", draws, seed)
            comparisons[f"answer_{tag}_minus_b3"] = paired(ood[variant], ood["b3"], "answer", draws, seed)
            comparisons[f"multi_{tag}_minus_b3"] = paired(ood[variant], ood["b3"], "multi", draws, seed)
            comparisons[f"multi_{tag}_minus_knockout"] = paired(ood[variant], ood[ko_mode], "multi", draws, seed)
            id_key = None
            if id_variant in variants:
                comparisons[f"state_{tag}_minus_trained_identity"] = paired(ood[variant], ood[id_variant], "state", draws, seed)
                id_key = f"multi_{tag}_minus_trained_identity"
                comparisons[id_key] = paired(ood[variant], ood[id_variant], "multi", draws, seed)
            base_t = 1 if 1 in eval_loops else (eval_loops[0] if eval_loops else None)
            if len(eval_loops) >= 2 and base_t is not None and (variant, base_t) in ood_by_loop:
                top_t = eval_loops[-1]
                comparisons[f"multi_{tag}_t{top_t}_minus_t{base_t}"] = paired(
                    ood_by_loop[variant, top_t], ood_by_loop[variant, base_t], "multi", draws, seed,
                )
                comparisons[f"state_{tag}_t{top_t}_minus_t{base_t}"] = paired(
                    ood_by_loop[variant, top_t], ood_by_loop[variant, base_t], "state", draws, seed,
                )
            assisted_ok, multi_ok, both_ok = _gate_checks(comparisons, tag, id_key)
            variant_gates[variant] = {"assisted_passed": assisted_ok, "multi_passed": multi_ok, "passed": both_ok}
        if "alrn_kvshare" in variants and "alrn_mlp" in variants:
            comparisons["state_kvshare_minus_mlp"] = paired(ood["alrn_kvshare"], ood["alrn_mlp"], "state", draws, seed)
            comparisons["answer_kvshare_minus_mlp"] = paired(ood["alrn_kvshare"], ood["alrn_mlp"], "answer", draws, seed)
            comparisons["multi_kvshare_minus_mlp"] = paired(ood["alrn_kvshare"], ood["alrn_mlp"], "multi", draws, seed)
        winner = next((v for v in ("alrn_kvshare", "alrn_mlp") if variant_gates.get(v, {}).get("passed")), None)
        primary_gate = variant_gates.get("alrn_kvshare") or variant_gates.get("alrn_mlp") or {}
        solver_passed = bool(primary_gate.get("assisted_passed"))
        multi_passed = bool(primary_gate.get("multi_passed"))
        passed = winner is not None

    out_payload = {"status": "passed" if passed else "chưa đủ bằng chứng",
                   "passed": passed, "winner_variant": winner,
                   "assisted_passed": solver_passed, "multi_passed": multi_passed,
                   "provenance": locked, "comparisons": comparisons,
                   "gate_stats": selected_gates,
                   "checkpoints": {f"{v}-{s}": str(p) for (v, s), p in picked.items()},
                   "checkpoint_sha256": {f"{v}-{s}": file_hash(p / "adapter.safetensors")
                                         for (v, s), p in picked.items()},
                   "metrics": dict(report)}
    if gate_traces:
        out_payload["gate_traces"] = gate_traces
    if routing_stats:
        out_payload["routing_stats"] = routing_stats
    write_json(result_path, out_payload)


def accuracy(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[f"{row['family']}:{row['depth']}"].append(row)
    grouped["all"] = rows
    return {key: {"n": len(group), **{field: sum(r[field] for r in group) / len(group)
                                    for field in ("state", "answer", "multi")}} for key, group in grouped.items()}


def free_metrics(rows):
    from collections import Counter
    from statistics import median
    return {"n": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows),
            "completion_rate": sum(r["completed"] for r in rows) / len(rows),
            "median_total_tokens": median(r["output_tokens"] for r in rows),
            "median_thinking_tokens": median(r["thinking_tokens"] for r in rows),
            "median_seconds": median(r["seconds"] for r in rows),
            "stop_reasons": dict(Counter(r["stop_reason"] for r in rows)),
            "format_status": dict(Counter(r["format_status"] for r in rows))}
