"""Compare answer supervision with verified-trace hidden-state distillation."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import random

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from ..__main__ import exclusive
from ..common import config, file_hash, identity, read_rows, write_json, write_rows
from ..data import render, tokenizer_for
from ..model import detach, environment, load_model, require_gpu
from .runtime import Budget
from .v7a_atomic import batches
from .v7a_continue import verify_budget
from .v7a_diagnose import profile, split
from .v7a_generalize import checkpoint, encoded, fit, logits, new_pilot, paired, preflight

ARMS = ("answer", "distill")
DEVELOPMENT = ((2, 5), (4, 8))
RESERVED = (6, 7)
SEEDS = (42, 123, 2026)
LR = 2e-4
WEIGHT = 1.0


def trace(row, *, modulus=11):
    start, operand = row["start"], row["operand"]
    total = start + operand
    quotient, remainder = divmod(total, modulus)
    if row["states"] != [remainder]:
        raise ValueError(f"Invalid trace target for {row['id']}")
    return f"{start} + {operand} = {total}. {total} - {quotient} × {modulus} = {remainder}.</think>"


@torch.no_grad()
def teacher_targets(model, tokenizer, cfg, budget, rows, output, *, residual=False):
    detach(model, cfg)
    layer = model.model.layers[cfg["layers"][-1]]
    examples = [(row, render(tokenizer, row["prompt"]), trace(row)) for row in rows]
    close = tokenizer.encode("</think>", add_special_tokens=False)

    def extract(with_trace):
        items = [(tokenizer.encode(prompt + (reasoning if with_trace else "</think>"),
                                   add_special_tokens=False), row["states"], row)
                 for row, prompt, reasoning in examples]
        if len(close) != 1 or any(ids[-1:] != close for ids, _, _ in items):
            raise ValueError("Expected teacher position at the closing thinking token")
        values = {}
        for batch in batches(items, cfg["batch_size"]):
            verify_budget(budget)
            ids, _, records = zip(*batch, strict=True)
            model.model(torch.tensor(ids, device=model.device), use_cache=False)
            values.update((row["id"], state.clone())
                          for row, state in zip(records, hidden.pop().cpu(), strict=True))
        return values

    hidden = []
    handle = layer.register_forward_hook(lambda module, args, value: hidden.append(value[:, -1]))
    try:
        targets = extract(True)
        if residual:
            empty = extract(False)
            targets = {key: state.float() - empty[key].float() for key, state in targets.items()}
            if any(not torch.isfinite(value).all() or value.norm() == 0 for value in targets.values()):
                raise ValueError("Invalid teacher activation difference")
    finally:
        handle.remove()
    write_rows(output / "teacher-traces.jsonl", [dict(id=row["id"], trace=reasoning)
                                               for row, _, reasoning in examples])
    save_file(targets, output / "teacher-hidden.safetensors")
    return targets


def shuffled_ids(rows, seed=7217):
    ordered = sorted(rows, key=lambda row: (row["states"][0], row["id"]))
    shift = max(Counter(row["states"][0] for row in ordered).values())
    if shift * 2 > len(ordered):
        raise ValueError("Cannot shuffle all targets between different answer classes")
    donors = ordered[shift:] + ordered[:shift]
    rng = random.Random(seed)
    for _ in range(16 * len(ordered)):
        left, right = rng.sample(range(len(ordered)), 2)
        if ordered[left]["states"] != donors[right]["states"] and ordered[right]["states"] != donors[left]["states"]:
            donors[left], donors[right] = donors[right], donors[left]
    assert all(row["states"] != donor["states"] for row, donor in zip(ordered, donors, strict=True))
    return {row["id"]: donor["id"] for row, donor in zip(ordered, donors, strict=True)}


def objective(weight, targets, *, residual=False):
    def loss(pilot, ids, labels, rows):
        if not weight:
            ce = F.cross_entropy(logits(pilot, ids, 1)[:, 0], labels[:, 0])
            return ce, {"batch_answer_loss": float(ce.detach())}

        hidden = []
        predictions = pilot(ids, None, read_state=True, state_trace=True, observe_state=hidden.append)[2][:, -1]
        states, = hidden
        actual = states[:, -1].float()
        if residual:
            if states.shape[1] != 3:
                raise ValueError("Expected a base slot state followed by two extra-round states")
            actual = actual - states[:, 0].float()
        expected = torch.stack([targets[row["id"]] for row in rows]).to(ids.device)
        alignment = (1 - F.cosine_similarity(actual, expected.float(), dim=-1)).mean()
        ce = F.cross_entropy(predictions, labels[:, 0])
        return ce + weight * alignment, dict(batch_answer_loss=float(ce.detach()),
                                             batch_alignment_loss=float(alignment.detach()))
    return loss


def train(model, tokenizer, cfg, budget, output, data, targets, arm, seed, steps, cadence, develop, *, residual=False):
    pilot = new_pilot(model, cfg, tokenizer, "local", seed)

    def evaluate(current):
        groups = data if develop else {"train": data["train"]}
        metrics, results = profile(current, groups, cfg, budget, logits)
        return -metrics["new_pair" if develop else "train"]["loss"], results, {"diagnostics": metrics}

    fit(pilot, data["train"], (), cfg, budget, output, seed, LR, steps, cadence,
        evaluate=evaluate, training_loss=objective(0 if arm == "answer" else WEIGHT, targets, residual=residual))
    return read_rows(output / "training.jsonl")


def shared_step(trials):
    scores = {}
    for trial in trials:
        for row in trial:
            scores.setdefault(row["step"], []).append(row["selection_score"])
    if any(len(values) != len(trials) for values in scores.values()):
        raise ValueError("Development trials must share a checkpoint schedule")
    return max(scores, key=lambda step: (sum(scores[step]), -step))


def prepare(tokenizer, model, cfg, budget, output, held, reserved, pair_bucket, *, residual=False):
    output.mkdir()
    confirm = held == reserved
    raw = split(held, "confirm" if confirm else "develop", reserved=reserved, pair_bucket=pair_bucket)
    for group, rows in raw.items():
        write_rows(output / f"{group}.jsonl", rows)
    targets = teacher_targets(model, tokenizer, cfg, budget, raw["train"], output, residual=residual)
    by_arm = {"answer": {}, "distill": targets}
    if residual:
        donors = shuffled_ids(raw["train"], cfg["data_seed"])
        write_rows(output / "shuffled-targets.jsonl", [dict(id=key, donor_id=value)
                                                      for key, value in sorted(donors.items())])
        by_arm["shuffled"] = {key: targets[donor] for key, donor in donors.items()}
    return {group: encoded(tokenizer, rows) for group, rows in raw.items()}, by_arm


def run(cfg, budget, output, smoke, *, residual=False):
    require_gpu()
    if (cfg["rank"], cfg["layers"][-1], cfg["state_modulus"]) != (16, 16, 11):
        raise ValueError("Expected rank 16, readout at layer 16, and modulus 11")
    tokenizer = tokenizer_for(cfg)
    model = load_model(cfg, "b0")
    output.mkdir()
    steps, cadence = (2, 1) if smoke else (200, 25)
    seeds = SEEDS[:1] if smoke else SEEDS
    arms = (*ARMS, "shuffled") if residual else ARMS
    development, reserved, pair_bucket = (((1, 5), (4, 9)), (3, 8), 3) if residual else (
        DEVELOPMENT, RESERVED, 2,
    )
    write_json(output / "manifest.json", dict(
        config=identity(cfg), runtime=environment(), smoke=smoke, seeds=seeds,
        development_operands=development, confirmation_operands=reserved,
        pair_bucket=pair_bucket, residual=residual, arms=arms,
        max_updates=steps, evaluate_every=cadence, learning_rate=LR, alignment_weight=WEIGHT,
        sources={path.name: file_hash(path) for path in (
            Path(__file__), *[Path(__file__).with_name(name) for name in
                             ("v7a_generalize.py", "v7a_diagnose.py", "v7a.py")],
            Path(__file__).parents[1] / "model.py",
        )},
    ))
    preflight_rows = split(development[0], "develop", reserved=reserved, pair_bucket=pair_bucket)["train"]
    preflight(model, cfg, tokenizer, encoded(tokenizer, preflight_rows[:1])[0], output / "preflight")
    trials = []
    for fold, held in enumerate(development):
        directory = output / f"dev-{fold}"
        data, targets = prepare(tokenizer, model, cfg, budget, directory, held, reserved, pair_bucket,
                                residual=residual)
        for arm in arms:
            trials.append(train(model, tokenizer, cfg, budget, directory / arm, data, targets[arm],
                                arm, 42, steps, cadence, True, residual=residual))
    selected = shared_step(trials)
    directory = output / "confirm"
    data, targets = prepare(tokenizer, model, cfg, budget, directory, reserved, reserved, pair_bucket,
                            residual=residual)
    write_json(output / "locked.json", dict(
        step=selected, learning_rate=LR, alignment_weight=WEIGHT, seeds=seeds,
        rule="highest mean new-pair validation score across all arms and both development folds",
        confirmation={path.name: file_hash(path) for path in sorted(directory.iterdir())},
        screening_gate=dict(min_new_pair_accuracy=0.5, min_paired_ci_lower=0, min_delta_per_seed=0,
                            comparisons=["answer", "shuffled"] if residual else ["answer"]),
    ))
    for arm, seed in product(arms, seeds):
        train(model, tokenizer, cfg, budget, directory / f"{arm}-{seed}", {"train": data["train"]}, targets[arm],
              arm, seed, selected, selected, False, residual=residual)

    metrics, runs = {}, {group: {arm: [] for arm in arms} for group in data}
    for arm, seed in product(arms, seeds):
        pilot = new_pilot(model, cfg, tokenizer, "local", seed)
        checkpoint(pilot, directory / f"{arm}-{seed}" / "best.safetensors")
        metrics[f"{arm}-{seed}"], results = profile(pilot, data, cfg, budget, logits)
        write_rows(directory / f"test-{arm}-{seed}.jsonl", results)
        for group in data:
            runs[group][arm].append(sorted((row for row in results if row["group"] == group),
                                          key=lambda row: row["id"]))
    ordered_arms = ("answer", "shuffled", "distill") if residual else arms
    comparisons = {group: paired(runs[group], ordered_arms, cfg) for group in data}
    contrasts = {group: contrasts_for_group["distill-answer"]
                 for group, contrasts_for_group in comparisons.items()}
    pair_accuracy = [metrics[f"distill-{seed}"]["new_pair"]["accuracy"] for seed in seeds]
    controls = ("answer", "shuffled") if residual else ("answer",)
    passed = not smoke and sum(pair_accuracy) / len(seeds) >= 0.5 and all(
        comparisons["new_pair"][f"distill-{control}"]["ci95"][0] > 0
        and all(acc >= metrics[f"{control}-{seed}"]["new_pair"]["accuracy"]
                for seed, acc in zip(seeds, pair_accuracy, strict=True))
        for control in controls
    )
    report = dict(smoke=smoke, residual=residual, passed=passed, selected_step=selected,
                  metrics=metrics, contrasts=contrasts, comparisons=comparisons,
                  new_pair_accuracy_by_seed=dict(zip(seeds, pair_accuracy, strict=True)))
    write_json(output / "report.json", report)
    print(f"New-pair screen passed={passed}: {comparisons['new_pair']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="latent-pilot-v7a-generalize.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--residual", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    with exclusive(cfg["work_dir"] / ".lock"), Budget(cfg, "smoke" if args.smoke else "pilot") as budget:
        run(cfg, budget, args.output, args.smoke, residual=args.residual)


if __name__ == "__main__":
    main()
