"""Isolate sum coverage from extra training rows and intermediate supervision."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import random

import torch

from ..__main__ import exclusive
from ..common import config, file_hash, identity, write_json, write_rows
from ..data import tokenizer_for
from ..model import environment, load_model, require_gpu
from .runtime import Budget
from .v7a_distill import LR, SEEDS, shared_step
from .v7a_generalize import checkpoint, encoded, new_pilot, paired, preflight
from .v7a_process import (CONFIRMATION, DEVELOPMENT, SUM_CLASSES, WEIGHT, clustered, inspect,
                          pair_key, split, trial)

ARMS = ("volume-answer", "volume-process", "coverage-answer", "coverage-process")


def datasets(confirmation, seed):
    base = split(confirmation)
    seen = {row["sum"] for row in base["train"]}
    held_rows = [row for name, rows in base.items() if name != "train" for row in rows]
    missing = sorted({row["sum"] for row in held_rows} - seen)
    if not missing:
        raise ValueError("Coverage experiment requires missing training sums")
    confirmation_rows = [row for name, rows in split(True).items() if name != "train" for row in rows]
    blocked = {pair_key(row) for row in (*held_rows, *confirmation_rows)}
    seen_ids = {row["id"] for row in base["train"]}
    held = CONFIRMATION if confirmation else (*CONFIRMATION, *DEVELOPMENT)
    pool = []
    for modulus in (7, 9, 11):
        for start in range(modulus, 21):
            for operand in range(21 - start):
                total = start + operand
                row = dict(id=f"{modulus}:{start}:{operand}", modulus=modulus, start=start, operand=operand,
                           sum=total, depth=1, template="formula", states=[total % modulus],
                           prompt=f"Calculate ({start} + {operand}) mod {modulus}. Return only the resulting integer.")
                if operand not in held and row["id"] not in seen_ids and pair_key(row) not in blocked:
                    pool.append(row)
    rng = random.Random(seed)
    rng.shuffle(pool)
    cover, volume = [], []
    volume_counts = Counter()
    # Reserve one matched example per level before adding extra repetitions.
    for occurrence in range(3):
        for value in missing:
            eligible = [row for row in pool if row["sum"] == value and row not in cover]
            for row in eligible:
                matches = [other for other in pool if other["sum"] in seen and other not in volume
                           and other["modulus"] == row["modulus"]
                           and (other["operand"] == 0) == (row["operand"] == 0)]
                if matches:
                    cover.append(row)
                    control = min(matches, key=lambda other: (volume_counts[other["sum"]],
                                                               abs(other["sum"] - value)))
                    volume.append(control)
                    volume_counts[control["sum"]] += 1
                    break
            else:
                if occurrence == 0:
                    raise ValueError(f"Cannot match a control row for sum {value}")
    variants = {"volume": {**base, "train": base["train"] + volume},
                "coverage": {**base, "train": base["train"] + cover}}
    return variants, missing, {"volume": volume, "coverage": cover}


def prepare(tokenizer, output, confirmation, cfg):
    output.mkdir()
    variants, missing, extras = datasets(confirmation, cfg["data_seed"])
    first = variants["volume"]
    for group, rows in first.items():
        if group != "train":
            write_rows(output / f"{group}.jsonl", rows)
    batches_by_variant, sums = {}, {}
    for variant, raw in variants.items():
        write_rows(output / f"{variant}-train.jsonl", raw["train"])
        write_rows(output / f"{variant}-extra.jsonl", extras[variant])
        batches_by_variant[variant] = {group: encoded(tokenizer, rows) for group, rows in raw.items()}
        sums[variant] = {row["id"]: row["sum"] for row in raw["train"]}
    write_json(output / "coverage.json", dict(
        missing_sums=missing, extra_rows={name: len(rows) for name, rows in extras.items()},
        extra_sums={name: Counter(row["sum"] for row in rows) for name, rows in extras.items()},
        training_sums={name: sorted(set(values.values())) for name, values in sums.items()},
    ))
    return batches_by_variant, sums, missing


def run(cfg, budget, output, smoke):
    require_gpu()
    if (cfg["rank"], cfg["layers"][-1], cfg["state_modulus"]) != (16, 16, 11):
        raise ValueError("Require rank 16, readout at layer 16, and modulus 11")
    output.mkdir()
    model = load_model(cfg, "b0")
    tokenizer = tokenizer_for(cfg)
    steps, cadence = (2, 1) if smoke else (150, 25)
    seeds = SEEDS[:1] if smoke else SEEDS
    dev = output / "develop"
    data, sums, _ = prepare(tokenizer, dev, False, cfg)
    preflight(model, cfg, tokenizer, data["volume"]["train"][0], output / "preflight")
    logs = []
    for arm in ARMS:
        variant, objective = arm.split("-")
        logs.append(trial(model, tokenizer, cfg, budget, dev / arm, data[variant], sums[variant],
                          objective, 42, steps, cadence, True))
    selected = shared_step(logs)
    confirm = output / "confirm"
    data, sums, missing = prepare(tokenizer, confirm, True, cfg)
    write_json(output / "locked.json", dict(
        config=identity(cfg), runtime=environment(), seeds=seeds, smoke=smoke,
        selected_step=selected, max_development_steps=steps, learning_rate=LR, sum_weight=WEIGHT,
        source_sha256=file_hash(Path(__file__)),
        confirmation={path.name: file_hash(path) for path in sorted(confirm.iterdir())},
        gate=dict(final_top1_min=0.5, ci95_lower_above=0, primary_group="new_pair",
                  primary_arm="coverage-process", controls=["volume-process", "coverage-answer"]),
    ))
    for arm, seed in product(ARMS, seeds):
        variant, objective = arm.split("-")
        trial(model, tokenizer, cfg, budget, confirm / f"{arm}-{seed}", {"train": data[variant]["train"]},
              sums[variant], objective, seed, selected, selected, False)
    metrics = {}
    runs = {group: {arm: [] for arm in ARMS} for group in data["volume"] if group != "train"}
    runs["new_pair_prior_missing_sum"] = {arm: [] for arm in ARMS}
    runs["new_pair_prior_seen_sum"] = {arm: [] for arm in ARMS}
    for arm, seed in product(ARMS, seeds):
        variant, objective = arm.split("-")
        pilot = new_pilot(model, cfg, tokenizer, "local", seed)
        if objective == "process":
            pilot.sum_head = torch.nn.Linear(model.config.hidden_size, SUM_CLASSES, device=model.device)
        checkpoint(pilot, confirm / f"{arm}-{seed}" / "best.safetensors")
        metrics[f"{arm}-{seed}"], records = inspect(pilot, data[variant], cfg, budget)
        write_rows(confirm / f"results-{arm}-{seed}.jsonl", records)
        for group, by_arm in runs.items():
            if group.startswith("new_pair_prior_"):
                rows = [row for row in records if row["group"] == "new_pair" and
                        (row["expected_sum"] in missing) == group.endswith("missing_sum")]
            else:
                rows = [row for row in records if row["group"] == group]
            by_arm[arm].append(rows)
    report = {}
    for group, arms in runs.items():
        if not arms[ARMS[0]][0]:
            continue
        report[group] = dict()
        for name, field in (("final", "correct"), ("sum", "sum_correct")):
            report[group][name] = dict(counts={
                arm: dict(correct=sum(row[field] for rows in trials for row in rows),
                          n=sum(len(rows) for rows in trials)) for arm, trials in arms.items()
            }, effects=paired({arm: [clustered(rows, field) for rows in trials]
                               for arm, trials in arms.items()}, ARMS, cfg))
    main = report["new_pair"]["final"]
    score = main["counts"]["coverage-process"]
    passed = not smoke and score["correct"] / score["n"] >= 0.5 and all(
        main["effects"][f"coverage-process-{name}"]["ci95"][0] > 0
        for name in ("volume-process", "coverage-answer")
    )
    write_json(output / "report.json", dict(passed=passed, smoke=smoke, groups=report, metrics=metrics))
    print(f"Sum coverage gate passed={passed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="latent-pilot-v7a-generalize.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    with exclusive(cfg["work_dir"] / ".lock"), Budget(cfg, "smoke" if args.smoke else "pilot") as budget:
        run(cfg, budget, args.output, args.smoke)


if __name__ == "__main__":
    main()
