"""Probe whether a frozen teacher separates aligned correct and incorrect traces."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ..__main__ import exclusive
from ..common import config, file_hash, identity, read_json, write_json, write_rows
from ..data import render, tokenizer_for
from ..model import environment, load_model, require_gpu
from .runtime import Budget
from .v7a_atomic import batches
from .v7a_continue import verify_budget
from .v7a_diagnose import GROUPS, split
from .v7a_distill import trace

DEVELOPMENT = (2, 9)
CONFIRMATION = (4, 10)
PAIR_BUCKET = 4


def alternatives(tokenizer, row):
    prefix = render(tokenizer, row["prompt"])
    modulus = row.get("modulus", 11)
    reasoning = trace(row, modulus=modulus)
    stem, answer = reasoning.rsplit(" = ", 1)
    target = row["states"][0]
    ending = ".</think>"
    if answer != f"{target}{ending}":
        raise ValueError("Trace has an unexpected answer boundary")
    candidates = {
        value: tokenizer.encode(f"{prefix}{stem} = {value}{ending}", add_special_tokens=False)
        for value in range(modulus)
    }
    correct = candidates[target]
    close = tokenizer.encode("</think>", add_special_tokens=False)
    if len(close) != 1 or correct[-1:] != close:
        raise ValueError("Expected a single closing thinking token")
    return {value: ids for value, ids in candidates.items() if len(ids) == len(correct)
            and ids[-1:] == close
            and sum(x != y for x, y in zip(ids, correct, strict=True)) == int(value != target)}


def schedule(tokenizer, rows):
    candidates = {row["id"]: alternatives(tokenizer, row) for row in rows}
    ids_by_gold = defaultdict(list)
    for row in rows:
        ids_by_gold[row["states"][0]].append(row["id"])
    weights = {}
    for row in rows:
        key, gold = row["id"], row["states"][0]
        if gold not in candidates[key]:
            raise ValueError("Correct trace was excluded")
        swaps = {value: sum(gold in candidates[other] for other in ids_by_gold[value])
                 for value in candidates[key] if value != gold}
        weights[key] = {value: count for value, count in swaps.items() if count}
    correct_digits, wrong_digits = Counter(), Counter()
    for row in rows:
        key, gold = row["id"], row["states"][0]
        correct_digits[gold] += sum(weights[key].values())
        wrong_digits.update(weights[key])
    if correct_digits != wrong_digits or not any(weights.values()):
        raise ValueError("Contrast schedule must balance candidate token counts")
    return candidates, weights


@torch.no_grad()
def extract(model, cfg, budget, layers, rows, candidates, weights):
    examples = [
        (candidates[row["id"]][value], None, (row["id"], value))
        for row in rows if weights[row["id"]]
        for value in (row["states"][0], *weights[row["id"]])
    ]
    hidden = {}
    hooks = [model.model.layers[index].register_forward_hook(
        lambda module, args, output, index=index: hidden.update({index: output[:, -1].float().cpu()})
    ) for index in layers]
    vectors = {index: {} for index in layers}
    try:
        for batch in batches(examples, cfg["batch_size"]):
            verify_budget(budget)
            ids, _, keys = zip(*batch, strict=True)
            model.model(torch.tensor(ids, device=model.device), use_cache=False)
            for index in layers:
                vectors[index].update(zip(keys, hidden.pop(index), strict=True))
    finally:
        for handle in hooks:
            handle.remove()
    return vectors


def direction(vectors, rows, weights):
    # Reciprocal swaps cancel any additive activation that depends only on the supplied digit.
    numerator = torch.zeros_like(next(iter(vectors.values())))
    for row in rows:
        key, correct = row["id"], row["states"][0]
        for wrong, count in weights[key].items():
            numerator += count * (vectors[key, correct] - vectors[key, wrong])
    if not torch.isfinite(numerator).all() or numerator.norm() == 0:
        raise ValueError("Invalid teacher direction")
    return torch.nn.functional.normalize(numerator, dim=0)


def score(vectors, rows, weights, axis, cfg):
    records = []
    for row in rows:
        key, correct = row["id"], row["states"][0]
        scores = {wrong: float((vectors[key, correct] - vectors[key, wrong]) @ axis)
                  for wrong in weights[key]}
        if scores:
            records.append(dict(id=key, comparisons=[
                dict(candidate=wrong, weight=weights[key][wrong], margin=margin)
                for wrong, margin in scores.items()
            ]))
    hits = np.array([sum(item["weight"] * (1 if item["margin"] > 0 else 0.5 if item["margin"] == 0 else 0)
                         for item in row["comparisons"]) for row in records])
    totals = np.array([sum(item["weight"] for item in row["comparisons"]) for row in records])
    # Resample problem IDs, keeping all comparisons for a problem together.
    rng = np.random.default_rng(cfg["data_seed"])
    picked = rng.integers(len(records), size=(cfg["bootstrap_draws"], len(records)))
    dist = hits[picked].sum(axis=1) / totals[picked].sum(axis=1)
    return dict(accuracy=float(hits.sum() / totals.sum()), covered=len(records), n=len(rows),
                comparisons=int(totals.sum()), ci95=np.quantile(dist, (0.025, 0.975)).tolist()), records


def wrapping(rows):
    return [row for row in rows if row["start"] + row["operand"] >= row.get("modulus", 11)]


def run(cfg, budget, output, *, wrap_only=False):
    require_gpu()
    model = load_model(cfg, "b0").eval()
    tokenizer = tokenizer_for(cfg)
    layers = tuple(sorted(set([*cfg["layers"], len(model.model.layers) - 1])))
    output.mkdir()
    subsets = split(DEVELOPMENT, "develop", reserved=CONFIRMATION, pair_bucket=PAIR_BUCKET)
    confirmation = split(CONFIRMATION, "confirm", reserved=CONFIRMATION, pair_bucket=PAIR_BUCKET)
    raw_groups = {"train": subsets["train"], **{f"dev-{key}": subsets[key] for key in GROUPS},
                  **{f"confirm-{key}": confirmation[key] for key in GROUPS}}
    if wrap_only:
        raw_groups = {name: wrapping(rows) for name, rows in raw_groups.items()}
    schedules = {}
    for name, rows in raw_groups.items():
        candidates, weights = schedule(tokenizer, rows)
        schedules[name] = candidates, weights
        write_rows(output / f"{name}-split.jsonl", [dict(row, weights=weights[row["id"]]) for row in rows])
    write_json(output / "locked.json", dict(
        config=identity(cfg), runtime=environment(), layers=layers, primary_layer=cfg["layers"][-1],
        development_operands=DEVELOPMENT, confirmation_operands=CONFIRMATION, pair_bucket=PAIR_BUCKET,
        wrap_only=wrap_only,
        screen=dict(accuracy_min=0.7, ci95_low_above=0.5, groups=["new_pair", "new_operand"]),
        source_sha256=file_hash(Path(__file__)),
        splits={name: file_hash(output / f"{name}-split.jsonl") for name in raw_groups},
    ))
    train = raw_groups["train"]
    candidates, weights = schedules["train"]
    vectors = extract(model, cfg, budget, layers, train, candidates, weights)
    axes = {index: direction(vectors[index], train, weights) for index in layers}
    save_file({str(index): axis for index, axis in axes.items()}, output / "directions.safetensors")
    summary = {}
    for name, rows in raw_groups.items():
        candidates, weights = schedules[name]
        features = vectors if name == "train" else extract(model, cfg, budget, layers, rows, candidates, weights)
        summary[name] = {}
        for index in layers:
            metrics, results = score(features[index], rows, weights, axes[index], cfg)
            summary[name][str(index)] = metrics
            write_rows(output / f"{name}-layer-{index}.jsonl", results)
    primary = str(cfg["layers"][-1])
    passed = all(summary[f"confirm-{group}"][primary]["accuracy"] >= 0.7 and
                 summary[f"confirm-{group}"][primary]["ci95"][0] > 0.5
                 for group in ("new_pair", "new_operand"))
    write_json(output / "report.json", dict(passed=passed, primary_layer=int(primary), metrics=summary))
    print(f"Teacher contrast gate passed={passed}", flush=True)



def transfer_groups():
    groups = {"new_modulus": [], "new_modulus_and_operand": []}
    for state, operand in product(range(13), range(1, 13)):
        group = "new_modulus_and_operand" if operand >= 11 else "new_modulus"
        groups[group].append(dict(
            id=f"mod13:{state}:{operand}", modulus=13, start=state, operand=operand,
            states=[(state + operand) % 13],
            prompt=f"Calculate ({state} + {operand}) mod 13. Return only the resulting integer.",
        ))
    return groups


def transfer(cfg, budget, output, origin):
    require_gpu()
    original = read_json(origin / "locked.json")
    if original["config"] != identity(cfg):
        raise ValueError("Transfer must use the configuration that produced the trained directions")
    primary = max(original["layers"])
    reference = original["primary_layer"]
    path = origin / "directions.safetensors"
    axes = load_file(path)
    output.mkdir()
    groups = transfer_groups()
    wrap_only = original.get("wrap_only", False)
    if wrap_only:
        groups = {name: wrapping(rows) for name, rows in groups.items()}
    tokenizer = tokenizer_for(cfg)
    model = load_model(cfg, "b0").eval()
    models = (reference, primary)
    schedules = {}
    for name, rows in groups.items():
        candidates, weights = schedule(tokenizer, rows)
        schedules[name] = candidates, weights
        write_rows(output / f"{name}-split.jsonl", [dict(row, weights=weights[row["id"]]) for row in rows])
    write_json(output / "locked.json", dict(
        config=identity(cfg), source_run=str(origin.resolve()), directions_sha256=file_hash(path),
        layers=models, primary_layer=primary, wrap_only=wrap_only,
        splits={name: file_hash(output / f"{name}-split.jsonl") for name in groups},
        screen=dict(accuracy_min=0.7, ci95_low_above=0.5),
    ))
    summary = {}
    for name, rows in groups.items():
        candidates, weights = schedules[name]
        vectors = extract(model, cfg, budget, models, rows, candidates, weights)
        summary[name] = {}
        for index in models:
            metrics, results = score(vectors[index], rows, weights, axes[str(index)], cfg)
            summary[name][str(index)] = metrics
            write_rows(output / f"{name}-layer-{index}.jsonl", results)
    passed = all(metrics[str(primary)]["accuracy"] >= 0.7 and metrics[str(primary)]["ci95"][0] > 0.5
                 for metrics in summary.values())
    write_json(output / "report.json", dict(passed=passed, primary_layer=primary, metrics=summary))
    print(f"Frozen direction transfer gate passed={passed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="latent-pilot-v7a-generalize.toml")
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--transfer-from", type=Path)
    mode.add_argument("--wrap-only", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    with exclusive(cfg["work_dir"] / ".lock"), Budget(cfg, "evaluation") as budget:
        if args.transfer_from is None:
            run(cfg, budget, args.output, wrap_only=args.wrap_only)
        else:
            transfer(cfg, budget, args.output, args.transfer_from)


if __name__ == "__main__":
    main()
