"""Locate the bottleneck in learning and generalizing a single mod-11 transition."""

import argparse
from itertools import product
from pathlib import Path
import re

import torch
from torch.nn import functional as F

from ..__main__ import exclusive
from ..common import config, file_hash, identity, read_rows, write_json, write_rows
from ..data import render, state_states, tokenizer_for
from ..model import detach, environment, load_model, require_gpu
from .runtime import Budget
from .v7a_atomic import batches
from .v7a_continue import verify_budget
from .v7a_generalize import checkpoint, encoded, fit, logits, new_pilot, preflight

ARMS = {"probe": 1e-3, "b3": 1e-3, "local": 2e-4}
FOLDS = ((1, 4), (3, 7))
CONFIRMATION = (9, 10)
SEEDS = (123, 2026)
GROUPS = ("new_pair", "new_operand", "new_wording")


def split(held, wording, *, reserved=CONFIRMATION, pair_bucket=0):
    cohort = {name: [] for name in ("train", *GROUPS)}
    for state, operand in product(range(11), range(1, 11)):
        residue = (state + 2 * operand) % 5
        confirming = held == reserved
        if not confirming and (operand in reserved or residue == pair_bucket):
            continue
        expected = state_states([("+", operand)], state, 1, 11)[1:]
        group = ("new_operand" if operand in held else
                 "new_pair" if residue == (pair_bucket if confirming else (pair_bucket + 1) % 5) else "train")
        prompt = f"Calculate ({state} + {operand}) mod 11. Return only the resulting integer."
        base = dict(id=f"{group}:{state}:{operand}", depth=1, template="seen",
                    start=state, operand=operand, states=expected, prompt=prompt)
        cohort[group].append(base)
        if group == "new_operand":
            alternate = (f"Start at {state} on a clock numbered 0 through 10. Move forward "
                         f"{operand} ticks. Reply with the number you land on." if wording == "confirm"
                         else f"In arithmetic modulo 11, begin with {state} and increase it by {operand}. "
                              "Which residue do you obtain? Give the integer alone.")
            cohort["new_wording"].append(dict(base, id=f"new_wording:{state}:{operand}",
                                             template=wording, prompt=alternate))
    train = {(row["start"], row["operand"]) for row in cohort["train"]}
    for group in GROUPS:
        assert train.isdisjoint((row["start"], row["operand"]) for row in cohort[group])
    assert {row["operand"] for row in cohort["train"]}.isdisjoint(held)
    return cohort


def probe_logits(pilot, ids, depth):
    hidden = []
    layer = pilot.model.model.layers[pilot.layers[-1]]
    handle = layer.register_forward_hook(lambda module, args, result: hidden.append(result[:, -1:]))
    try:
        with torch.no_grad():
            pilot.model.model(ids, use_cache=False)
    finally:
        handle.remove()
    return pilot.state_head(pilot.model.model.embedding_norm(hidden[0]).float())


def pilot_for(model, cfg, tokenizer, arm, seed):
    return new_pilot(model, cfg, tokenizer, "b0" if arm == "probe" else arm, seed)


@torch.no_grad()
def profile(pilot, data, cfg, budget, predict):
    metrics, results = {}, []
    for group, rows in data.items():
        losses = hits = 0
        for batch in batches(rows, cfg["batch_size"]):
            verify_budget(budget)
            ids, targets, cases = zip(*batch, strict=True)
            ids = torch.tensor(ids, device=pilot.model.device)
            targets = torch.tensor(targets, device=pilot.model.device)[:, 0]
            scores = predict(pilot, ids, 1)[:, 0]
            losses += F.cross_entropy(scores, targets, reduction="sum").item()
            for row, guess, target in zip(cases, scores.argmax(-1).tolist(), targets.tolist(), strict=True):
                hits += guess == target
                results.append(dict(id=row["id"], group=group, expected=target, predicted=guess,
                                    correct=guess == target))
        metrics[group] = dict(accuracy=hits / len(rows), loss=losses / len(rows), correct=hits, n=len(rows))
    return metrics, results


@torch.inference_mode()
def text_baseline(model, tokenizer, data, cfg, budget, max_tokens):
    detach(model, cfg)
    tokenizer.padding_side = "left"
    results = []
    for group, rows in data.items():
        for start in range(0, len(rows), cfg["batch_size"]):
            verify_budget(budget)
            chunk = rows[start:start + cfg["batch_size"]]
            prompts = [render(tokenizer, row["prompt"]) for row in chunk]
            inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(model.device)
            output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
            completion = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:],
                                                skip_special_tokens=False)
            for row, text in zip(chunk, completion, strict=True):
                _, boundary, answer = text.partition("</think>")
                answer = answer.split(tokenizer.eos_token or "<|im_end|>", 1)[0].strip()
                number = re.fullmatch(r"(?:\\boxed\{([0-9]+)\}|([0-9]+))\.?", answer)
                guess = int(number.group(1) or number.group(2)) if boundary and number else None
                results.append(dict(id=row["id"], group=group, expected=row["states"][0], predicted=guess,
                                    correct=guess == row["states"][0], closed_thinking=bool(boundary),
                                    completion=text))
    return results


def trial(model, cfg, tokenizer, budget, directory, raw, arm, seed, steps, cadence, *, develop):
    pilot = pilot_for(model, cfg, tokenizer, arm, seed)
    data = {group: encoded(tokenizer, rows) for group, rows in raw.items()
            if develop or group == "train"}
    predict = probe_logits if arm == "probe" else logits

    def evaluate(current):
        metrics, rows = profile(current, data, cfg, budget, predict)
        utility = (-sum(metrics[group]["loss"] for group in GROUPS) / len(GROUPS)
                   if develop else -metrics["train"]["loss"])
        return utility, rows, {"diagnostics": metrics}

    fit(pilot, data["train"], (), cfg, budget, directory, seed, ARMS[arm], steps, cadence,
        predict=predict, evaluate=evaluate)
    return read_rows(directory / "training.jsonl")


def pick_step(folds):
    by_step = {}
    for records in folds:
        for record in records:
            metrics = record["diagnostics"]
            by_step.setdefault(record["step"], []).append(
                sum(metrics[group]["loss"] for group in GROUPS) / len(GROUPS)
            )
    assert all(len(samples) == len(folds) for samples in by_step.values())
    return min(by_step, key=lambda step: (sum(by_step[step]), step))


def run(cfg, output, budget, smoke):
    require_gpu()
    assert (cfg["rank"], cfg["state_modulus"], cfg["layers"][-1]) == (16, 11, 16)
    tokenizer = tokenizer_for(cfg)
    model = load_model(cfg, "b0")
    output.mkdir()
    confirmation = split(CONFIRMATION, "confirm")
    develop = [split(held, "develop") for held in FOLDS]
    data_dir = output / "splits"
    split_files = {}
    for name, groups in [("confirm", confirmation), *[(f"dev-{i}", raw) for i, raw in enumerate(develop)]]:
        for group, rows in groups.items():
            path = data_dir / f"{name}-{group}.jsonl"
            write_rows(path, rows)
            split_files[path.name] = file_hash(path)
    write_json(output / "manifest.json", dict(
        config=identity(cfg), runtime=environment(), smoke=smoke, split_sha256=split_files,
        sources={str(path.name): file_hash(path) for path in (
            Path(__file__), Path(__file__).with_name("v7a_generalize.py"),
            Path(__file__).with_name("v7a.py"), Path(__file__).parents[1] / "model.py",
        )},
    ))
    preflight(model, cfg, tokenizer, encoded(tokenizer, develop[0]["train"][:1])[0], output / "preflight")
    steps, cadence = (2, 1) if smoke else (300, 50)
    seeds = SEEDS[:1] if smoke else SEEDS
    chosen = {}
    for arm in ARMS:
        logs = [trial(model, cfg, tokenizer, budget, output / f"dev-{index}-{arm}", raw, arm, 42,
                      steps, cadence, develop=True) for index, raw in enumerate(develop)]
        chosen[arm] = pick_step(logs)
    write_json(output / "locked.json", dict(steps=chosen, learning_rates=ARMS, seeds=seeds,
                                          selection="mean validation NLL across folds and groups",
                                          confirm_split_hashes={k: v for k, v in split_files.items()
                                                                if k.startswith("confirm-")}))
    # Final refits only see training rows. Score each held-out group after every refit completes.
    for arm, seed in product(ARMS, seeds):
        trial(model, cfg, tokenizer, budget, output / f"confirm-{arm}-{seed}", confirmation,
              arm, seed, chosen[arm], chosen[arm], develop=False)
    report = {}
    data = {group: encoded(tokenizer, rows) for group, rows in confirmation.items()}
    for arm, seed in product(ARMS, seeds):
        pilot = pilot_for(model, cfg, tokenizer, arm, seed)
        checkpoint(pilot, output / f"confirm-{arm}-{seed}" / "best.safetensors")
        predict = probe_logits if arm == "probe" else logits
        metrics, rows = profile(pilot, data, cfg, budget, predict)
        write_rows(output / f"results-{arm}-{seed}.jsonl", rows)
        report[f"{arm}-{seed}"] = metrics
    rows = text_baseline(model, tokenizer, confirmation, cfg, budget, 4 if smoke else 256)
    write_rows(output / "results-b0-text.jsonl", rows)
    report["b0-text"] = {}
    for group in confirmation:
        group_rows = [row for row in rows if row["group"] == group]
        hits = sum(row["correct"] for row in group_rows)
        report["b0-text"][group] = dict(accuracy=hits / len(group_rows), correct=hits, n=len(group_rows),
                                        closed_thinking=sum(row["closed_thinking"] for row in group_rows))
    write_json(output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="latent-pilot-v7a-generalize.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    with exclusive(cfg["work_dir"] / ".lock"), Budget(cfg, "smoke" if args.smoke else "pilot") as budget:
        run(cfg, args.output, budget, args.smoke)


if __name__ == "__main__":
    main()
