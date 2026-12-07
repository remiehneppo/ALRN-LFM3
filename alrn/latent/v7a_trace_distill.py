"""Distill a verified teacher correctness score into a one-slot answer readout."""

import argparse
from itertools import product
from pathlib import Path
import re

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from ..__main__ import exclusive
from ..common import config, file_hash, identity, read_json, read_rows, write_json, write_rows
from ..data import render, tokenizer_for
from ..model import detach, environment, load_model, require_gpu
from .runtime import Budget
from .v7a_atomic import batches
from .v7a_continue import verify_budget
from .v7a_diagnose import GROUPS, profile, split, text_baseline
from .v7a_distill import LR, SEEDS, shared_step, shuffled_ids
from .v7a_generalize import checkpoint, encoded, fit, logits, new_pilot, paired, preflight
from .v7a_trace_probe import CONFIRMATION, DEVELOPMENT, PAIR_BUCKET, alternatives, extract, wrapping

ARMS = ("answer", "shuffled", "distill")
WEIGHT = 0.5


def soft_targets(scores):
    centered = scores - scores.mean(dim=1, keepdim=True)
    scale = centered.square().mean().sqrt()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("Teacher scores must have finite nonzero variation")
    return torch.softmax(centered / scale, dim=-1), float(scale)


def make_targets(model, tokenizer, cfg, budget, directory, rows, axis, layer):
    candidates = {row["id"]: alternatives(tokenizer, row) for row in rows}
    if any(len(values) != 11 for values in candidates.values()):
        raise ValueError("The soft-target comparison requires all 11 position-matched candidates")
    weights = {row["id"]: {value: 1 for value in range(11) if value != row["states"][0]} for row in rows}
    vectors = extract(model, cfg, budget, (layer,), rows, candidates, weights)[layer]
    scores = torch.stack([torch.stack([vectors[row["id"], value] @ axis for value in range(11)]) for row in rows])
    probabilities, scale = soft_targets(scores)
    by_id = {row["id"]: values.clone() for row, values in zip(rows, probabilities, strict=True)}
    write_json(directory / "teacher.json", dict(
        layer=layer, scale=scale, n=len(rows),
        correct=sum(int(torch.argmax(by_id[row["id"]])) == row["states"][0] for row in rows),
    ))
    return by_id


@torch.no_grad()
def make_text_targets(model, tokenizer, cfg, budget, directory, rows):
    generated = text_baseline(model, tokenizer, {"train": rows}, cfg, budget, 512)
    examples = []
    for row, result in zip(rows, generated, strict=True):
        if row["id"] != result["id"]:
            raise ValueError("Teacher predictions are out of order")
        if not result["correct"]:
            continue
        reasoning, _, answer = result["completion"].partition("</think>")
        formatting = re.match(r"\s*(?:\\boxed\{)?", answer).group()
        prompt = render(tokenizer, row["prompt"]) + reasoning + "</think>" + formatting
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        candidates = [tokenizer.encode(prompt + str(value), add_special_tokens=False) for value in range(11)]
        if any(tokens[:-1] != prefix for tokens in candidates):
            continue
        choices = [tokens[-1] for tokens in candidates]
        if len(set(choices)) != 11:
            continue
        examples.append((prefix, row["states"], (row["id"], choices)))
    by_id = {}
    for batch in batches(examples, cfg["batch_size"]):
        verify_budget(budget)
        ids, labels, keys = zip(*batch, strict=True)
        output = model(torch.tensor(ids, device=model.device), use_cache=False, logits_to_keep=1)
        choices = torch.tensor([choices for _, choices in keys], device=model.device)
        scores = output.logits[:, -1].float().gather(1, choices)
        for (key, _), gold, values in zip(keys, labels, scores.cpu(), strict=True):
            if int(values.argmax()) == gold[0]:
                by_id[key] = (values / 2.0).softmax(-1)
    if not by_id:
        raise ValueError("No verified and token-aligned text teacher answers")
    write_rows(directory / "teacher-text.jsonl", [dict(row, retained=row["id"] in by_id) for row in generated])
    write_json(directory / "teacher.json", dict(n=len(rows), correct=sum(row["correct"] for row in generated),
                                               retained=len(by_id), temperature=2.0))
    return by_id


def trial(model, tokenizer, cfg, budget, output, data, targets, seed, steps, cadence, develop):
    pilot = new_pilot(model, cfg, tokenizer, "local", seed)

    def evaluate(current):
        metrics, records = profile(current, data, cfg, budget, logits)
        return -metrics["new_pair" if develop else "train"]["loss"], records, {"diagnostics": metrics}

    def objective(current, ids, labels, rows):
        predictions = logits(current, ids, 1)[:, 0]
        ce = F.cross_entropy(predictions, labels[:, 0])
        if not targets:
            return ce, {}
        teacher = torch.stack([targets[row["id"]] for row in rows]).to(ids.device)
        kl = F.kl_div(predictions.log_softmax(dim=-1), teacher, reduction="batchmean")
        return ce + WEIGHT * kl, dict(batch_answer_loss=float(ce.detach()), batch_teacher_kl=float(kl.detach()))

    fit(pilot, data["train"], (), cfg, budget, output, seed, LR, steps, cadence,
        evaluate=evaluate, training_loss=objective)
    return read_rows(output / "training.jsonl")


def prepare(model, tokenizer, cfg, budget, directory, held, axis, layer):
    directory.mkdir()
    detach(model, cfg)
    raw = split(held, "confirm" if held == CONFIRMATION else "develop",
                reserved=CONFIRMATION, pair_bucket=PAIR_BUCKET)
    raw = {group: wrapping(rows) for group, rows in raw.items()}
    by_id = (make_text_targets(model, tokenizer, cfg, budget, directory, raw["train"]) if axis is None
             else make_targets(model, tokenizer, cfg, budget, directory, raw["train"], axis, layer))
    raw["train"] = [row for row in raw["train"] if row["id"] in by_id]
    for group, rows in raw.items():
        write_rows(directory / f"{group}.jsonl", rows)
    donors = shuffled_ids(raw["train"], cfg["data_seed"])
    write_rows(directory / "shuffled-targets.jsonl", [dict(id=key, donor_id=value)
                                                     for key, value in sorted(donors.items())])
    save_file(by_id, directory / "teacher-probabilities.safetensors")
    return ({group: encoded(tokenizer, rows) for group, rows in raw.items()},
            dict(answer={}, distill=by_id, shuffled={key: by_id[donor] for key, donor in donors.items()}))


def run(cfg, budget, output, source, transfer, smoke, *, text_teacher=None):
    require_gpu()
    if text_teacher is not None:
        transfer = text_teacher
        verification = read_json(transfer / "report.json")
        provenance = read_json(transfer / "locked.json")
        if not verification["passed"] or provenance["config"] != identity(cfg):
            raise ValueError("Require a text teacher that passed the frozen top-1 control")
        axis = layer = direction_path = None
    else:
        direction_path = source / "directions.safetensors"
        provenance = read_json(transfer / "locked.json")
        verification = read_json(transfer / "report.json")
        layer = verification["primary_layer"]
        if (not verification["passed"] or not provenance["wrap_only"]
                or provenance["directions_sha256"] != file_hash(direction_path)
                or provenance["config"] != identity(cfg)):
            raise ValueError("Require the frozen direction that passed wrap-only transfer")
        origin = read_json(source / "locked.json")
        if (not origin["wrap_only"] or tuple(origin["confirmation_operands"]) != CONFIRMATION
                or origin["pair_bucket"] != PAIR_BUCKET):
            raise ValueError("The teacher fit must exclude the student confirmation problems")
        axis = load_file(direction_path)[str(layer)]
    model = load_model(cfg, "b0")
    tokenizer = tokenizer_for(cfg)
    steps, cadence = (2, 1) if smoke else (100, 25)
    seeds = SEEDS[:1] if smoke else SEEDS
    output.mkdir()
    preflight_rows = wrapping(split(DEVELOPMENT, "develop", reserved=CONFIRMATION,
                                    pair_bucket=PAIR_BUCKET)["train"])
    preflight(model, cfg, tokenizer, encoded(tokenizer, preflight_rows[:1])[0], output / "preflight")
    development = output / "develop"
    data, targets = prepare(model, tokenizer, cfg, budget, development, DEVELOPMENT, axis, layer)
    logs = [trial(model, tokenizer, cfg, budget, development / arm, data, targets[arm], 42, steps, cadence, True)
            for arm in ARMS]
    selected = shared_step(logs)
    confirmation = output / "confirm"
    data, targets = prepare(model, tokenizer, cfg, budget, confirmation, CONFIRMATION, axis, layer)
    write_json(output / "locked.json", dict(config=identity(cfg), runtime=environment(), smoke=smoke, seeds=seeds,
               steps=selected, max_development_steps=steps, learning_rate=LR, kl_weight=WEIGHT,
               teacher_layer=layer, text_teacher=text_teacher is not None,
               directions_sha256=file_hash(direction_path) if direction_path else None,
               transfer_report_sha256=file_hash(transfer / "report.json"), source_sha256=file_hash(Path(__file__)),
               confirmation={path.name: file_hash(path) for path in sorted(confirmation.iterdir())},
               screening_gate=dict(accuracy_min=0.5, ci95_low_above=0, comparator_arms=["answer", "shuffled"])))
    for arm, seed in product(ARMS, seeds):
        trial(model, tokenizer, cfg, budget, confirmation / f"{arm}-{seed}", {"train": data["train"]},
              targets[arm], seed, selected, selected, False)
    results = {}
    by_group = {group: {arm: [] for arm in ARMS} for group in data}
    for arm, seed in product(ARMS, seeds):
        pilot = new_pilot(model, cfg, tokenizer, "local", seed)
        checkpoint(pilot, confirmation / f"{arm}-{seed}" / "best.safetensors")
        results[f"{arm}-{seed}"], records = profile(pilot, data, cfg, budget, logits)
        write_rows(confirmation / f"test-{arm}-{seed}.jsonl", records)
        for group in data:
            by_group[group][arm].append(sorted((r for r in records if r["group"] == group), key=lambda r: r["id"]))
    effects = {group: paired(by_group[group], ARMS, cfg) for group in data}
    acc = np.mean([results[f"distill-{seed}"]["new_pair"]["accuracy"] for seed in seeds])
    passed = bool(not smoke and acc >= 0.5 and all(
        effects["new_pair"][f"distill-{arm}"]["ci95"][0] > 0 for arm in ("answer", "shuffled")
    ))
    write_json(output / "report.json", dict(passed=passed, smoke=smoke, metrics=results, comparisons=effects))
    print(f"Slot teacher-score gate passed={passed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="latent-pilot-v7a-generalize.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--text-teacher", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.text_teacher is None and (args.source is None or args.transfer is None):
        parser.error("Supply --source and --transfer or --text-teacher")
    if args.text_teacher is not None and (args.source is not None or args.transfer is not None):
        parser.error("--text-teacher cannot be combined with --source or --transfer")
    cfg = config(args.config)
    with exclusive(cfg["work_dir"] / ".lock"), Budget(cfg, "smoke" if args.smoke else "pilot") as budget:
        run(cfg, budget, args.output, args.source, args.transfer, args.smoke, text_teacher=args.text_teacher)


if __name__ == "__main__":
    main()
