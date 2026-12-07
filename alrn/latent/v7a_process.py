"""Test whether supervising the raw sum improves a latent modular-addition slot."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import torch
from torch.nn import functional as F

from ..__main__ import exclusive
from ..common import config, file_hash, identity, read_rows, write_json, write_rows
from ..data import tokenizer_for
from ..model import environment, load_model, require_gpu
from .runtime import Budget
from .v7a_atomic import batches
from .v7a_continue import verify_budget
from .v7a_diagnose import GROUPS, profile
from .v7a_distill import LR, SEEDS, shared_step, shuffled_ids
from .v7a_generalize import checkpoint, encoded, fit, logits, new_pilot, paired, preflight

ARMS = ("answer", "shuffled", "process")
DEVELOPMENT = (2, 5)
CONFIRMATION = (1, 8)
WEIGHT = 0.5
SUM_CLASSES = 21


def arithmetic(modulus):
    for start, operand in product(range(modulus), range(1, modulus)):
        yield dict(id=f"{modulus}:{start}:{operand}", modulus=modulus, start=start, operand=operand,
                   sum=start + operand, depth=1, template="formula", states=[(start + operand) % modulus],
                   prompt=f"Calculate ({start} + {operand}) mod {modulus}. Return only the resulting integer.")


def pair_key(row):
    return tuple(sorted((row["start"], row["operand"])))


def held_groups(operands, buckets):
    groups = {name: [] for name in GROUPS}
    for row in arithmetic(11):
        start, operand = row["start"], row["operand"]
        if row["sum"] < 11:
            continue
        if operand in operands:
            groups["new_operand"].append(row)
            groups["new_wording"].append(dict(
                row, id=f"{row['id']}:wording", template="wording",
                prompt=f"Begin with {start}. Increase it by {operand} and give the residue modulo eleven.",
            ))
        elif start not in operands:
            first, second = pair_key(row)
            if (first + 2 * second) % 5 in buckets:
                groups["new_pair"].append(row)
    return groups


def split(confirmation):
    confirm = held_groups(CONFIRMATION, (0, 2, 4))
    reserved = {pair_key(row) for rows in confirm.values() for row in rows}
    if confirmation:
        groups = confirm
        held = CONFIRMATION
    else:
        groups = {name: [row for row in rows if pair_key(row) not in reserved and row["operand"] not in CONFIRMATION]
                  for name, rows in held_groups(DEVELOPMENT, (1, 3)).items()}
        held = (*CONFIRMATION, *DEVELOPMENT)
    excluded = reserved | {pair_key(row) for rows in groups.values() for row in rows}
    train = [row for modulus in (7, 9, 11) for row in arithmetic(modulus)
             if row["operand"] not in held and pair_key(row) not in excluded]
    if not train or any(not rows for rows in groups.values()):
        raise ValueError("Empty arithmetic split")
    return {"train": train, **groups}


def read_rounds(pilot, ids):
    trace = []
    values = pilot(ids, None, read_state=True, state_trace=True, observe_state=trace.append)[2]
    hidden, = trace
    if hidden.shape[1] != 3:
        raise ValueError("Require the base slot and two extra rounds")
    intermediate = pilot.model.model.embedding_norm(hidden[:, 1]).float()
    return intermediate, values[:, -1]


def trial(model, tokenizer, cfg, budget, directory, data, sums, arm, seed, steps, cadence, develop):
    pilot = new_pilot(model, cfg, tokenizer, "local", seed)
    if arm != "answer":
        pilot.sum_head = torch.nn.Linear(model.config.hidden_size, SUM_CLASSES, device=model.device)

    def evaluate(current):
        metrics, rows = profile(current, data, cfg, budget, logits)
        return -metrics["new_pair" if develop else "train"]["loss"], rows, {"diagnostics": metrics}

    def objective(current, ids, labels, rows):
        intermediate, final = read_rounds(current, ids)
        ce = F.cross_entropy(final, labels[:, 0])
        if arm == "answer":
            return ce, {}
        labels = torch.tensor([sums[row["id"]] for row in rows], device=ids.device)
        sum_loss = F.cross_entropy(current.sum_head(intermediate), labels)
        return ce + WEIGHT * sum_loss, dict(batch_answer_loss=float(ce.detach()), batch_sum_loss=float(sum_loss.detach()))

    fit(pilot, data["train"], (), cfg, budget, directory, seed, LR, steps, cadence,
        evaluate=evaluate, training_loss=objective)
    return read_rows(directory / "training.jsonl")


def prepare(tokenizer, directory, confirmation, seed):
    directory.mkdir()
    raw = split(confirmation)
    for group, rows in raw.items():
        write_rows(directory / f"{group}.jsonl", rows)
    sums = {row["id"]: row["sum"] for row in raw["train"]}
    donors = shuffled_ids([dict(row, states=[row["sum"]]) for row in raw["train"]], seed)
    write_rows(directory / "shuffled-sums.jsonl", [dict(id=key, donor_id=donor) for key, donor in sorted(donors.items())])
    return ({group: encoded(tokenizer, rows) for group, rows in raw.items()},
            dict(answer={}, process=sums, shuffled={key: sums[donor] for key, donor in donors.items()}))


def fit_sum_probe(hidden, targets):
    # Dual ridge has one coefficient row per training example and does not adapt the backbone.
    mean = hidden.mean(0)
    x = F.normalize(hidden - mean)
    gram = x @ x.T + 0.1 * torch.eye(len(x))
    weights = x.T @ torch.linalg.solve(gram, F.one_hot(targets, SUM_CLASSES).float())
    return mean, weights


@torch.no_grad()
def inspect(pilot, data, cfg, budget):
    by_group = {}
    for group, rows in data.items():
        features, final, cases = [], [], []
        for batch in batches(rows, cfg["batch_size"]):
            verify_budget(budget)
            ids, _, batch_rows = zip(*batch, strict=True)
            hidden, scores = read_rounds(pilot, torch.tensor(ids, device=pilot.model.device))
            features.append(hidden.cpu())
            final.extend(scores.argmax(-1).tolist())
            cases.extend(batch_rows)
        by_group[group] = torch.cat(features), final, cases
    x, _, cases = by_group["train"]
    center, probe = fit_sum_probe(x, torch.tensor([row["sum"] for row in cases]))
    report, records = {}, []
    for group, (hidden, guesses, rows) in by_group.items():
        sums = (F.normalize(hidden - center) @ probe).argmax(-1).tolist()
        direct = (pilot.sum_head(hidden.to(pilot.model.device)).argmax(-1).tolist()
                  if hasattr(pilot, "sum_head") else [None] * len(rows))
        outcomes = [dict(
            id=row["id"], pair=pair_key(row), group=group, expected_sum=row["sum"], predicted_sum=pred_sum,
            supervised_sum=raw_sum, expected_remainder=row["states"][0], predicted_remainder=pred_rem,
            sum_correct=pred_sum == row["sum"], correct=pred_rem == row["states"][0],
        ) for row, pred_sum, pred_rem, raw_sum in zip(rows, sums, guesses, direct, strict=True)]
        both = sum(row["sum_correct"] and row["correct"] for row in outcomes)
        sum_hits = sum(row["sum_correct"] for row in outcomes)
        final_hits = sum(row["correct"] for row in outcomes)
        report[group] = dict(n=len(rows), sum_correct=sum_hits, final_correct=final_hits, both_correct=both,
                             sum_only=sum_hits - both, final_only=final_hits - both,
                             supervised_sum_correct=sum(row["supervised_sum"] == row["expected_sum"]
                                                        for row in outcomes) if direct[0] is not None else None)
        records.extend(outcomes)
    return report, records



def clustered(rows, metric):
    clusters = defaultdict(list)
    for row in rows:
        clusters[tuple(row["pair"])].append(row[metric])
    return [dict(id=f"{first}:{second}", correct=sum(values) / len(values))
            for (first, second), values in sorted(clusters.items())]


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
    data, sums = prepare(tokenizer, dev, False, cfg["data_seed"])
    preflight(model, cfg, tokenizer, data["train"][0], output / "preflight")
    logs = [trial(model, tokenizer, cfg, budget, dev / arm, data, sums[arm], arm, 42, steps, cadence, True)
            for arm in ARMS]
    selected = shared_step(logs)
    confirm = output / "confirm"
    data, sums = prepare(tokenizer, confirm, True, cfg["data_seed"])
    write_json(output / "locked.json", dict(
        config=identity(cfg), runtime=environment(), seeds=seeds, smoke=smoke,
        max_development_steps=steps, selected_step=selected, learning_rate=LR, sum_weight=WEIGHT,
        training_moduli=(7, 9, 11), development_operands=DEVELOPMENT, confirmation_operands=CONFIRMATION,
        source_sha256=file_hash(Path(__file__)),
        confirmation={path.name: file_hash(path) for path in sorted(confirm.iterdir())},
        gate=dict(min_final_accuracy=0.5, min_ci95_lower_above=0, groups=["new_pair"],
                  controls=["answer", "shuffled"]),
    ))
    for arm, seed in product(ARMS, seeds):
        trial(model, tokenizer, cfg, budget, confirm / f"{arm}-{seed}", {"train": data["train"]},
              sums[arm], arm, seed, selected, selected, False)
    metrics = {}
    groups = {group: {arm: [] for arm in ARMS} for group in data}
    for arm, seed in product(ARMS, seeds):
        pilot = new_pilot(model, cfg, tokenizer, "local", seed)
        if arm != "answer":
            pilot.sum_head = torch.nn.Linear(model.config.hidden_size, SUM_CLASSES, device=model.device)
        checkpoint(pilot, confirm / f"{arm}-{seed}" / "best.safetensors")
        metrics[f"{arm}-{seed}"], results = inspect(pilot, data, cfg, budget)
        write_rows(confirm / f"results-{arm}-{seed}.jsonl", results)
        for group in data:
            groups[group][arm].append(sorted((row for row in results if row["group"] == group),
                                             key=lambda row: row["id"]))
    def effects_for(metric):
        return {group: paired({arm: [clustered(rows, metric) for rows in trials]
                               for arm, trials in runs.items()}, ARMS, cfg) for group, runs in groups.items()}

    effects = effects_for("correct")
    sum_effects = effects_for("sum_correct")
    new_pair = [metrics[f"process-{seed}"]["new_pair"] for seed in seeds]
    acc = sum(row["final_correct"] for row in new_pair) / sum(row["n"] for row in new_pair)
    passed = not smoke and acc >= 0.5 and all(
        effects["new_pair"][f"process-{arm}"]["ci95"][0] > 0 for arm in ("answer", "shuffled")
    )
    write_json(output / "report.json", dict(passed=passed, smoke=smoke, metrics=metrics,
                                            final_effects=effects, sum_probe_effects=sum_effects))
    print(f"Process supervision gate passed={passed}", flush=True)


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
