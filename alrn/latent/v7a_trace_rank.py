"""Fit a frozen-teacher candidate ranker and verify its held-out top-1 accuracy."""

import argparse
from itertools import product
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from ..__main__ import exclusive
from ..common import config, file_hash, identity, read_json, read_rows, write_json, write_rows
from ..data import tokenizer_for
from ..model import environment, load_model, require_gpu
from .runtime import Budget
from .v7a_diagnose import text_baseline
from .v7a_generalize import paired
from .v7a_trace_probe import alternatives, extract

FIT_MODULI = (7, 9, 12, 15)
DEV_MODULI = (8, 10)
TEST_MODULI = (11, 13)
PENALTIES = (0.01, 0.1, 1.0)


def cases(moduli, *, max_operand=None):
    return [
        dict(id=f"{modulus}:{start}:{operand}", modulus=modulus, start=start, operand=operand,
             states=[(start + operand) % modulus],
             prompt=f"Calculate ({start} + {operand}) mod {modulus}. Return only the resulting integer.")
        for modulus in moduli for start, operand in product(range(modulus), range(1, modulus))
        if start + operand >= modulus and (max_operand is None or operand <= max_operand)
    ]


def features(model, tokenizer, cfg, budget, layers, rows):
    candidates = {row["id"]: alternatives(tokenizer, row) for row in rows}
    weights = {row["id"]: {value: 1 for value in candidates[row["id"]]
                           if value != row["states"][0]} for row in rows}
    if any(len(candidates[row["id"]]) != row["modulus"] for row in rows):
        raise ValueError("Top-1 requires every residue to have a position-matched candidate")
    vectors = extract(model, cfg, budget, layers, rows, candidates, weights)
    size = max(row["modulus"] for row in rows)
    gold = torch.tensor([row["states"][0] for row in rows])
    mask = torch.arange(size)[None, :] < torch.tensor([row["modulus"] for row in rows])[:, None]
    matrices = {}
    for layer, by_key in vectors.items():
        reference = next(iter(by_key.values()))
        hidden = reference.new_zeros((len(rows), size, reference.numel()))
        hidden[mask] = torch.stack([by_key[row["id"], value] for row in rows for value in range(row["modulus"])])
        matrices[layer] = hidden
    return matrices, mask, gold


def centered(features, mask):
    mean = (features * mask[..., None]).sum(dim=1, keepdim=True) / mask.sum(dim=1)[:, None, None]
    return (features - mean).masked_fill(~mask[..., None], 0)


def candidate_scores(features, mask, axis):
    return (features @ axis).masked_fill(~mask, -torch.inf)


def fit_axis(features, mask, gold, penalty):
    # Each list is one problem. Cross-entropy optimizes rank one over the complete candidate list.
    scale = features.norm(dim=-1).square().sum().div(mask.sum()).sqrt()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("Candidate activations must have finite nonzero variation")
    scaled = features / scale
    axis = torch.zeros(features.shape[-1], requires_grad=True, device=features.device)
    optimizer = torch.optim.LBFGS([axis], max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(candidate_scores(scaled, mask, axis), gold) + penalty * axis.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    if not torch.isfinite(axis).all():
        raise ValueError("Nonfinite candidate ranker")
    return axis.detach() / scale


def measure(scores, gold):
    ranks = (scores > scores.gather(1, gold[:, None])).sum(dim=1) + 1
    # Use the deterministic argmax for scoring, including ties.
    correct = scores.argmax(dim=1).eq(gold)
    return dict(correct=int(correct.sum()), n=len(gold), accuracy=float(correct.double().mean()),
                mean_reciprocal_rank=float(ranks.double().reciprocal().mean()),
                nll=float(F.cross_entropy(scores, gold)))


def records(scores, rows):
    predicted = scores.argmax(dim=1).tolist()
    return [dict(id=row["id"], expected=row["states"][0], predicted=guess,
                 correct=guess == row["states"][0],
                 scores=logits[:row["modulus"]].tolist())
            for row, guess, logits in zip(rows, predicted, scores, strict=True)]


def run(cfg, budget, output, source):
    require_gpu()
    origin = read_json(source / "locked.json")
    if not origin["wrap_only"] or origin["config"] != identity(cfg):
        raise ValueError("Expected a matched frozen teacher trained on wrap-only traces")
    old_path = source / "directions.safetensors"
    old = load_file(old_path)
    layers = (origin["primary_layer"], max(origin["layers"]))
    output.mkdir()
    model = load_model(cfg, "b0").eval()
    tokenizer = tokenizer_for(cfg)
    groups = {"fit": cases(FIT_MODULI, max_operand=10), "dev": cases(DEV_MODULI),
              **{f"mod{modulus}": cases((modulus,)) for modulus in TEST_MODULI}}
    old_train = {(row["start"], row["operand"]) for row in read_rows(source / "train-split.jsonl")}
    groups["mod11"] = [row for row in groups["mod11"] if (row["start"], row["operand"]) not in old_train]
    for key, rows in groups.items():
        write_rows(output / f"{key}-split.jsonl", rows)
    train, train_mask, train_gold = features(model, tokenizer, cfg, budget, layers, groups["fit"])
    dev, dev_mask, dev_gold = features(model, tokenizer, cfg, budget, layers, groups["dev"])
    candidates = {}
    search = []
    for layer, penalty in product(layers, PENALTIES):
        axis = fit_axis(centered(train[layer], train_mask).to(model.device), train_mask.to(model.device),
                       train_gold.to(model.device), penalty).cpu()
        candidates[layer, penalty] = axis
        search.append(dict(layer=layer, penalty=penalty,
                           **measure(candidate_scores(centered(dev[layer], dev_mask), dev_mask, axis), dev_gold)))
    selected = max(search, key=lambda row: (row["accuracy"], -row["nll"]))
    layer = selected["layer"]
    axis = candidates[layer, selected["penalty"]]
    final_layer = layers[-1]
    train_final = centered(train[final_layer], train_mask)
    refit = F.normalize(train_final[torch.arange(len(train_gold)), train_gold].mean(dim=0), dim=0)
    write_rows(output / "development.jsonl", search)
    axis_path = output / "ranker.safetensors"
    save_file({"listwise": axis, "mean_refit": refit}, axis_path)
    write_json(output / "locked.json", dict(
        config=identity(cfg), runtime=environment(), selected=selected, frozen_baseline_layer=final_layer,
        ranker_sha256=file_hash(axis_path), prior_axis_sha256=file_hash(old_path),
        source_sha256=file_hash(Path(__file__)),
        splits={name: file_hash(output / f"{name}-split.jsonl") for name in groups},
        gate=dict(min_top1=0.65, min_new_operands_top1=0.5, min_paired_ci_low_above=0),
    ))
    scores_by_group = {}
    for name in ("mod11", "mod13"):
        matrix, mask, gold = features(model, tokenizer, cfg, budget, layers, groups[name])
        prior = centered(matrix[final_layer], mask)
        scores_by_group[name] = {
            "frozen": candidate_scores(prior, mask, old[str(final_layer)]),
            "mean_refit": candidate_scores(prior, mask, refit),
            "listwise": candidate_scores(centered(matrix[layer], mask), mask, axis),
        }
    indices = [i for i, row in enumerate(groups["mod13"]) if row["operand"] >= 11]
    groups["mod13-new_operand"] = [groups["mod13"][i] for i in indices]
    scores_by_group["mod13-new_operand"] = {arm: scores[indices] for arm, scores in scores_by_group["mod13"].items()}
    report = {}
    for group, scores in scores_by_group.items():
        rows = groups[group]
        gold = torch.tensor([row["states"][0] for row in rows])
        results = {arm: records(logits, rows) for arm, logits in scores.items()}
        for arm, outcomes in results.items():
            write_rows(output / f"{group}-{arm}.jsonl", outcomes)
        report[group] = dict(metrics={arm: measure(logits, gold) for arm, logits in scores.items()},
                             effects=paired({arm: [rows] for arm, rows in results.items()}, tuple(results), cfg))
    passed = all(
        values["metrics"]["listwise"]["accuracy"] >= (0.5 if group.endswith("new_operand") else 0.65)
        and values["effects"]["listwise-frozen"]["ci95"][0] > 0
        for group, values in report.items()
    )
    write_json(output / "report.json", dict(passed=passed, selected=selected, groups=report))
    print(f"Teacher top-1 gate passed={passed}", flush=True)



def compare_text(cfg, budget, output, source):
    require_gpu()
    lock = read_json(source / "locked.json")
    if lock["config"] != identity(cfg):
        raise ValueError("The text control must use the same frozen backbone configuration")
    groups = {}
    for group in ("mod11", "mod13"):
        path = source / f"{group}-split.jsonl"
        if file_hash(path) != lock["splits"][group]:
            raise ValueError(f"Changed split: {group}")
        groups[group] = read_rows(path)
    frozen = {group: read_rows(source / f"{group}-frozen.jsonl") for group in groups}
    ranker = {group: read_rows(source / f"{group}-listwise.jsonl") for group in groups}
    output.mkdir()
    cap = 512
    write_json(output / "locked.json", dict(config=identity(cfg), source=str(source.resolve()),
                                           max_new_tokens=cap, splits={group: lock["splits"][group]
                                                                        for group in groups},
                                           gate=lock["gate"]))
    model = load_model(cfg, "b0").eval()
    tokenizer = tokenizer_for(cfg)
    predictions = text_baseline(model, tokenizer, groups, cfg, budget, cap)
    write_rows(output / "predictions.jsonl", predictions)
    text_rows = {group: [row for row in predictions if row["group"] == group] for group in groups}
    rare_ids = {row["id"] for row in groups["mod13"] if row["operand"] >= 11}
    all_arms = dict(frozen=frozen, listwise=ranker, text=text_rows)
    for by_group in all_arms.values():
        by_group["mod13-new_operand"] = [row for row in by_group["mod13"] if row["id"] in rare_ids]
    report = {}
    for group in text_rows:
        rows = text_rows[group]
        hits = sum(row["correct"] for row in rows)
        report[group] = dict(correct=hits, n=len(rows), accuracy=hits / len(rows),
                             closed_thinking=sum(row["closed_thinking"] for row in rows),
                             parseable=sum(row["predicted"] is not None for row in rows),
                             effects=paired({arm: [values[group]] for arm, values in all_arms.items()},
                                            tuple(all_arms), cfg))
    passed = all(row["accuracy"] >= (0.5 if group.endswith("new_operand") else 0.65)
                 and row["effects"]["text-frozen"]["ci95"][0] > 0 for group, row in report.items())
    write_json(output / "report.json", dict(passed=passed, groups=report))
    print(f"Frozen text teacher gate passed={passed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="latent-pilot-v7a-generalize.toml")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-control", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    with exclusive(cfg["work_dir"] / ".lock"), Budget(cfg, "evaluation") as budget:
        if args.text_control:
            compare_text(cfg, budget, args.output, args.source)
        else:
            run(cfg, budget, args.output, args.source)


if __name__ == "__main__":
    main()
