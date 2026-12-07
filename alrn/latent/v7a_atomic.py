"""Train LFM3 to compute the first modular transition before composing a chain."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from transformers import set_seed

from ..__main__ import exclusive
from ..common import config, digest, file_hash, identity, write_json, write_rows
from ..data import OPS, render, state_states, tokenizer_for
from ..model import environment, load_model, require_gpu
from ..train import optimizer_for
from .runtime import Budget
from .v7a import SlotPilot
from .v7a_compress import cases
from .v7a_continue import evaluate, fit_continuation, operation_features, summary, verify_budget


def atomic_splits(modulus, seed):
    rng = random.Random(seed)
    splits = {name: [] for name in ("train", "validation", "test")}
    # Split exact triples before rendering. Reserve examples for every operator and answer class.
    for op, target in product(OPS, range(modulus)):
        triples = [(state, op, value) for state, value in product(range(modulus), range(1, modulus))
                   if state_states([(op, value)], state, 1, modulus)[1] == target]
        rng.shuffle(triples)
        count = max(1, len(triples) // 5)
        splits["validation"].extend(triples[:count])
        splits["test"].extend(triples[count:2 * count])
        splits["train"].extend(triples[2 * count:])
    return splits


def atomic_ids(tokenizer, triple, modulus, template):
    state, op, value = triple
    prompts = (
        f"Start at {state}. Apply {op}{value} and reduce modulo {modulus}. What state results?",
        f"Calculate ({state} {op} {value}) mod {modulus}. Return the resulting state.",
        f"Under modulus {modulus}, apply operation {op}{value} to state {state}. Find the new state.",
    )
    return tokenizer.encode(render(tokenizer, prompts[template]), add_special_tokens=False)


def batches(rows, batch_size, seed=None):
    groups = defaultdict(list)
    for ids, label, key in rows:
        groups[len(ids)].append((ids, label, key))
    rng = random.Random(seed)
    chunks = []
    for group in groups.values():
        if seed is not None:
            rng.shuffle(group)
        chunks.extend(group[i:i + batch_size] for i in range(0, len(group), batch_size))
    if seed is not None:
        rng.shuffle(chunks)
    return chunks


def predict(pilot, ids, use_loops=True):
    return pilot(ids, None, read_state=True, use_loops=use_loops)[2][:, 0]


@torch.inference_mode()
def score(pilot, rows, batch_size, device, enabled, budget):
    results = []
    for batch in batches(rows, batch_size):
        verify_budget(budget)
        ids, labels, keys = zip(*batch, strict=True)
        guesses = predict(pilot, torch.tensor(ids, device=device), enabled).argmax(-1).tolist()
        results.extend(dict(state=key[0], op=key[1], operand=key[2], expected=label, predicted=guess,
                            correct=label == guess) for key, label, guess in zip(keys, labels, guesses, strict=True))
    return results


def run(cfg, output, budget, smoke):
    require_gpu()
    seed, = cfg["seeds"]
    set_seed(seed)
    device = torch.device("cuda")
    modulus = cfg["state_modulus"]
    tokenizer = tokenizer_for(cfg)
    split = atomic_splits(modulus, cfg["data_seed"])
    if smoke:
        split = {name: rows[:12] for name, rows in split.items()}
    encoded = {}
    for name, triples in split.items():
        templates = (0, 1) if name == "train" else (2,)
        encoded[name] = [
            (atomic_ids(tokenizer, triple, modulus, template),
             state_states([(triple[1], triple[2])], triple[0], 1, modulus)[1], triple)
            for triple in triples for template in templates
        ]
    output.mkdir(parents=True)
    package = Path(__file__).resolve().parents[1]
    sources = ("latent/v7a_atomic.py", "latent/v7a.py", "latent/v7a_continue.py", "latent/v7a_compress.py",
               "latent/data.py", "model.py", "data.py", "train.py")
    write_json(output / "manifest.json", dict(
        config=identity(cfg), smoke=smoke, runtime=environment(),
        sources={name: file_hash(package / name) for name in sources},
        splits={name: {"triples": len(rows), "sha256": digest(rows)} for name, rows in split.items()},
    ))
    model = load_model(cfg, "b0")
    head = torch.nn.Linear(model.config.hidden_size, modulus, device=device)
    initial, = tokenizer.encode(".", add_special_tokens=False)
    pilot = SlotPilot(model, cfg, "local", initial, cfg["slot_loops"], state_head=head)
    optimizer = optimizer_for(model, cfg)
    optimizer.add_param_group({"params": [pilot.slot, *head.parameters()], "lr": cfg["readout_lr"],
                               "weight_decay": cfg["weight_decay"]})
    parameters = {name: param for name, param in pilot.named_parameters() if param.requires_grad}
    logs = []
    best = None
    best_accuracy = -1
    for epoch in range(1, (1 if smoke else cfg["atomic_epochs"]) + 1):
        correct = 0
        for batch in batches(encoded["train"], cfg["batch_size"], seed + epoch):
            verify_budget(budget)
            ids, labels, _ = zip(*batch, strict=True)
            labels = torch.tensor(labels, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = predict(pilot, torch.tensor(ids, device=device))
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters.values(), cfg["clip"], error_if_nonfinite=True)
            optimizer.step()
            correct += int((logits.detach().argmax(-1) == labels).sum())
        dev = score(pilot, encoded["validation"], cfg["batch_size"], device, True, budget)
        accuracy = sum(row["correct"] for row in dev)
        if accuracy > best_accuracy:
            best = {name: param.detach().cpu().clone() for name, param in parameters.items()}
            best_accuracy = accuracy
        logs.append(dict(epoch=epoch, train_correct=correct, train_n=len(encoded["train"]),
                         validation_correct=accuracy, validation_n=len(dev)))
        write_rows(output / "training.jsonl", logs)
        print(logs[-1], flush=True)
    with torch.no_grad():
        for name, param in parameters.items():
            param.copy_(best[name])
    weights = output / "atomic.safetensors"
    save_file(best, weights)
    report = {"weights_sha256": file_hash(weights),
              "selected_epoch": max(logs, key=lambda row: row["validation_correct"])["epoch"], "atomic": {}}
    for name in ("validation", "test"):
        report["atomic"][name] = {}
        for enabled, arm in ((True, "loop"), (False, "off")):
            results = score(pilot, encoded[name], cfg["batch_size"], device, enabled, budget)
            write_rows(output / f"{name}-{arm}.jsonl", results)
            report["atomic"][name][arm] = summary(results)

    teacher, report["transition_train"] = fit_continuation(modulus, device, budget)
    held = set(split["test"])
    transfer = []
    for row in cases(cfg, smoke)["test"]:
        first = (row["start"], *row["problem"][0])
        if first not in held:
            continue
        transfer.append(dict(id=row["id"], depth=row["depth"],
                             prefix=torch.tensor([atomic_ids(tokenizer, first, modulus, 2)], device=device),
                             suffix=operation_features(row["problem"][1:], modulus, device)[None],
                             states=state_states(row["problem"], row["start"], row["depth"], modulus)))
    if transfer:
        # The continuation consumes readout probabilities. It never sees the expected first state in latent arms.
        results = evaluate(teacher, transfer, pilot=pilot, tail=None)
        write_rows(output / "transfer.jsonl", results)
        report["transfer"] = summary(results)
    write_json(output / "report.json", report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="latent-pilot-v7a-atomic.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    with exclusive(cfg["work_dir"] / ".lock"):
        if args.output.exists():
            parser.error("--output must be a new directory")
        with Budget(cfg, "smoke" if args.smoke else "pilot") as budget:
            run(cfg, args.output, budget, args.smoke)


if __name__ == "__main__":
    main()
