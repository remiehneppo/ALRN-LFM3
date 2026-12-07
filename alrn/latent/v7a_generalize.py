"""Matched, gated V7a modular-addition generalization experiment."""

import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import product
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import set_seed

from ..__main__ import exclusive
from ..common import config, file_hash, identity, write_json, write_rows
from ..data import render, state_states, tokenizer_for
from ..model import detach, environment, load_model, require_gpu, set_active_loops
from ..report import comparison
from .runtime import Budget
from .v7a import SlotCache, SlotPilot
from .v7a_atomic import batches
from .v7a_continue import fit_continuation, operation_features, verify_budget

SEEDS = (42, 123, 2026)
RATES = (2e-4, 1e-3)
ARMS = ("b3", "local")
OPERANDS = {"train": range(1, 8), "validation": (8,), "test": (9, 10)}


def cases(depths, seed):
    rng = random.Random(seed)
    splits = {}
    for split, operands in OPERANDS.items():
        rows = []
        for depth, start, first in product(depths, range(11), operands):
            additions = [first, *rng.choices(operands, k=depth - 1)]
            states = state_states([("+", value) for value in additions], start, depth, 11)[1:]
            templates = ("seen", "novel") if split == "test" and depth == 1 else (
                "seen" if split == "train" else "novel",
            )
            for template in templates:
                expression = " + ".join(map(str, [start, *additions]))
                prompt = (f"Calculate ({expression}) mod 11. Return the resulting state." if template == "seen"
                          else f"Work modulo 11. Begin at {start}. Add these in order: "
                               f"{', '.join(map(str, additions))}. What is the final state?")
                rows.append(dict(id=f"{depth}:{start}:{first}:{template}", depth=depth, start=start,
                                 operands=additions, template=template, prompt=prompt, states=states))
        splits[split] = rows
    return splits


def encoded(tokenizer, rows):
    return [(tokenizer.encode(render(tokenizer, row["prompt"]), add_special_tokens=False),
             row["states"], row) for row in rows]


def logits(pilot, ids, depth, loops=None):
    local = pilot.arm == "local"
    if loops is None:
        loops = 2
    if local:
        set_active_loops(pilot.model, {"layers": pilot.layers}, loops)
    trace = pilot(ids, None, read_state=True, state_trace=True, use_loops=not local or loops > 0)[2]
    return trace[:, -depth:]


@torch.inference_mode()
def score(pilot, rows, cfg, budget, loops=None):
    results = []
    for batch in batches(rows, cfg["batch_size"]):
        verify_budget(budget)
        ids, labels, cases_in_batch = zip(*batch, strict=True)
        guesses = logits(pilot, torch.tensor(ids, device=pilot.model.device), len(labels[0]), loops)
        for row, guesses_for_case in zip(cases_in_batch, guesses.argmax(-1).tolist(), strict=True):
            results.append(dict(id=row["id"], depth=row["depth"], template=row["template"],
                                expected=row["states"], predicted=guesses_for_case,
                                correct=guesses_for_case[-1] == row["states"][-1]))
    return sorted(results, key=lambda row: row["id"])


def accuracy(rows):
    return sum(row["correct"] for row in rows) / len(rows)


def parameters(pilot):
    return {name: value for name, value in pilot.named_parameters() if value.requires_grad}


def checkpoint(pilot, path=None):
    if path is None:
        return {name: value.detach().cpu().clone() for name, value in parameters(pilot).items()}
    weights = load_file(path)
    with torch.no_grad():
        for name, value in parameters(pilot).items():
            value.copy_(weights.pop(name))
    if weights:
        raise ValueError(f"Unexpected checkpoint parameters: {sorted(weights)}")


def new_pilot(model, cfg, tokenizer, arm, seed):
    detach(model, cfg)
    set_seed(seed)
    initial, = tokenizer.encode(".", add_special_tokens=False)
    head = torch.nn.Linear(model.config.hidden_size, 11, device=model.device)
    return SlotPilot(model, cfg, arm, initial, 2, state_head=head)


def grouped_batches(rows, size, seed):
    rng = random.Random(seed)
    chunks = [batch for depth in sorted({row["depth"] for _, _, row in rows})
              for batch in batches([sample for sample in rows if sample[2]["depth"] == depth], size, seed)]
    rng.shuffle(chunks)
    return chunks


def fit(pilot, train, validation, cfg, budget, output, seed, rate, steps, cadence, *,
        predict=logits, evaluate=None, training_loss=None):
    output.mkdir()
    params = parameters(pilot)
    optimizer = torch.optim.AdamW(params.values(), lr=rate, weight_decay=cfg["weight_decay"])
    step = epoch = 0
    best = None
    logs = []
    selection_key = "validation_accuracy" if evaluate is None else "selection_score"
    while step < steps:
        for batch in grouped_batches(train, cfg["batch_size"], seed + epoch):
            verify_budget(budget)
            ids, labels, cases = zip(*batch, strict=True)
            ids = torch.tensor(ids, device=pilot.model.device)
            labels = torch.tensor(labels, device=pilot.model.device)
            optimizer.zero_grad(set_to_none=True)
            if training_loss is None:
                predictions = predict(pilot, ids, labels.shape[1])
                targets = labels if pilot.arm == "local" else labels[:, -1:]
                loss = F.cross_entropy(predictions.flatten(0, 1), targets.flatten())
                components = {}
            else:
                loss, components = training_loss(pilot, ids, labels, cases)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params.values(), cfg["clip"], error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step % cadence == 0 or step == steps:
                if evaluate is None:
                    dev = score(pilot, validation, cfg, budget)
                    selection, diagnostics = accuracy(dev), {}
                else:
                    selection, dev, diagnostics = evaluate(pilot)
                record = dict(step=step, epoch=epoch, **{selection_key: selection},
                              batch_loss=float(loss.detach()), gradient_norm=float(norm), **components, **diagnostics)
                logs.append(record)
                write_rows(output / "training.jsonl", logs)
                print(output.name, record, flush=True)
                if best is None or selection > best[selection_key]:
                    best = record
                    save_file(checkpoint(pilot), output / "best.safetensors")
                    write_rows(output / ("validation.jsonl" if evaluate is None else "selection.jsonl"), dev)
            if step == steps:
                break
        epoch += 1
    path = output / "best.safetensors"
    manifest = dict(schedule=dict(steps=steps, validation_every=cadence), seed=seed, arm=pilot.arm,
                    learning_rate=rate, selected=best, weights_sha256=file_hash(path))
    write_json(output / "checkpoint.json", manifest)
    return manifest


@torch.no_grad()
def preflight(model, cfg, tokenizer, sample, output):
    output.mkdir()
    ids = torch.tensor([sample[0]], device=model.device)
    tail = ids[:, -1:]
    detach(model, cfg)
    base = SlotPilot(model, cfg, "b0", 0, 2)
    expected = base(ids, tail, use_slot=False)[0]
    pilot = new_pilot(model, cfg, tokenizer, "local", 42)
    torch.testing.assert_close(pilot(ids, tail, use_slot=False)[0], expected, rtol=0, atol=0)

    def tracked(loops):
        writes = Counter()
        calls = Counter()
        from .. import model as model_module
        pass2 = model_module._run_attention_pass2_kvshare

        caches = []

        def counted(layer, hidden, key, value, *args, **kwargs):
            calls["pass2"] += 1
            conv = [member.conv_states[0] for member in caches[-1].layers
                    if getattr(member, "conv_states", {}).get(0) is not None]
            tensors = [key, value, *conv]
            versions = [tensor._version for tensor in tensors]
            result = pass2(layer, hidden, key, value, *args, **kwargs)
            assert versions == [tensor._version for tensor in tensors]
            return result

        class CountedCache(SlotCache):
            def __init__(self, config):
                super().__init__(config)
                caches.append(self)

            def update(self, key, value, index, *args, **kwargs):
                writes["kv", index] += 1
                return super().update(key, value, index, *args, **kwargs)

        def count_conv(module, _):
            writes["conv", module.layer_idx] += 1

        with ExitStack() as stack:
            stack.enter_context(patch("alrn.latent.v7a.SlotCache", CountedCache))
            stack.enter_context(patch.object(model_module, "_run_attention_pass2_kvshare", counted))
            for layer in model.model.layers:
                if not layer.is_attention_layer:
                    stack.callback(layer.conv.register_forward_pre_hook(count_conv).remove)
            set_active_loops(model, cfg, loops)
            _, cache, result = pilot(ids, None, read_state=True, state_trace=True)
        assert calls["pass2"] == loops * len(cfg["layers"])
        return writes, cache, result

    writes0, cache0, _ = tracked(0)
    writes2, cache2, before = tracked(2)
    assert writes0 and writes0 == writes2
    assert {kind for kind, _ in writes2} == {"kv", "conv"}
    assert set(writes2.values()) == {2}
    # A convolution's inputs may change with upstream recurrence, but its state advances once.
    for key, index in writes2:
        if key == "conv":
            assert cache0.layers[index].conv_states[0].shape == cache2.layers[index].conv_states[0].shape
        else:
            assert cache0.get_seq_length(index) == cache2.get_seq_length(index) == ids.shape[1] + 1
    with torch.enable_grad():
        loss = F.cross_entropy(logits(pilot, ids, 1)[:, 0], torch.tensor([sample[1][-1]], device=model.device))
        loss.backward()
    for value in parameters(pilot).values():
        assert value.grad is not None and torch.isfinite(value.grad).all()
    path = output / "weights.safetensors"
    save_file(checkpoint(pilot), path)
    pilot = new_pilot(model, cfg, tokenizer, "local", 123)
    checkpoint(pilot, path)
    after = pilot(ids, None, read_state=True, state_trace=True)[2]
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    write_json(output / "report.json", dict(
        text_bypass_exact=True, finite_gradients=True, reload_exact=True,
        cache_writes={f"{kind}:{index}": count for (kind, index), count in writes2.items()},
        extra_attention_calls=2 * len(cfg["layers"]),
    ))


def paired(runs, variants, cfg, strata_by_depth=False):
    ids = [row["id"] for row in runs[variants[0]][0]]
    values = {}
    for arm in variants:
        per_seed = []
        for rows in runs[arm]:
            if [row["id"] for row in rows] != ids:
                raise ValueError("Paired cases do not match")
            per_seed.append([row["correct"] for row in rows])
        mean = np.mean(per_seed, axis=0)
        values[arm] = np.column_stack([mean, np.zeros((len(mean), 2))])
    strata = ([np.array([i for i, key in enumerate(ids) if key.startswith(f"{depth}:")])
               for depth in (2, 3)] if strata_by_depth else [np.arange(len(ids))])
    report = comparison(values, strata, cfg["bootstrap_draws"], cfg["data_seed"])
    return {name: metrics["accuracy"] for name, metrics in report["comparisons"].items()}


def atomic_gate(runs, cfg):
    novel = {arm: [[row for row in rows if row["template"] == "novel"] for rows in seeds]
             for arm, seeds in runs.items()}
    per_seed = [accuracy(rows) for rows in novel["local"]]
    contrasts = paired(novel, ("b3", "off", "local"), cfg)
    mean = sum(per_seed) / len(per_seed)
    return dict(passed=mean >= 0.5 and min(per_seed) >= 0.4 and contrasts["local-b3"]["ci95"][0] > 0,
                mean=mean, per_seed=dict(zip(SEEDS, per_seed, strict=True)), contrasts=contrasts)


def prepare(tokenizer, cfg, output, depths):
    data = cases(depths, cfg["data_seed"])
    output.mkdir()
    for name, rows in data.items():
        write_rows(output / f"{name}-split.jsonl", rows)
    return {name: encoded(tokenizer, rows) for name, rows in data.items()}


def train_chain(model, tokenizer, cfg, budget, output, locks, paths, schedule, smoke):
    data = prepare(tokenizer, cfg, output, (2, 3))
    paths_out = {}
    seeds = (42,) if smoke else SEEDS
    for arm, seed in product(ARMS, seeds):
        pilot = new_pilot(model, cfg, tokenizer, arm, seed)
        checkpoint(pilot, paths[arm, seed])
        trial = output / f"{arm}-{seed}"
        fit(pilot, data["train"], data["validation"], cfg, budget, trial, seed, locks[arm], *schedule)
        paths_out[arm, seed] = trial / "best.safetensors"

    runs = {arm: [] for arm in ("b3", "local", "minus-one", "off", "oracle")}
    set_seed(cfg["data_seed"])
    continuation, oracle_training = fit_continuation(11, model.device, budget)
    oracle_path = output / "continuation.safetensors"
    save_file({name: value.cpu() for name, value in continuation.state_dict().items()}, oracle_path)
    sorted_cases = sorted((row for _, _, row in data["test"]), key=lambda row: row["id"])
    states = torch.tensor([row["states"][-2] for row in sorted_cases], device=model.device)
    operations = operation_features([("+", row["operands"][-1]) for row in sorted_cases], 11, model.device)
    with torch.inference_mode():
        guesses = continuation(F.one_hot(states, 11).float(), operations[:, None]).argmax(-1).tolist()
    oracle = [dict(id=row["id"], depth=row["depth"], expected=row["states"],
                   supplied_state=row["states"][-2], predicted=[guess], correct=guess == row["states"][-1])
              for row, guess in zip(sorted_cases, guesses, strict=True)]
    for seed in seeds:
        for arm in ARMS:
            pilot = new_pilot(model, cfg, tokenizer, arm, seed)
            checkpoint(pilot, paths_out[arm, seed])
            variants = (("b3", 0),) if arm == "b3" else (("local", None), ("minus-one", 1), ("off", 0))
            for name, loops in variants:
                rows = []
                for depth in (2, 3):
                    subset = [item for item in data["test"] if item[2]["depth"] == depth]
                    rows.extend(score(pilot, subset, cfg, budget, loops))
                write_rows(output / f"test-{name}-{seed}.jsonl", rows)
                runs[name].append(rows)
        write_rows(output / f"test-oracle-{seed}.jsonl", oracle)
        runs["oracle"].append(oracle)
    by_depth = {depth: {arm: [accuracy([row for row in rows if row["depth"] == depth]) for rows in trials]
                        for arm, trials in runs.items()} for depth in (2, 3)}
    contrasts = paired(runs, tuple(runs), cfg, strata_by_depth=True)
    passed = (all(sum(group["local"]) > sum(group["b3"]) for group in by_depth.values())
              and contrasts["local-b3"]["ci95"][0] > 0
              and all(value == 1 for value in by_depth[2]["oracle"] + by_depth[3]["oracle"]))
    write_json(output / "report.json", dict(smoke=smoke, passed=passed and not smoke,
                                           by_depth=by_depth, contrasts=contrasts,
                                           oracle_training=oracle_training,
                                           oracle_weights_sha256=file_hash(oracle_path)))


def run(cfg, output, budget, smoke):
    require_gpu()
    if (cfg["state_modulus"], cfg["batch_size"], cfg["rank"], cfg["max_extra_loops"]) != (11, 16, 16, 2):
        raise ValueError("Expected mod 11, batch size 16, rank 16, and two extra loops")
    if cfg["layers"][-1] != 16:
        raise ValueError("Expected layer 16 as the readout layer")
    schedule = (1, 1) if smoke else (200, 10)
    output.mkdir()
    tokenizer = tokenizer_for(cfg)
    atomic = output / "atomic"
    data = prepare(tokenizer, cfg, atomic, (1,))
    train = data["train"]
    sources = [Path(__file__), *[Path(__file__).with_name(name)
               for name in ("v7a.py", "v7a_atomic.py", "v7a_continue.py", "runtime.py")],
               *[Path(__file__).parents[1] / name for name in ("data.py", "model.py", "report.py")]]
    write_json(output / "manifest.json", dict(config=identity(cfg), smoke=smoke, seeds=SEEDS,
                                              rates=RATES, schedule=schedule, runtime=environment(),
                                              sources={path.name: file_hash(path) for path in sources}))
    model = load_model(cfg, "b0")
    preflight(model, cfg, tokenizer, train[0], output / "preflight")
    locks = {}
    paths = {}
    for arm in ARMS:
        screening = []
        for index, rate in enumerate(RATES):
            pilot = new_pilot(model, cfg, tokenizer, arm, 42)
            trial = atomic / f"{arm}-42-lr{index}"
            result = fit(pilot, train, data["validation"], cfg, budget, trial, 42, rate, *schedule)
            screening.append((result, trial / "best.safetensors"))
        winner, path = max(screening, key=lambda item: (item[0]["selected"]["validation_accuracy"],
                                                       -item[0]["selected"]["step"]))
        locks[arm] = winner["learning_rate"]
        paths[arm, 42] = path
    write_json(output / "locked.json", dict(learning_rates=locks, max_steps=schedule[0],
                                           validation_every=schedule[1], optimizer="AdamW",
                                           checkpoint_rule="highest novel validation accuracy, earliest step on ties",
                                           seed42={arm: dict(path=str(paths[arm, 42].relative_to(output)),
                                                             sha256=file_hash(paths[arm, 42])) for arm in ARMS}))
    seeds = (42,) if smoke else SEEDS
    for seed, arm in product(seeds[1:], ARMS):
        pilot = new_pilot(model, cfg, tokenizer, arm, seed)
        trial = atomic / f"{arm}-{seed}"
        fit(pilot, train, data["validation"], cfg, budget, trial, seed, locks[arm], *schedule)
        paths[arm, seed] = trial / "best.safetensors"

    runs = {arm: [] for arm in ("local", "b3", "off")}
    metrics = {}
    for seed, arm in product(seeds, ARMS):
        pilot = new_pilot(model, cfg, tokenizer, arm, seed)
        checkpoint(pilot, paths[arm, seed])
        for name, loops in ((("local", 2), ("off", 0)) if arm == "local" else (("b3", 0),)):
            train_rows = score(pilot, train, cfg, budget, loops)
            test = score(pilot, data["test"], cfg, budget, loops)
            write_rows(atomic / f"train-{name}-{seed}.jsonl", train_rows)
            write_rows(atomic / f"test-{name}-{seed}.jsonl", test)
            runs[name].append(test)
            metrics[f"{name}-{seed}"] = dict(
                train=accuracy(train_rows),
                **{f"test_{form}": accuracy([row for row in test if row["template"] == form])
                   for form in ("seen", "novel")},
            )
    gate = dict(passed=False, smoke=True) if smoke else atomic_gate(runs, cfg)
    write_json(output / "report.json", dict(atomic=metrics, gate=gate, smoke=smoke))
    print("Atomic gate", gate, flush=True)
    if gate["passed"] or smoke:
        train_chain(model, tokenizer, cfg, budget, output / "chain", locks, paths, schedule, smoke)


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
