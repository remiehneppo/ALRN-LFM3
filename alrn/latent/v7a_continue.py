"""Train a mod-state continuation, then substitute an LFM3 latent state."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from transformers import set_seed

from ..__main__ import exclusive
from ..common import config, digest, file_hash, identity, write_json, write_rows
from ..data import OPS, render, state_states, tokenizer_for
from ..model import environment, load_model, require_gpu
from ..report import comparison
from ..train import optimizer_for
from .runtime import Budget
from .v7a import SlotPilot
from .v7a_compress import cases


class Continuation(nn.Module):
    def __init__(self, modulus):
        super().__init__()
        self.modulus = modulus
        self.transition = nn.Sequential(
            nn.Linear(2 * modulus + len(OPS), 128), nn.GELU(), nn.Linear(128, modulus),
        )

    def forward(self, state, operations):
        basis = torch.eye(self.modulus, device=state.device).expand(state.shape[:-1] + (-1, -1))
        for operation in operations.unbind(dim=-2):
            inputs = torch.cat((basis, operation.unsqueeze(-2).expand(
                operation.shape[:-1] + (self.modulus, -1))), dim=-1)
            transitions = self.transition(inputs).softmax(-1)
            state = (state.unsqueeze(-1) * transitions).sum(dim=-2)
        return state


def operation_features(operations, modulus, device):
    symbols = tuple(OPS)
    items = torch.tensor([(symbols.index(op), number) for op, number in operations], device=device)
    return torch.cat((F.one_hot(items[:, 0], len(symbols)), F.one_hot(items[:, 1], modulus)), dim=-1).float()


def one_step_data(modulus, device):
    triples = list(product(range(modulus), OPS, range(modulus)))
    states = torch.tensor([state for state, _, _ in triples], device=device)
    ops = operation_features([(op, number) for _, op, number in triples], modulus, device)
    targets = torch.tensor([state_states([(op, number)], state, 1, modulus)[1]
                            for state, op, number in triples], device=device)
    return F.one_hot(states, modulus).float(), ops[:, None, :], targets


def verify_budget(budget):
    if not budget.available():
        raise TimeoutError("GPU budget reached")


def fit_continuation(modulus, device, budget):
    model = Continuation(modulus).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    state, operations, target = one_step_data(modulus, device)
    updates = 0
    for step in range(800):
        verify_budget(budget)
        optimizer.zero_grad(set_to_none=True)
        logits = model.transition(torch.cat((state, operations[:, 0]), dim=-1))
        loss = F.cross_entropy(logits, target)
        if step % 10 == 0 and loss.item() < 0.02 and torch.equal(logits.argmax(-1), target):
            break
        loss.backward()
        optimizer.step()
        updates += 1
    with torch.no_grad():
        correct = int((model(state, operations).argmax(-1) == target).sum())
    return model.eval().requires_grad_(False), dict(updates=updates, correct=correct, n=len(target))


def rollout_states(row, modulus):
    return state_states(row["problem"], row["start"], row["depth"], modulus)


def encode(row, tokenizer, modulus, device):
    # Ask LFM3 for the first operation. The supplied cursor schedules the suffix.
    op, number = row["problem"][0]
    prompt = (f"{row['multi_prompt']} In this step, apply only {op}{number} to the initial value "
              f"{row['start']}, modulo {modulus}. Determine the state after step 1.")
    ids = tokenizer.encode(render(tokenizer, prompt), add_special_tokens=False)
    suffix = operation_features(row["problem"][1:], modulus, device)[None, :, :]
    return dict(id=row["id"], depth=row["depth"], prefix=torch.tensor([ids], device=device),
                suffix=suffix, states=rollout_states(row, modulus))


def auxiliary(pilot, prefix, tail, use_loops=True):
    _, _, logits = pilot(prefix, tail, use_loops=use_loops, read_state=True)
    return logits[0]


@torch.inference_mode()
def evaluate(continuation, records, *, pilot=None, tail=None):
    modulus = continuation.modulus
    results = []
    for row in records:
        state = row["states"][1]
        target = row["states"][-1]
        supplied = F.one_hot(torch.tensor([state, (state + 1) % modulus], device=row["suffix"].device),
                             modulus).float()
        gold, changed = continuation(supplied, row["suffix"].expand(2, -1, -1)).argmax(-1).tolist()
        result = dict(id=row["id"], depth=row["depth"], oracle=gold == target, changed=changed != gold)
        if pilot is not None:
            logits = torch.cat([auxiliary(pilot, row["prefix"], tail, use_loops=enabled)
                                for enabled in (True, False)])
            answers = continuation(logits.softmax(-1), row["suffix"].expand(2, -1, -1)).argmax(-1).tolist()
            starts = logits.argmax(-1).tolist()
            result.update(latent=answers[0] == target, off=answers[1] == target,
                          latent_first=starts[0] == state, off_first=starts[1] == state)
        results.append(result)
    return results


def summary(rows):
    return {key: sum(row[key] for row in rows) for key in rows[0] if isinstance(rows[0][key], bool)} | {
        "n": len(rows),
    }


def run(cfg, output, budget, smoke):
    require_gpu()
    seed, = cfg["seeds"]
    set_seed(seed)
    device = torch.device("cuda")
    modulus = cfg["state_modulus"]
    tokenizer = tokenizer_for(cfg)
    raw = cases(cfg, smoke)
    rows = {split: [encode(row, tokenizer, modulus, device) for row in samples]
            for split, samples in raw.items()}
    output.mkdir(parents=True)
    package = Path(__file__).resolve().parents[1]
    sources = ("latent/v7a_continue.py", "latent/v7a_compress.py", "latent/v7a.py", "latent/data.py",
               "data.py", "model.py", "train.py")
    write_json(output / "manifest.json", dict(
        config=identity(cfg), smoke=smoke, runtime=environment(),
        sources={name: file_hash(package / name) for name in sources},
        splits={split: {"n": len(samples), "sha256": digest(samples)} for split, samples in raw.items()},
    ))

    teacher, teacher_train = fit_continuation(modulus, device, budget)
    teacher_validation = summary(evaluate(teacher, rows["validation"]))
    report = dict(teacher_train=teacher_train, teacher_validation=teacher_validation, splits={})
    teacher_path = output / "continuation.safetensors"
    save_file({k: v.cpu() for k, v in teacher.state_dict().items()}, teacher_path)
    report["continuation_sha256"] = file_hash(teacher_path)
    write_json(output / "report.json", report)
    print("continuation", teacher_train, teacher_validation, flush=True)
    if teacher_validation["oracle"] / teacher_validation["n"] < 0.95:
        raise RuntimeError("Continuation validation below 95%; latent substitution has no positive control")

    model = load_model(cfg, "b0")
    head = nn.Linear(model.config.hidden_size, modulus, device=device)
    initial, = tokenizer.encode(".", add_special_tokens=False)
    close = torch.tensor([tokenizer.encode("</think>", add_special_tokens=False)], device=device)
    pilot = SlotPilot(model, cfg, "local", initial, cfg["slot_loops"], state_head=head)
    optimizer = optimizer_for(model, cfg)
    optimizer.add_param_group({"params": [pilot.slot, *head.parameters()], "lr": cfg["readout_lr"],
                               "weight_decay": cfg["weight_decay"]})
    parameters = {name: p for name, p in pilot.named_parameters() if p.requires_grad}
    train = sorted(rows["train"], key=lambda row: row["depth"])
    logs = []
    for start in range(0, len(train), cfg["batch_size"]):
        batch = train[start:start + cfg["batch_size"]]
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for row in batch:
            verify_budget(budget)
            logits = auxiliary(pilot, row["prefix"], close)
            initial_target = torch.tensor([row["states"][1]], device=device)
            final_target = torch.tensor([row["states"][-1]], device=device)
            state_loss = F.cross_entropy(logits, initial_target)
            probs = teacher(logits.softmax(-1), row["suffix"])
            final_loss = F.nll_loss(probs.clamp_min(1e-9).log(), final_target)
            ((state_loss + final_loss) / len(batch)).backward()
            losses.append(torch.stack((state_loss.detach(), final_loss.detach())))
        torch.nn.utils.clip_grad_norm_(parameters.values(), cfg["clip"], error_if_nonfinite=True)
        optimizer.step()
        state_loss, final_loss = torch.stack(losses).mean(0).tolist()
        logs.append(dict(examples=start + len(batch), state_loss=state_loss, final_loss=final_loss))
        write_rows(output / "training.jsonl", logs)
        if len(logs) % 4 == 0 or start + len(batch) == len(train):
            print(logs[-1], flush=True)
    weights = output / "latent.safetensors"
    save_file({name: param.detach().cpu() for name, param in parameters.items()}, weights)
    report.update(latent_sha256=file_hash(weights), updates=len(logs),
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
    for split in ("validation", "test"):
        samples = evaluate(teacher, rows[split], pilot=pilot, tail=close)
        write_rows(output / f"{split}.jsonl", samples)
        metrics = summary(samples)
        values = {arm: np.array([[row[arm], 0, 0] for row in samples]) for arm in ("oracle", "off", "latent")}
        strata = [np.array([i for i, row in enumerate(samples) if row["depth"] == depth])
                  for depth in sorted({row["depth"] for row in samples})]
        paired = comparison(values, strata, cfg["bootstrap_draws"], seed)["comparisons"]
        report["splits"][split] = dict(metrics=metrics,
                                       paired_accuracy={name: item["accuracy"] for name, item in paired.items()})
        print(split, metrics, flush=True)
        write_json(output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="latent-pilot-v7a-continue.toml")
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
