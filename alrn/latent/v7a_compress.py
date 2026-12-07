"""Replace one verified synthetic reasoning step with a forced latent slot."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import set_seed

from ..__main__ import exclusive
from ..common import config, digest, file_hash, identity, write_json, write_rows
from ..data import tokenizer_for
from ..model import environment, load_model, require_gpu
from ..report import comparison
from ..train import optimizer_for
from .data import forbidden_prompts, stream
from .runtime import Budget
from .v7a import SlotPilot, example, first_state

ARMS = ("direct", "predicted-text", "oracle-text", "latent-off", "latent")


def cases(cfg, smoke):
    held = {split: list(stream(cfg, split, cfg["data_seed"])) for split in ("validation", "test", "ood")}
    train = stream(cfg, "train", cfg["seeds"][0], forbidden_prompts(held))
    selected = {}
    for split, rows in {"train": train, "validation": held["validation"], "test": held["test"]}.items():
        matching = (row for row in rows if row["family"] == "state" and row["depth"] in (2, 3))
        selected[split] = list(islice(matching, 8) if smoke else matching)
        if not selected[split]:
            raise ValueError(f"No mod-state depth 2–3 examples for {split}")
    return selected


def state_suffix(tokenizer, state):
    return tokenizer.encode(f"\nState after step 1: {state}.", add_special_tokens=False)


@torch.inference_mode()
def evaluate(pilot, rows, tokenizer, tensor, budget):
    results = {arm: [] for arm in ARMS}
    marker = tokenizer.encode("\nState after step 1: ", add_special_tokens=False)
    for row, (prefix, tail, targets, allowed), state in rows:
        if not budget.available():
            raise TimeoutError("GPU budget reached during evaluation")
        prefix_ids = tensor(prefix)
        close = tensor(tail[:1])
        state_logits, _ = pilot(tensor(prefix + marker[:-1]), tensor(marker[-1:]), use_slot=False)
        predicted = int(state_logits[0, 0, allowed].argmax())
        for arm in ARMS:
            use_slot = arm.startswith("latent")
            suffix = []
            if arm.endswith("text"):
                supplied = state if arm == "oracle-text" else predicted
                suffix = state_suffix(tokenizer, f"{supplied:02}")
            response = pilot(tensor(prefix + suffix) if suffix else prefix_ids, close,
                             use_slot=use_slot, use_loops=arm == "latent", read_state=use_slot)
            pred = allowed[int(response[0][0, 0, allowed].argmax())]
            result = dict(id=row["id"], depth=row["depth"], template=row["template"],
                          correct=pred == targets[0], positions=1 if use_slot else len(suffix))
            if use_slot:
                result["step_correct"] = int(response[2][0, 0].argmax()) == state
            elif suffix:
                result["step_correct"] = supplied == state
            results[arm].append(result)
    return results


def run(cfg, path, budget, smoke):
    require_gpu()
    seed, = cfg["seeds"]
    set_seed(seed)
    tokenizer = tokenizer_for(cfg)
    data = cases(cfg, smoke)
    encoded = {
        split: [(row, example(tokenizer, row), int(first_state(row, cfg["state_modulus"]))) for row in rows]
        for split, rows in data.items()
    }
    path.mkdir(parents=True)
    write_json(path / "manifest.json", dict(
        config=identity(cfg), smoke=smoke, runtime=environment(),
        sources={name: file_hash(Path(__file__).with_name(name)) for name in ("v7a.py", "v7a_compress.py", "data.py")},
        splits={split: dict(rows=len(rows), sha256=digest(rows)) for split, rows in data.items()},
    ))
    model = load_model(cfg, "b0")
    label_ids = [tokenizer.encode(f"{state:02}", add_special_tokens=False)
                 for state in range(cfg["state_modulus"])]
    if any(len(ids) != 1 for ids in label_ids) or any(
        allowed != [ids[0] for ids in label_ids] for rows in encoded.values()
        for _, (_, _, _, allowed), _ in rows
    ):
        raise ValueError("Expected ordered, atomic mod-state labels")
    head = torch.nn.Linear(model.config.hidden_size, cfg["state_modulus"], device=model.device)
    initial_token, = tokenizer.encode(".", add_special_tokens=False)
    pilot = SlotPilot(model, cfg, "local", initial_token, cfg["slot_loops"], state_head=head)
    optimizer = optimizer_for(model, cfg)
    optimizer.add_param_group({"params": [pilot.slot, *head.parameters()], "lr": cfg["readout_lr"],
                               "weight_decay": cfg["weight_decay"]})
    parameters = {name: param for name, param in pilot.named_parameters() if param.requires_grad}
    torch.cuda.reset_peak_memory_stats()

    def tensor(ids):
        return torch.tensor([ids], device=model.device)

    logs = []
    records = encoded["train"]
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(records), cfg["batch_size"]):
        batch = records[start:start + cfg["batch_size"]]
        sums = []
        for _, (prefix, tail, targets, _), state in batch:
            if not budget.available():
                raise TimeoutError("GPU budget reached during training")
            logits, cache, predicted_state = pilot(tensor(prefix), tensor(tail), read_state=True)
            answer_loss = torch.nn.functional.cross_entropy(logits[0].float(), tensor(targets)[0])
            state_loss = torch.nn.functional.cross_entropy(predicted_state[0], tensor([state])[0])
            ((answer_loss + state_loss) / len(batch)).backward()
            sums.append(torch.stack((answer_loss.detach(), state_loss.detach())))
            del logits, cache, predicted_state, answer_loss, state_loss
        torch.nn.utils.clip_grad_norm_(parameters.values(), cfg["clip"], error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        answer_mean, state_mean = torch.stack(sums).mean(0).tolist()
        row = dict(examples=start + len(batch), answer_loss=answer_mean, state_loss=state_mean)
        logs.append(row)
        write_rows(path / "training.jsonl", logs)
        if len(logs) % 4 == 0 or row["examples"] == len(records):
            print(row, flush=True)

    weights = path / "latent.safetensors"
    save_file({name: param.detach().cpu() for name, param in parameters.items()}, weights)
    report = {"weights_sha256": file_hash(weights), "updates": len(logs),
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20, "splits": {}}
    for split in ("validation", "test"):
        results = evaluate(pilot, encoded[split], tokenizer, tensor, budget)
        summary = {}
        for arm, rows in results.items():
            write_rows(path / f"{split}-{arm}.jsonl", rows)
            summary[arm] = dict(n=len(rows), correct=sum(r["correct"] for r in rows),
                                mean_positions=sum(r["positions"] for r in rows) / len(rows))
            steps = [r["step_correct"] for r in rows if "step_correct" in r]
            if steps:
                summary[arm]["step_correct"] = sum(steps)
        strata = [np.array([i for i, row in enumerate(results["latent"]) if row["depth"] == depth])
                  for depth in sorted({row["depth"] for row in results["latent"]})]
        # Reuse paired bootstrap for answer accuracy. Positions and timing are reported separately.
        values = {arm: np.array([[r["correct"], 0, 0] for r in rows]) for arm, rows in results.items()}
        paired = comparison(values, strata, cfg["bootstrap_draws"], seed)["comparisons"]
        report["splits"][split] = dict(arms=summary, paired_accuracy={
            name: item["accuracy"] for name, item in paired.items()
        })
        print(split, summary, flush=True)
        write_json(path / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="latent-pilot-v7a-compress.toml")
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
