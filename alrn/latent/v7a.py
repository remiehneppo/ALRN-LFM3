"""Matched synthetic pilot with one forced slot between the prompt and answer."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import DynamicCache, set_seed

from ..__main__ import exclusive
from ..common import config, digest, file_hash, identity, read_rows, write_json, write_rows
from ..data import tokenizer_for, training_example
from ..model import (
    _run_attention_pass2_kvshare, attach, bypass_adapters, detach, environment,
    load_model, require_gpu, set_active_loops, set_use_router,
)
from ..report import comparison
from ..train import optimizer_for
from .data import forbidden_prompts, stream
from .runtime import Budget

ARMS = ("b0", "static", "feedback", "b3", "local", "block")


class SlotCache(DynamicCache):
    # Keep the K/V actually used by pass 1, including the current sliding-window position.
    def __init__(self, config):
        super().__init__(config=config)
        self.slot_kv = None

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        result = super().update(key_states, value_states, layer_idx, *args, **kwargs)
        if self.slot_kv is not None and layer_idx in self.slot_kv:
            self.slot_kv[layer_idx] = result
        return result


class SlotPilot(torch.nn.Module):
    def __init__(self, model, cfg, arm, initial_token, loops):
        super().__init__()
        if arm not in ARMS or not 1 <= loops <= cfg["max_extra_loops"]:
            raise ValueError("Invalid pilot arm or loop count")
        self.model = model
        self.layers = tuple(cfg["layers"])
        if not self.layers or tuple(sorted(set(self.layers))) != self.layers:
            raise ValueError("Pilot layers must be unique and in strictly increasing order")
        self.arm = arm
        self.loops = loops
        variant = {"b3": "b3", "local": "alrn_kvshare", "block": "alrn_kvshare"}.get(arm, "b0")
        attach(model, cfg, variant)
        set_active_loops(model, cfg, loops)
        set_use_router(model, cfg, False)
        if arm != "b0":
            embedding = model.get_input_embeddings().weight[initial_token].detach().float()
            initial = embedding.clone() if arm == "static" else torch.zeros_like(embedding)
            self.slot = torch.nn.Parameter(initial)
            self.register_buffer("slot_rms", embedding.square().mean().sqrt())
        self.eval()

    def _feedback(self, last_hidden):
        state = last_hidden.float()
        return state * (self.slot_rms / state.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt())

    def _block_slot(self, slot, cache):
        layers = [self.model.model.layers[index] for index in self.layers]
        anchors = {}

        def remember(index):
            def hook(layer, args, kwargs):
                anchors[index] = (args[0], kwargs["position_embeddings"], kwargs["attention_mask"])
            return hook

        def recur(layer, args, output):
            for step in range(self.loops):
                for index, member in zip(self.layers, layers, strict=True):
                    anchor, position, mask = anchors[index]
                    key, value = cache.slot_kv[index]
                    adapter = member.alrn_adapter
                    alpha = adapter.gate_alpha(step)
                    delta, beta = adapter.compute_step(output, step)
                    value_in = (1 - alpha) * anchor + alpha * output + delta
                    attended = _run_attention_pass2_kvshare(member, value_in, key, value, position, mask)
                    ffn = member.feed_forward(member.ffn_norm(attended))
                    if member.use_sandwich_norm:
                        ffn = member.post_ffn_norm(ffn)
                    output = output + beta.to(output.dtype) * (attended + ffn - output)
            return output

        cache.slot_kv = dict.fromkeys(self.layers)
        try:
            with ExitStack() as stack:
                stack.enter_context(bypass_adapters(self.model))
                for index, layer in zip(self.layers, layers, strict=True):
                    handle = layer.register_forward_pre_hook(remember(index), with_kwargs=True)
                    stack.callback(handle.remove)
                stack.callback(layers[-1].register_forward_hook(recur).remove)
                self.model.model(inputs_embeds=slot, past_key_values=cache, use_cache=True)
        finally:
            cache.slot_kv = None

    def forward(self, prefix, tail, *, use_slot=True):
        """Return teacher-forced logits at tail positions, and the advanced hybrid cache."""
        cache = SlotCache(self.model.config)
        with torch.no_grad(), bypass_adapters(self.model):
            prefill = self.model.model(prefix, past_key_values=cache, use_cache=True)
        if self.arm != "b0" and use_slot:
            slot = self.slot
            if self.arm != "static":
                slot = slot + self._feedback(prefill.last_hidden_state[:, -1:])
            slot = slot.expand(prefix.shape[0], 1, -1).to(prefill.last_hidden_state.dtype)
            if self.arm == "block":
                self._block_slot(slot, cache)
            else:
                self.model.model(inputs_embeds=slot, past_key_values=cache, use_cache=True)
        with bypass_adapters(self.model):
            tail_logits = [
                self.model(token, past_key_values=cache, use_cache=True).logits
                for token in tail.split(1, dim=1)
            ]
        return torch.cat(tail_logits, dim=1), cache


def example(tokenizer, row):
    encoded = training_example(tokenizer, row["multi_prompt"], row["answer"])
    first = next(index for index, label in enumerate(encoded["labels"]) if label != -100)
    close = tokenizer.encode("</think>", add_special_tokens=False)
    if len(close) != 1 or encoded["input_ids"][first - 1:first] != close:
        raise ValueError("Expected one think boundary token before the answer")
    targets = encoded["labels"][first:first + 2]
    if len(targets) != 2 or min(targets) < 0 or targets[-1] != tokenizer.eos_token_id:
        raise ValueError("Expected one answer token followed by EOS")
    allowed = [tokenizer.encode(label, add_special_tokens=False) for label in row["labels"]]
    if any(len(ids) != 1 for ids in allowed) or [targets[0]] not in allowed:
        raise ValueError("Expected atomic constrained labels including the answer")
    return (
        encoded["input_ids"][:first - 1], [close[0], targets[0]], targets, [ids[0] for ids in allowed],
    )


def run(cfg, output, *, smoke, budget):
    require_gpu()
    tokenizer = tokenizer_for(cfg)
    initial_token, = tokenizer.encode(".", add_special_tokens=False)
    seed, = cfg["seeds"]
    splits = {name: list(stream(cfg, name, cfg["data_seed"])) for name in ("validation", "test", "ood")}
    train = list(stream(cfg, "train", seed, forbidden_prompts(splits)))
    if smoke:
        train = train[:12]
        splits = {name: rows[:12] for name, rows in splits.items()}
    datasets = {name: [(row, example(tokenizer, row)) for row in rows]
                for name, rows in {"train": train, **splits}.items()}
    output.mkdir(parents=True)
    package = Path(__file__).resolve().parents[1]
    sources = ("latent/v7a.py", "latent/data.py", "data.py", "model.py", "train.py", "report.py")
    write_json(output / "manifest.json", dict(
        config=identity(cfg), seed=seed, smoke=smoke, runtime=environment(),
        source_sha256={name: file_hash(package / name) for name in sources},
        splits={name: {"rows": len(rows), "sha256": digest([row for row, _ in rows])}
                for name, rows in datasets.items()},
    ))

    model = load_model(cfg, "b0")
    if model.device.type != "cuda":
        raise RuntimeError("Pilot requires CUDA")
    report = {}
    device = model.device

    def tensor(ids):
        return torch.tensor([ids], device=device)

    for arm in ARMS:
        set_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        pilot = SlotPilot(model, cfg, arm, initial_token, cfg["slot_loops"])
        parameters = {name: p for name, p in pilot.named_parameters() if p.requires_grad}
        record = []
        weights_sha256 = None
        if parameters:
            if arm in ("b3", "local", "block"):
                optimizer = optimizer_for(model, cfg)
                optimizer.add_param_group({"params": [pilot.slot], "lr": cfg["learning_rate"],
                                           "weight_decay": cfg["weight_decay"]})
            else:
                optimizer = torch.optim.AdamW(parameters.values(), lr=cfg["learning_rate"],
                                              weight_decay=cfg["weight_decay"])
            optimizer.zero_grad(set_to_none=True)
            batches = datasets["train"]
            losses = []
            for index, (_, (prefix, tail, targets, _)) in enumerate(batches):
                if not budget.available():
                    raise TimeoutError("GPU budget reached while training v7a")
                logits, cache = pilot(tensor(prefix), tensor(tail))
                loss = torch.nn.functional.cross_entropy(logits[0].float(), tensor(targets)[0])
                losses.append(loss.detach())
                start = index - index % cfg["batch_size"]
                (loss / min(cfg["batch_size"], len(batches) - start)).backward()
                del logits, loss, cache
                if (index + 1) % cfg["batch_size"] == 0 or index + 1 == len(batches):
                    grad = torch.nn.utils.clip_grad_norm_(parameters.values(), cfg["clip"], error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    record.append({"examples": index + 1, "mean_loss": torch.stack(losses).mean().item(),
                                   "grad_norm": grad.item()})
                    losses.clear()
                    if len(record) % 8 == 0 or index + 1 == len(batches):
                        print(f"{arm}: trained {index + 1}/{len(batches)}, loss={record[-1]['mean_loss']:.3f}", flush=True)
            weights = output / f"{arm}.safetensors"
            save_file({name: p.detach().cpu() for name, p in parameters.items()}, weights)
            weights_sha256 = file_hash(weights)
            write_rows(output / f"{arm}-train.jsonl", record)
            del optimizer
        metrics = evaluate(pilot, datasets, output, budget)
        report[arm] = dict(metrics=metrics, updates=len(record), weights_sha256=weights_sha256,
                           trainable=sum(p.numel() for p in parameters.values()),
                           slot_positions=int(arm != "b0"),
                           extra_attention_passes=len(cfg["layers"]) * cfg["slot_loops"] if arm in ("local", "block") else 0,
                           peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
        write_json(output / "report.json", report)
        print(f"{arm}: updates={len(record)}, peak={report[arm]['peak_allocated_mib']:.0f} MiB", flush=True)
        detach(model, cfg)
    write_json(output / "paired.json", paired_results(output, cfg, seed))


def paired_results(output, cfg, seed):
    result = {}
    for split in ("validation", "test", "ood"):
        rows = {arm: read_rows(output / f"{arm}-{split}.jsonl") for arm in ARMS}
        baseline_ids = [r["id"] for r in rows["b0"]]
        for arm in ARMS[1:]:
            if [r["id"] for r in rows[arm]] != baseline_ids:
                raise ValueError(f"Mismatched {split} IDs for {arm}")
        groups = defaultdict(list)
        for index, row in enumerate(rows["b0"]):
            groups[f"{row['family']}:{row['depth']}"].append(index)
        result[split] = {}
        for stratum, indices in groups.items():
            values = {
                arm: np.array([[rows[arm][i]["multi"], int(arm != "b0"), rows[arm][i]["seconds"]]
                               for i in indices])
                for arm in ARMS
            }
            paired = comparison(values, [np.arange(len(indices))], cfg["bootstrap_draws"], seed)
            for group in ("metrics", "comparisons"):
                for metrics in paired[group].values():
                    metrics["mean_slot_positions"] = metrics.pop("mean_tokens")
            result[split][stratum] = paired
    return result


@torch.inference_mode()
def evaluate(pilot, datasets, output, budget):
    metrics = {}
    device = pilot.model.device
    for split in ("validation", "test", "ood"):
        samples = []
        strata = defaultdict(list)
        for row, (prefix, tail, targets, allowed) in datasets[split]:
            if not budget.available():
                raise TimeoutError("GPU budget reached while evaluating v7a")
            prefix_ids = torch.tensor([prefix], device=device)
            tail_ids = torch.tensor([[tail[0]]], device=device)
            torch.cuda.synchronize()
            start = perf_counter()
            logits, _ = pilot(prefix_ids, tail_ids)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            prediction = allowed[logits[0, 0, allowed].argmax().item()]
            hit = prediction == targets[0]
            samples.append(dict(id=row["id"], family=row["family"], depth=row["depth"],
                                template=row["template"], multi=hit, prediction_token=prediction, seconds=elapsed))
            strata[f"{row['family']}:{row['depth']}"].append(hit)
        write_rows(output / f"{pilot.arm}-{split}.jsonl", samples)
        print(f"{pilot.arm}: scored {split} ({len(samples)} cases)", flush=True)
        metrics[split] = {name: {"n": len(hits), "accuracy": sum(hits) / len(hits)}
                          for name, hits in sorted(strata.items())}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="latent-pilot-v7a.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    with exclusive(cfg["work_dir"] / ".lock"):
        if args.output.exists():
            parser.error("--output must be a new directory")
        with Budget(cfg, "smoke" if args.smoke else "pilot") as budget:
            run(cfg, args.output, smoke=args.smoke, budget=budget)


if __name__ == "__main__":
    main()
