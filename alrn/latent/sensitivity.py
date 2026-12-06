from collections import defaultdict
import math

import torch

from ..common import write_json
from ..data import tokenizer_for, training_example
from ..model import attach, detach, environment, load_model, require_gpu
from .data import split_rows
from .runtime import provenance

BETAS = (0.1, 0.25, 0.5)


def _layer_type(layer):
    if not layer.is_attention_layer:
        return "conv"
    return "sliding_attention" if layer.self_attn.sliding_window is not None else "full_attention"


def _stratified_subset(rows, per_stratum=16):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["family"], row["depth"]].append(row)
    selected = []
    for key in sorted(buckets):
        selected.extend(buckets[key][:per_stratum])
    return selected


def _sequence_batches(tokenizer, rows, task_key, target_key, batch_size=16):
    encoded = []
    for row in rows:
        example = training_example(tokenizer, row[task_key], row[target_key])
        labels = example["labels"]
        indices = [i - 1 for i, label in enumerate(labels) if label != -100]
        targets = [example["input_ids"][i + 1] for i in indices]
        encoded.append((example["input_ids"], indices, targets))
    batches = []
    pad_id = tokenizer.pad_token_id
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start:start + batch_size]
        width = max(len(ids) for ids, _, _ in chunk)
        padded, mask, row_idx, pos_idx, tgt = [], [], [], [], []
        for b_idx, (ids, indices, targets) in enumerate(chunk):
            pad = width - len(ids)
            padded.append([pad_id] * pad + ids)
            mask.append([0] * pad + [1] * len(ids))
            for idx, y in zip(indices, targets):
                row_idx.append(b_idx)
                pos_idx.append(pad + idx)
                tgt.append(y)
        batches.append((
            torch.tensor(padded),
            torch.tensor(mask),
            torch.tensor(row_idx),
            torch.tensor(pos_idx),
            torch.tensor(tgt),
        ))
    return batches


@torch.inference_mode()
def _eval_nll(model, batches):
    total_loss = 0.0
    total_tokens = 0
    device = model.device
    for input_ids, mask, row_idx, pos_idx, targets in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(
                input_ids=input_ids.to(device),
                attention_mask=mask.to(device),
                use_cache=False,
            ).logits
        selected = logits[row_idx.to(device), pos_idx.to(device)].float()
        loss = torch.nn.functional.cross_entropy(selected, targets.to(device), reduction="sum")
        total_loss += float(loss.item())
        total_tokens += int(targets.numel())
    return total_loss / max(1, total_tokens)


@torch.inference_mode()
def _eval_anchor_nll(model, anchors):
    total_loss = 0.0
    total_tokens = 0
    device = model.device
    for row in anchors:
        tokens = row["tokens"]
        input_ids = torch.tensor([tokens[:-1]], device=device)
        targets = torch.tensor(tokens[1:], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=input_ids, use_cache=False).logits[0].float()
        loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
        total_loss += float(loss.item())
        total_tokens += int(targets.numel())
    return total_loss / max(1, total_tokens)


def scan_layers(cfg, budget):
    require_gpu()
    locked = provenance(cfg)
    tokenizer = tokenizer_for(cfg)
    validation = _stratified_subset(split_rows(cfg, "validation"), per_stratum=16)
    anchors = split_rows(cfg, "anchor_validation")[:32]
    state_batches = _sequence_batches(tokenizer, validation, "state_prompt", "state")
    multi_batches = _sequence_batches(tokenizer, validation, "multi_prompt", "answer")

    model = load_model(cfg, "b0").eval()
    base_state = _eval_nll(model, state_batches)
    base_multi = _eval_nll(model, multi_batches)
    base_anchor = _eval_anchor_nll(model, anchors)
    baseline = {"state_nll": base_state, "multi_nll": base_multi, "anchor_nll": base_anchor}

    entries = []
    num_layers = len(model.model.layers)
    layer_types = [_layer_type(layer) for layer in model.model.layers]
    scans = [
        ("mlp", "alrn_mlp", list(range(num_layers))),
        ("kvshare", "alrn_kvshare", [i for i in range(num_layers) if model.model.layers[i].is_attention_layer]),
    ]
    for mode, variant, indices in scans:
        for index in indices:
            if not budget.available():
                raise TimeoutError("Sensitivity scan reached GPU budget")
            single_cfg = {**cfg, "layers": [index], "gate_type": "sigmoid", "alpha_logit": 0.0, "beta_logit": 0.0}
            attach(model, single_cfg, variant)
            try:
                adapter = model.model.layers[index].alrn_adapter
                for beta in BETAS:
                    with torch.no_grad():
                        adapter.beta.fill_(math.log(beta / (1.0 - beta)))
                    state_nll = _eval_nll(model, state_batches)
                    multi_nll = _eval_nll(model, multi_batches)
                    anchor_nll = _eval_anchor_nll(model, anchors)
                    state_gain = base_state - state_nll
                    multi_gain = base_multi - multi_nll
                    entries.append({
                        "mode": mode,
                        "layer": index,
                        "layer_type": layer_types[index],
                        "beta": beta,
                        "state_nll": state_nll,
                        "multi_nll": multi_nll,
                        "anchor_nll": anchor_nll,
                        "state_gain": state_gain,
                        "multi_gain": multi_gain,
                        "combined_gain": state_gain + multi_gain,
                        "anchor_nll_delta": anchor_nll - base_anchor,
                    })
            finally:
                detach(model, single_cfg)

    summary = {}
    for mode in ("mlp", "kvshare"):
        by_layer = defaultdict(list)
        for row in entries:
            if row["mode"] == mode:
                by_layer[row["layer"]].append(row)
        ranked = []
        for layer_idx, rows in by_layer.items():
            best = max(rows, key=lambda r: r["combined_gain"])
            ranked.append(best)
        ranked.sort(key=lambda r: -r["combined_gain"])
        middle = [r for r in ranked if 4 <= r["layer"] <= num_layers - 5]
        summary[mode] = {
            "top_all": ranked[:6],
            "top_middle": middle[:6],
            "recommended_top4_middle": sorted(r["layer"] for r in middle[:4]),
        }

    out = cfg["work_dir"] / "sensitivity.json"
    write_json(out, {
        "provenance": locked,
        "environment": environment(),
        "sample_counts": {"validation": len(validation), "anchor_validation": len(anchors)},
        "baseline": baseline,
        "layer_types": {str(i): t for i, t in enumerate(layer_types)},
        "summary": summary,
        "entries": entries,
    })
    print(f"Wrote {out}", flush=True)
