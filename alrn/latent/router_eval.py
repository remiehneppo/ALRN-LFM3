from collections import defaultdict
import gc
from itertools import islice
import random
import types

import torch

from ..common import digest, file_hash, read_rows, write_json
from ..data import render, tokenizer_for
from ..model import (environment, get_router, load_adapter, load_model,
                     record_router_decisions, require_gpu, set_active_loops, set_use_router)
from ..model import LoopRouter
from .data import forbidden_prompts, split_rows, stream
from .phase1 import (_cot_anchor_row, _summarize_routed, accuracy, journal, knockout,
                     score_cases, selections, splits, variants_for)
from .runtime import provenance
from .scoring import paired

FIELDS = ("state", "answer", "multi")


def _sample_offsets(start, stop, max_samples, rng):
    span = list(range(start, stop))
    if len(span) <= max_samples:
        return span
    chosen = {start, stop - 1}
    remaining = [i for i in span if i not in chosen]
    need = max_samples - len(chosen)
    if need > 0:
        chosen.update(rng.sample(remaining, need))
    return sorted(chosen)


@torch.inference_mode()
def _extract_z6_positions(model, layer_idx, tokenizer, items, batch_size=32):
    """Extract normalized input isn't applied yet: raw Layer-6 output z_6 at specified offsets."""
    captured = {}

    def hook(_module, _inp, out):
        captured["z6"] = out[0] if isinstance(out, tuple) else out

    handle = model.model.layers[layer_idx].register_forward_hook(hook)
    chunks = []
    try:
        for begin in range(0, len(items), batch_size):
            batch = items[begin:begin + batch_size]
            width = max(len(ids) for ids, _ in batch)
            padded = [[tokenizer.pad_token_id] * (width - len(ids)) + ids for ids, _ in batch]
            mask = [[0] * (width - len(ids)) + [1] * len(ids) for ids, _ in batch]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
                model(
                    input_ids=torch.tensor(padded, device=model.device),
                    attention_mask=torch.tensor(mask, device=model.device),
                    use_cache=False,
                    logits_to_keep=1,
                )
            z6 = captured["z6"].float()
            for row_i, (ids, offsets) in enumerate(batch):
                shift = width - len(ids)
                for off in offsets:
                    chunks.append(z6[row_i, shift + off].cpu())
    finally:
        handle.remove()
    return torch.stack(chunks, dim=0)


def _train_sequence_router(cfg, tokenizer, held, *, train_rows_limit=2400):
    """Extract frozen Layer-6 features once and train a calibrated LoopRouter."""
    first_layer = int(cfg["layers"][0])
    b0 = load_model(cfg, "b0").eval()
    try:
        layer = b0.model.layers[first_layer]
        width = layer.ffn_norm.weight.numel()
        eps = layer.ffn_norm.variance_epsilon
        norm_cls = type(layer.ffn_norm)

        forbidden = forbidden_prompts(held)
        train_rows = list(islice(stream(cfg, "train", cfg["seeds"][0], forbidden), train_rows_limit))
        wiki_rows = split_rows(cfg, "anchor_train")[:300]
        cot_rows = [_cot_anchor_row(tokenizer, r) for r in split_rows(cfg, "grpo_train")[:300]]
        rng = random.Random(f"{cfg['data_seed']}:router_v6b")

        syn_items, y_run, y_multi, y_extra, is_multi = [], [], [], [], []
        for row in train_rows:
            s_ids = tokenizer.encode(render(tokenizer, row["state_prompt"]) + "</think>", add_special_tokens=False)
            syn_items.append((s_ids, [len(s_ids) - 1]))
            y_run.append(1.0)
            y_multi.append(0.0)
            y_extra.append(0.0)
            is_multi.append(0.0)

            m_ids = tokenizer.encode(render(tokenizer, row["multi_prompt"]) + "</think>", add_special_tokens=False)
            syn_items.append((m_ids, [len(m_ids) - 1]))
            y_run.append(1.0)
            y_multi.append(1.0)
            y_extra.append(float(row["depth"] - 2))
            is_multi.append(1.0)

        wiki_items = []
        for row in wiki_rows:
            ids = row["tokens"][:256]
            offs = _sample_offsets(0, len(ids), 4, rng)
            wiki_items.append((ids, offs))
            for _ in offs:
                y_run.append(0.0)
                y_multi.append(0.0)
                y_extra.append(0.0)
                is_multi.append(0.0)

        cot_items = []
        for row in cot_rows:
            ids = row["tokens"][:256]
            offs = _sample_offsets(int(row["cot_start"]), len(ids) - 1, 4, rng)
            cot_items.append((ids, offs))
            for _ in offs:
                y_run.append(1.0)
                y_multi.append(0.0)
                # Leave target_extra unsupervised on CoT so extra_head only learns depth scaling on multi_prompt.
                y_extra.append(0.0)
                is_multi.append(0.0)

        x_all = _extract_z6_positions(b0, first_layer, tokenizer, syn_items + wiki_items + cot_items, batch_size=32)
    finally:
        del b0
        gc.collect()
        torch.cuda.empty_cache()

    device = torch.device("cuda")
    x_dev = x_all.to(device)
    t_run = torch.tensor(y_run, device=device, dtype=torch.float32)
    t_multi = torch.tensor(y_multi, device=device, dtype=torch.float32)
    t_extra = torch.tensor(y_extra, device=device, dtype=torch.float32)
    m_multi = torch.tensor(is_multi, device=device, dtype=torch.bool)
    m_run = t_run > 0.5

    torch.manual_seed(int(cfg["data_seed"]))
    router = LoopRouter(width, eps, norm_cls, dropout=float(cfg.get("router_dropout", 0.1))).to(device)
    optimizer = torch.optim.AdamW(
        router.parameters(),
        lr=float(cfg.get("router_lr", 1e-3)),
        weight_decay=float(cfg.get("router_weight_decay", 1e-2)),
    )
    router.train()
    for _ in range(300):
        optimizer.zero_grad()
        logit_run, logit_multi, raw_extra = router(x_dev)
        l_run = torch.nn.functional.binary_cross_entropy_with_logits(logit_run, t_run)
        l_multi = torch.nn.functional.binary_cross_entropy_with_logits(logit_multi[m_run], t_multi[m_run])
        l_extra = torch.nn.functional.mse_loss(raw_extra[m_multi], t_extra[m_multi])
        loss = l_run + l_multi + l_extra
        loss.backward()
        optimizer.step()

    router.eval()
    return {k: v.detach().cpu() for k, v in router.state_dict().items()}


def _install_sequence_router(model, cfg, router_state):
    router = get_router(model, cfg)
    if router is None:
        return None
    router.load_state_dict(router_state)
    router.eval()

    @torch.no_grad()
    def _seq_predict(self, hidden_states, max_loops):
        k_last = LoopRouter.predict_loops(self, hidden_states[:, -1:, :], max_loops)
        return k_last.expand(hidden_states.shape[0], hidden_states.shape[1]).contiguous()

    router.predict_loops = types.MethodType(_seq_predict, router)
    return router


@torch.inference_mode()
def _token_routing_on_anchors(model, cfg, tokenizer, router, rows, *, cot=False):
    first_layer = int(cfg["layers"][0])
    items = []
    for r in rows:
        ids = r["tokens"][:256]
        start = int(r["cot_start"]) if cot else 0
        stop = len(ids) - 1 if cot else len(ids)
        offs = list(range(start, stop))
        if offs:
            items.append((ids, offs))
    prev_use = model.model.layers[first_layer].alrn_adapter.use_router
    set_use_router(model, cfg, False)
    try:
        z6_tokens = _extract_z6_positions(model, first_layer, tokenizer, items, batch_size=16).to(model.device)
        preds = LoopRouter.predict_loops(router, z6_tokens, int(cfg.get("router_max_loops", 6))).cpu()
        return _summarize_routed([preds], last_token_only=False)
    finally:
        set_use_router(model, cfg, prev_use)


def _trace_seq_routing(model, tokenizer, rows, target):
    with record_router_decisions(model.eval()) as recorded:
        accuracy(score_cases_target(model, tokenizer, rows, target))
        return _summarize_routed(recorded, last_token_only=True)


def score_cases_target(model, tokenizer, rows, target):
    from .phase1 import constrained
    hits = constrained(model, tokenizer, rows, targets=(target,))
    return [dict(id=row["id"], family=row["family"], depth=row["depth"],
                 state=hit, answer=hit, multi=hit) for row, hit in zip(rows, hits, strict=True)]


def _summarize_split(records_by_key, seeds):
    all_rows = list(records_by_key.values())
    overall = accuracy(all_rows)["all"]
    per_seed = {}
    for seed in seeds:
        seed_rows = [row for (row_seed, _), row in records_by_key.items() if row_seed == seed]
        per_seed[str(seed)] = {field: accuracy(seed_rows)["all"][field] for field in FIELDS}
    strata_rows = defaultdict(list)
    for row in all_rows:
        strata_rows[f"{row['family']}:{row['depth']}"].append(row)
    by_stratum = {}
    for key in sorted(strata_rows):
        group = strata_rows[key]
        by_stratum[key] = {
            "count": len(group) // len(seeds),
            **{field: sum(row[field] for row in group) / len(group) for field in FIELDS},
        }
    return {
        **{field: overall[field] for field in FIELDS},
        "cases_per_seed": len(all_rows) // len(seeds),
        "per_seed": per_seed,
        "by_stratum": by_stratum,
    }


def _filter_family(records_by_key, family):
    return {key: row for key, row in records_by_key.items() if row["family"] == family}


def evaluate_calibrated_router(cfg, budget, *, train_rows_limit=2400, stage="solver"):
    """Train a sequence-level calibrated Layer-6 router on v6 checkpoints and evaluate without oracle."""
    require_gpu()
    if cfg.get("router_mode", "none") != "layer6_hard":
        raise ValueError(f"eval-router requires router_mode='layer6_hard', got {cfg.get('router_mode')!r}")

    locked = provenance(cfg)
    picked = selections(cfg, stage)
    if not picked:
        raise FileNotFoundError(f"Missing verified Phase 1 selections for stage={stage!r}")

    available = set(variants_for(cfg))
    for req in ("b3", "identity_kvshare", "alrn_kvshare"):
        if req not in available:
            raise ValueError(f"Expected variant {req!r} in {cfg.get('variants')}")

    tokenizer = tokenizer_for(cfg)
    held = splits(cfg)
    seeds = list(cfg["seeds"])

    b3_records = {}
    for split in ("ood", "test"):
        b3_records[split] = {}
        expected = len(held[split])
        for seed in seeds:
            b3_path = cfg["work_dir"] / f"{stage}-eval" / "b3" / str(seed) / split / "results.jsonl"
            if not b3_path.is_file():
                raise FileNotFoundError(f"Missing b3 baseline results: {b3_path}")
            rows = read_rows(b3_path)
            if len(rows) != expected:
                raise ValueError(f"Expected {expected} rows in {b3_path}, got {len(rows)}")
            b3_records[split].update({(seed, row["id"]): row for row in rows})

    out_root = cfg["work_dir"] / "router-v6b"
    out_root.mkdir(parents=True, exist_ok=True)
    router_path = out_root / "router.pt"
    if not budget.available():
        return None
    router_state = _train_sequence_router(cfg, tokenizer, held, train_rows_limit=int(train_rows_limit))
    torch.save(router_state, router_path)
    router_sha = file_hash(router_path)

    modes = (
        ("alrn_kvshare", "alrn_kvshare", "full"),
        ("identity_kvshare", "identity_kvshare", "full"),
        ("knockout_alrn_kvshare", "alrn_kvshare", "identity"),
    )
    records = {split: {mode: {} for mode, _, _ in modes} for split in ("ood", "test")}
    routing_stats = {}
    max_loops = int(cfg.get("router_max_loops", 6))

    for mode, variant, ko_mode in modes:
        for seed in seeds:
            if not budget.available():
                return None
            checkpoint = picked[(variant, seed)]
            model = load_model(cfg, variant).eval()
            load_adapter(model, cfg, variant, checkpoint)
            knockout(model, cfg, ko_mode)
            router = _install_sequence_router(model, cfg, router_state)
            set_active_loops(model, cfg, max_loops)
            set_use_router(model, cfg, True, max_loops=max_loops)
            signature = dict(
                locked,
                mode=mode,
                seed=seed,
                environment=environment(),
                checkpoint=file_hash(checkpoint / "adapter.safetensors"),
                calibrated_router=router_sha,
            )
            for split in ("ood", "test"):
                source = held[split]
                eval_dir = out_root / mode / str(seed) / split
                rows = journal(
                    eval_dir,
                    {**signature, "split": split},
                    (source[i:i + 16] for i in range(0, len(source), 16)),
                    lambda batch: score_cases(model, tokenizer, batch),
                    budget,
                )
                if rows is None:
                    return None
                records[split][mode].update({(seed, row["id"]): row for row in rows})

            if mode == "alrn_kvshare" and seed == seeds[0]:
                ood_all = held["ood"]
                test_all = held["test"]
                p5 = [r for r in ood_all if r["family"] == "pointer" and r["depth"] == 5]
                p6 = [r for r in ood_all if r["family"] == "pointer" and r["depth"] == 6]
                s5 = [r for r in ood_all if r["family"] == "state" and r["depth"] == 5]
                s6 = [r for r in ood_all if r["family"] == "state" and r["depth"] == 6]
                test_ptr = {d: [r for r in test_all if r["family"] == "pointer" and r["depth"] == d] for d in (2, 3, 4)}
                anc_sample = split_rows(cfg, "anchor_validation")[:32]
                cot_sample = [_cot_anchor_row(tokenizer, r) for r in split_rows(cfg, "grpo_validation")[:32]]
                routing_stats = {
                    "ood_state": _trace_seq_routing(model, tokenizer, ood_all, "state_prompt"),
                    "ood_pointer_d5": _trace_seq_routing(model, tokenizer, p5, "multi_prompt"),
                    "ood_pointer_d6": _trace_seq_routing(model, tokenizer, p6, "multi_prompt"),
                    "ood_state_d5": _trace_seq_routing(model, tokenizer, s5, "multi_prompt"),
                    "ood_state_d6": _trace_seq_routing(model, tokenizer, s6, "multi_prompt"),
                    **{f"test_pointer_d{d}": _trace_seq_routing(model, tokenizer, rows_d, "multi_prompt") for d, rows_d in test_ptr.items()},
                    "anchor_wiki_per_token": _token_routing_on_anchors(model, cfg, tokenizer, router, anc_sample, cot=False),
                    "anchor_cot_per_token": _token_routing_on_anchors(model, cfg, tokenizer, router, cot_sample, cot=True),
                }
            del model
            gc.collect()
            torch.cuda.empty_cache()

    draws = int(cfg["bootstrap_draws"])
    data_seed = int(cfg["data_seed"])
    summary = {}
    for split in ("ood", "test"):
        split_summary = {"b3": _summarize_split(b3_records[split], seeds)}
        for mode, _, _ in modes:
            split_summary[mode] = _summarize_split(records[split][mode], seeds)
        summary[split] = split_summary

    comparisons = {}
    scopes = (
        ("ood", records["ood"], b3_records["ood"]),
        (
            "ood_pointer",
            {mode: _filter_family(rows, "pointer") for mode, rows in records["ood"].items()},
            _filter_family(b3_records["ood"], "pointer"),
        ),
        ("test", records["test"], b3_records["test"]),
    )
    for scope_name, scoped, scoped_b3 in scopes:
        kv = scoped["alrn_kvshare"]
        ident = scoped["identity_kvshare"]
        ko = scoped["knockout_alrn_kvshare"]
        comparisons[scope_name] = {
            "state_kvshare_minus_b3": paired(kv, scoped_b3, "state", draws, data_seed),
            "state_kvshare_minus_knockout": paired(kv, ko, "state", draws, data_seed),
            "state_kvshare_minus_identity": paired(kv, ident, "state", draws, data_seed),
            "answer_kvshare_minus_b3": paired(kv, scoped_b3, "answer", draws, data_seed),
            "multi_kvshare_minus_b3": paired(kv, scoped_b3, "multi", draws, data_seed),
            "multi_kvshare_minus_knockout": paired(kv, ko, "multi", draws, data_seed),
            "multi_kvshare_minus_identity": paired(kv, ident, "multi", draws, data_seed),
        }

    report = {
        "provenance": locked,
        "environment": environment(),
        "train_rows_limit": int(train_rows_limit),
        "router_sha256": router_sha,
        "router_digest": digest({k: v.shape for k, v in router_state.items()}),
        "seeds": seeds,
        "checkpoints": {f"{v}-{s}": str(picked[(v, s)]) for _, v, _ in modes[:2] for s in seeds},
        "routing_stats": routing_stats,
        "summary": summary,
        "comparisons": comparisons,
    }
    report_path = out_root / "report.json"
    write_json(report_path, report)
    print(f"=== Calibrated Sequence Router v6b ({report_path}) ===", flush=True)
    print(
        f"OOD: alrn_kvshare state={summary['ood']['alrn_kvshare']['state']:.4f} "
        f"multi={summary['ood']['alrn_kvshare']['multi']:.4f} "
        f"(p5={summary['ood']['alrn_kvshare']['by_stratum']['pointer:5']['multi']:.4f}, "
        f"p6={summary['ood']['alrn_kvshare']['by_stratum']['pointer:6']['multi']:.4f})",
        flush=True,
    )
    print(
        f"Test: alrn_kvshare state={summary['test']['alrn_kvshare']['state']:.4f} "
        f"multi={summary['test']['alrn_kvshare']['multi']:.4f}",
        flush=True,
    )
    return report
