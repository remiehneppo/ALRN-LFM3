"""Phase v8b-3: 3-Seed Confirmation (seeds 42, 123, 2026) at cap = 1024 / 2048 / 4096.

Reuses the completed seed-42 checkpoint of the winning dev configuration (`v8b-static` or
`v8b-adaptive`), trains seeds 123 and 2026 with the exact same Group-Conditional GRPO +
Hard GSM8K + WikiText Anchor KL schedule, and evaluates all 3 seeds on:
  - Holdout 100 (OOD pointer d5/d6 + OOD state d5/d6 + BBH holdout) at cap=1024
  - Math 400 (200 GSM8K + 200 strict zero-shot SVAMP) at cap = 1024, 2048, 4096
comparing against cached b0 baselines with multi-seed paired bootstrap 95% CIs.
"""

import argparse
import gc
import math
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..__main__ import exclusive
from ..common import digest, file_hash, read_json, read_rows, write_json, write_rows
from .scoring import rollout
from .v8_confirm_3seed import SEEDS, agg_multi_seed, multi_seed_paired
from .v8_grpo import MODEL_ID, REVISION, evaluate_branch
from .v8_infer import load_for_inference
from .v8_longcap_eval import derive_at_cap
from .v8_scratchpad import (
    clear_v8_cache,
    detach_v8,
    set_v8_gate_scale,
)
from .v8_transfer import eval_split
from .v8b_grpo import (
    build_v8b_train_rows,
    select_hard_gsm_rows,
    train_v8b_branch,
)


def check_cache(receipt, identity, outputs):
    existing = [p for p in outputs if p.exists()]
    if not existing and not receipt.exists():
        return
    if (not receipt.exists() or len(existing) != len(outputs)
            or read_json(receipt) != cache_record(identity, outputs)):
        raise ValueError(f"Unverified or incompatible rollout cache in {receipt.parent}; choose a fresh --output")


def cache_record(identity, outputs):
    return {"inputs": identity, "outputs": {p.name: file_hash(p) for p in outputs}}


def main():
    parser = argparse.ArgumentParser(description="Phase v8b-3: 3-Seed Confirmation (cap 1024/2048/4096)")
    parser.add_argument("--branch-name", type=str, required=True)
    parser.add_argument("--adaptive-gate", action="store_true")
    parser.add_argument("--seed42-ckpt", type=Path, required=True)
    parser.add_argument("--existing-3seed-root", type=Path, default=None, help="Optional dir with seed-123/v8-static/checkpoint etc.")
    parser.add_argument("--gate-scale", type=float, default=1.0)
    parser.add_argument("--hard-gsm-cache", type=Path, default=Path("runs/v8b-hard-gsm96.jsonl"))
    parser.add_argument("--seed42-v8-source", type=Path, default=Path("runs/v8-grpo-killtest-seed42"))
    parser.add_argument("--v8-confirm-dir", type=Path, default=Path("runs/v8-confirm-3seed"))
    parser.add_argument("--v8-longcap-dir", type=Path, default=Path("runs/v8-longcap-4096"))
    parser.add_argument("--data-dir", type=Path, default=Path("runs/latent-pilot-v6/data"))
    parser.add_argument("--output", type=Path, default=Path("runs/v8b-3-confirm-3seed"))
    parser.add_argument("--train-cap", type=int, default=1536)
    parser.add_argument("--wiki-anchor-weight", type=float, default=0.05)
    parser.add_argument("--wiki-anchor-every", type=int, default=4)
    parser.add_argument("--length-penalty", type=float, default=0.35)
    parser.add_argument("--penalty-start", type=int, default=64)
    args = parser.parse_args()

    if not math.isfinite(args.gate_scale) or args.gate_scale < 0:
        parser.error("--gate-scale must be finite and nonnegative")
    with exclusive(args.output / ".confirm.lock"):
        run(args)


def run(args):
    holdout_rows = read_rows(args.seed42_v8_source / "eval-split.jsonl")
    math_rows = read_rows(args.data_dir / "gsm_test.jsonl") + read_rows(args.data_dir / "svamp.jsonl")
    row_by_id = {r["id"]: r for r in math_rows}
    anchor_train = read_rows(args.data_dir / "anchor_train.jsonl")

    # Load cached b0 references across all 3 caps.
    b0_holdout = read_rows(args.seed42_v8_source / "eval-b0.jsonl")
    b0_by_cap = {
        1024: read_rows(args.v8_confirm_dir / "transfer-b0-400.jsonl"),
        2048: read_rows(args.v8_longcap_dir / "b0-cap2048.jsonl"),
        4096: read_rows(args.v8_longcap_dir / "b0-cap4096.jsonl"),
    }

    # These archived b0 files predate per-run receipts. Pin the released questions and records together.
    references = read_json(Path(__file__).with_name("v8_b0_references.json"))
    observed = {"holdout-1024": {"questions": digest(holdout_rows), "records": digest(b0_holdout)}}
    for cap, rows in b0_by_cap.items():
        observed[f"math-{cap}"] = {"questions": digest(math_rows), "records": digest(rows)}
    if observed != references:
        raise ValueError("Archived b0 references or questions changed; use v8_pilot for a fresh paired evaluation")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        code_revision=REVISION,
        trust_remote_code=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
    ).eval()

    hard_gsm = None
    holdout_res = {}
    math_by_cap = {1024: {}, 2048: {}, 4096: {}}
    train_meta = {}
    provenance = {}

    for seed in SEEDS:
        seed_dir = args.output / f"seed-{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        if seed == 42:
            ckpt_dir = args.seed42_ckpt
        elif args.existing_3seed_root is not None:
            ckpt_dir = args.existing_3seed_root / f"seed-{seed}" / "v8-static" / "checkpoint"
        else:
            ckpt_dir = seed_dir / args.branch_name / "checkpoint"

        if not (ckpt_dir / "v8_scratchpad.safetensors").exists():
            print(f"\n=== Training {args.branch_name} (seed={seed}) ===", flush=True)
            if hard_gsm is None:
                hard_gsm = select_hard_gsm_rows(model, tokenizer, args.data_dir, count=96,
                                                cache_path=args.hard_gsm_cache)
            train_rows, _ = build_v8b_train_rows(
                args.data_dir,
                hard_gsm,
                seed=seed,
                base_groups=128,
                smoke=False,
            )
            write_rows(seed_dir / "train-split.jsonl", train_rows)
            torch.cuda.reset_peak_memory_stats()
            ckpt_dir, tinfo = train_v8b_branch(
                model,
                tokenizer,
                train_rows,
                anchor_train,
                branch_name=args.branch_name,
                num_slots=8,
                num_loops=0,
                rank=32,
                adaptive_gate=args.adaptive_gate,
                group_size=4,
                cap=args.train_cap,
                penalty_start=args.penalty_start,
                length_penalty=args.length_penalty,
                kl_beta=0.02,
                wiki_anchor_weight=args.wiki_anchor_weight,
                wiki_anchor_every=args.wiki_anchor_every,
                body_lr=5e-4,
                gate_lr=5e-3,
                seed=seed,
                out_dir=seed_dir,
            )
            set_v8_gate_scale(model, args.gate_scale)
            train_meta[str(seed)] = tinfo
        else:
            print(f"\n=== Reusing checkpoint {ckpt_dir} ===", flush=True)
            detach_v8(model)
            manifest = read_json(ckpt_dir / "manifest.json")
            if (manifest.get("seed", seed) != seed
                    or manifest["v8"].get("adaptive_gate", False) != args.adaptive_gate):
                raise ValueError(f"Checkpoint seed or gate type differs from requested branch at {ckpt_dir}")
            load_for_inference(model, ckpt_dir, args.gate_scale)

        # 1. Holdout 100 at cap=1024
        holdout_path = seed_dir / f"eval-{args.branch_name}.jsonl"
        m1024_path = seed_dir / f"transfer-{args.branch_name}-400.jsonl"
        m2048_path = seed_dir / f"transfer-{args.branch_name}-400-cap2048.jsonl"
        m4096_path = seed_dir / f"transfer-{args.branch_name}-400-cap4096.jsonl"
        outputs = [holdout_path, m1024_path, m2048_path, m4096_path]
        source_dir = Path(__file__).parent
        source_names = ("scoring.py", "v8_longcap_eval.py", "v8_scratchpad.py",
                        "v8_transfer.py", "v8_grpo.py", "v8b_confirm_3seed.py")
        identity = {
            "model": MODEL_ID, "revision": REVISION, "seed": seed, "branch": args.branch_name,
            "manifest": file_hash(ckpt_dir / "manifest.json"),
            "weights": file_hash(ckpt_dir / "v8_scratchpad.safetensors"),
            "adaptive_gate": args.adaptive_gate, "gate_scale": args.gate_scale,
            "holdout": digest(holdout_rows), "math": digest(math_rows), "caps": [1024, 2048, 4096],
            "generation": "greedy-longcap-v1", "torch": str(torch.__version__),
            "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
            "source": {name: file_hash(source_dir / name) for name in source_names},
            "prompt_template": digest(tokenizer.chat_template),
            "render": file_hash(source_dir.parent / "data.py"),
        }
        receipt = seed_dir / f"rollouts-{args.branch_name}.json"
        check_cache(receipt, identity, outputs)
        if holdout_path.exists():
            holdout_res[seed] = read_rows(holdout_path)
        else:
            print(f"=== Evaluating {args.branch_name} (seed={seed}) on Holdout 100 ===", flush=True)
            holdout_res[seed] = evaluate_branch(
                model, tokenizer, holdout_rows, branch_name=args.branch_name, cap=1024, out_dir=seed_dir,
            )

        # 2. Math 400 at cap=1024
        if m1024_path.exists():
            m1024 = read_rows(m1024_path)
        else:
            print(f"=== Evaluating {args.branch_name} (seed={seed}) on Math 400 (cap=1024) ===", flush=True)
            m1024, _ = eval_split(
                model, tokenizer, math_rows, branch_name=f"{args.branch_name}-400", cap=1024, out_dir=seed_dir,
            )
        math_by_cap[1024][seed] = m1024

        # 3. Re-run only cap-hit problems at cap=4096 to derive exact cap=2048 and cap=4096
        if m2048_path.exists() and m4096_path.exists():
            math_by_cap[2048][seed] = read_rows(m2048_path)
            math_by_cap[4096][seed] = read_rows(m4096_path)
        else:
            cap_ids = [r["id"] for r in m1024 if r["stop_reason"] == "token_cap"]
            print(
                f"=== Re-running {len(cap_ids)} cap-hit Math 400 problems at cap=4096 (seed={seed}) ===",
                flush=True,
            )
            u2, u4 = {}, {}
            for cid in cap_ids:
                row = row_by_id[cid]
                clear_v8_cache(model)
                res = rollout(model, tokenizer, row, 4096, sampling=None, copies=1)[0]
                u2[cid] = derive_at_cap(row, res, tokenizer, 2048)
                u4[cid] = derive_at_cap(row, res, tokenizer, 4096)
            math_by_cap[2048][seed] = [u2.get(r["id"], r) for r in m1024]
            math_by_cap[4096][seed] = [u4.get(r["id"], r) for r in m1024]
            write_rows(m2048_path, math_by_cap[2048][seed])
            write_rows(m4096_path, math_by_cap[4096][seed])

        record = cache_record(identity, outputs)
        write_json(receipt, record)
        provenance[str(seed)] = {"receipt": str(receipt.relative_to(args.output)), "sha256": file_hash(receipt),
                                 "weights": identity["weights"]}
        gc.collect()
        torch.cuda.empty_cache()

    def _filter_fam(by_seed, fam):
        return {s: [r for r in rows if r["family"] == fam] for s, rows in by_seed.items()}

    b0_h_map = {s: b0_holdout for s in SEEDS}
    report = {
        "branch_name": args.branch_name,
        "adaptive_gate": args.adaptive_gate,
        "gate_scale": args.gate_scale,
        "seeds": list(SEEDS),
        "train": train_meta,
        "rollouts": provenance,
        "b0_references": references,
        "timing": "long-cap prefix derivation; truncated rows use estimated seconds",
        "holdout_100": {
            "b0": agg_multi_seed({42: b0_holdout}),
            args.branch_name: agg_multi_seed(holdout_res),
            "paired_vs_b0": multi_seed_paired(holdout_res, b0_h_map),
        },
        "math_400_by_cap": {},
    }

    for cap in (1024, 2048, 4096):
        b0_map = {s: b0_by_cap[cap] for s in SEEDS}
        v8b_map = math_by_cap[cap]
        report["math_400_by_cap"][str(cap)] = {
            "b0": agg_multi_seed({42: b0_by_cap[cap]}),
            args.branch_name: agg_multi_seed(v8b_map),
            "paired_vs_b0": multi_seed_paired(v8b_map, b0_map),
            "by_family": {
                fam: {
                    "b0": agg_multi_seed({42: [r for r in b0_by_cap[cap] if r["family"] == fam]}),
                    args.branch_name: agg_multi_seed(_filter_fam(v8b_map, fam)),
                    "paired_vs_b0": multi_seed_paired(_filter_fam(v8b_map, fam), _filter_fam(b0_map, fam)),
                }
                for fam in ("gsm8k", "svamp")
            },
        }

    write_json(args.output / "report.json", report)
    print(f"\n=== Phase v8b-3 3-Seed Confirmation Complete ({args.branch_name}) ===")
    h_b0 = report["holdout_100"]["b0"]
    h_v8 = report["holdout_100"][args.branch_name]
    print(
        f"  Holdout 100: b0={h_b0['accuracy']*100:5.2f}% | "
        f"{args.branch_name}={h_v8['accuracy']*100:5.2f}% (inv={h_v8['invalid_thinking']}, cap={h_v8['cap_hits']})"
    )
    for cap in ("1024", "2048", "4096"):
        sec = report["math_400_by_cap"][cap]
        b0s, v8s, p = sec["b0"], sec[args.branch_name], sec["paired_vs_b0"]
        tok_ratio = (b0s["tokens_per_correct"] / v8s["tokens_per_correct"]) if v8s["tokens_per_correct"] else 0.0
        p95_ratio = (b0s["p95_seconds"] / v8s["p95_seconds"]) if v8s["p95_seconds"] else 0.0
        print(
            f"  Math400 cap={cap}: b0={b0s['accuracy']*100:5.2f}% (tok/ok={b0s['tokens_per_correct']:5.1f}, p95={b0s['p95_seconds']:5.2f}s) | "
            f"{args.branch_name}={v8s['accuracy']*100:5.2f}% (tok/ok={v8s['tokens_per_correct']:5.1f} [{tok_ratio:.2f}x], "
            f"p95={v8s['p95_seconds']:5.2f}s [{p95_ratio:.2f}x], cap={v8s['cap_hits']}, inv={v8s['invalid_thinking']}) | "
            f"diff={p['acc_diff']*100:+5.2f}% CI=[{p['acc_ci95'][0]*100:+.2f}%, {p['acc_ci95'][1]*100:+.2f}%]"
        )


if __name__ == "__main__":
    main()
