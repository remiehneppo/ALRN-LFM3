"""Phase v8b-1 & v8b-2: Group-Conditional GRPO + Hard Word-Math Mix + WikiText Anchor KL.

Addresses the three root causes of the v8-static accuracy gap at cap=2048/4096:
  1. Group-Conditional Length Penalty:
     - Hard problems (mixed groups, 0 < correct < G): active_penalty = 0.0 (100% accuracy priority).
     - Easy problems (all-correct groups, correct == G, step > penalty_start): active_penalty = length_penalty
       (naturally gives std(rewards) > 0 from length variation, turning 4/4 groups into compression updates).
  2. Expanded GRPO training mix (224 groups = 128 original synthetic+BBH + 96 hard GSM8K from `grpo_train.jsonl`,
     verified 0 overlap with `gsm_test.jsonl` and `grpo_validation.jsonl`), trained at cap=1536.
  3. Lightweight WikiText Anchor KL (`--wiki-anchor-weight 0.05` every `--wiki-anchor-every 4` updates)
     to preserve WikiText-103 NLL ratio <= 1.05 even with v8 enabled by default.
  4. Optional `--adaptive-gate` (Phase v8b-2): prompt-conditioned per-head gate multiplier in (0, 2).
"""

import argparse
import gc
from pathlib import Path
import random
from statistics import median
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common import read_rows, write_json, write_rows
from .data import normalized
from .scoring import render_problem, rollout
from .v8_grpo import (
    MODEL_ID,
    REVISION,
    SAMPLING,
    build_splits,
    compute_reward,
    make_optimizer,
    sequence_logprobs,
)
from .v8_safety_eval import eval_wikitext_nll
from .v8_scratchpad import (
    V8_DEFAULT_LAYERS,
    attach_v8,
    bypass_v8,
    clear_v8_cache,
    detach_v8,
    save_v8,
    v8_gate_stats,
    v8_parameters,
    v8_prompt_context,
)
from .v8b_alpha_sweep import eval_dual_cap, summarize_records


def compute_group_rewards(results, *, step: int, penalty_start: int, length_penalty: float, cap: int):
    """Group-Conditional Length Penalty.

    - Mixed or all-wrong groups: zero length penalty (never penalize hard problems for thinking longer).
    - All-correct groups after `penalty_start`: apply `length_penalty` so shorter correct rollouts win.
    """
    all_correct = bool(results) and all(r["correct"] for r in results)
    active_penalty = length_penalty if (all_correct and step > penalty_start) else 0.0
    rewards = [compute_reward(r, penalty_weight=active_penalty, cap=cap) for r in results]
    return rewards, active_penalty, all_correct


def verify_disjoint_prompts(train_gsm_rows, forbidden_rows):
    """Raise ValueError if any normalized prompt in `train_gsm_rows` appears in `forbidden_rows`."""
    forbidden = {normalized(r["prompt"]) for r in forbidden_rows}
    for row in train_gsm_rows:
        if normalized(row["prompt"]) in forbidden:
            raise ValueError(f"Data leakage detected for {row.get('id')}")


@torch.inference_mode()
def select_hard_gsm_rows(
    model,
    tokenizer,
    data_dir: Path,
    *,
    count: int = 96,
    min_tokens: int = 300,
    screen_cap: int = 512,
    cache_path: Path | None = None,
):
    """Select `count` hard GSM8K train problems where b0 uses > `min_tokens` thinking tokens or fails."""
    gsm_train = read_rows(data_dir / "grpo_train.jsonl")
    gsm_test = read_rows(data_dir / "gsm_test.jsonl")
    gsm_dev = read_rows(data_dir / "grpo_validation.jsonl")
    verify_disjoint_prompts(gsm_train, gsm_test + gsm_dev)

    if cache_path is not None and cache_path.exists():
        cached = read_rows(cache_path)
        if len(cached) >= count:
            verify_disjoint_prompts(cached[:count], gsm_test + gsm_dev)
            print(f"Loaded {count} cached hard GSM8K train rows from {cache_path}", flush=True)
            return cached[:count]

    print(
        f"=== Screening grpo_train.jsonl for {count} hard GSM8K problems "
        f"(b0 thinking_tokens > {min_tokens} or incorrect, screen_cap={screen_cap}) ===",
        flush=True,
    )
    model.eval()
    selected = []
    t0 = time.perf_counter()
    with bypass_v8(model):
        for idx, row in enumerate(gsm_train, 1):
            res = rollout(model, tokenizer, row, screen_cap, sampling=None, copies=1)[0]
            if res["thinking_tokens"] > min_tokens or not res["correct"]:
                selected.append({
                    **row,
                    "eval_bucket": "train_gsm8k_hard",
                    "b0_screen_tokens": int(res["thinking_tokens"]),
                    "b0_screen_correct": bool(res["correct"]),
                })
            if idx % 32 == 0 or len(selected) >= count:
                print(
                    f"  [screen {idx:3d}/{len(gsm_train)}] found={len(selected):2d}/{count} "
                    f"t={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            if len(selected) >= count:
                break

    if len(selected) < count:
        # Backfill with remaining highest-token problems if threshold was too strict.
        seen_ids = {r["id"] for r in selected}
        for row in gsm_train:
            if row["id"] not in seen_ids:
                selected.append({**row, "eval_bucket": "train_gsm8k_hard"})
                if len(selected) >= count:
                    break

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        write_rows(cache_path, selected)
    return selected[:count]


def build_v8b_train_rows(
    data_dir: Path,
    hard_gsm_rows,
    *,
    seed: int,
    base_groups: int = 128,
    smoke: bool = False,
):
    """Interleave original v8 synthetic+BBH train rows with hard GSM8K rows deterministically."""
    base_train, holdout_eval = build_splits(data_dir, seed=42, train_groups=base_groups, smoke=smoke)
    combined = list(base_train) + list(hard_gsm_rows)
    random.Random(f"v8b-train-order:{seed}").shuffle(combined)
    return combined, holdout_eval


def anchor_kl_loss(model, token_ids: list[int]):
    """Compute exact forward KL(p_ref || p_pol) on continuation half [plen .. L-1] of a WikiText doc."""
    ids = torch.tensor([token_ids], dtype=torch.long, device=model.device)
    if ids.shape[1] < 4:
        return None
    plen = max(1, ids.shape[1] // 2)
    with torch.no_grad(), bypass_v8(model):
        ref_logits = model(input_ids=ids, use_cache=False).logits[:, plen - 1:-1, :].float()
    with v8_prompt_context(model, plen):
        pol_logits = model(input_ids=ids, use_cache=False).logits[:, plen - 1:-1, :].float()
    ref_logp = F.log_softmax(ref_logits, dim=-1)
    pol_logp = F.log_softmax(pol_logits, dim=-1)
    # Token-mean forward KL: sum_v p_ref(v) * (log p_ref(v) - log p_pol(v))
    kl = F.kl_div(pol_logp, ref_logp, log_target=True, reduction="sum") / float(ref_logits.shape[1])
    return kl


def train_v8b_branch(
    model,
    tokenizer,
    train_rows,
    anchor_rows,
    *,
    branch_name: str,
    num_slots: int = 8,
    num_loops: int = 0,
    rank: int = 32,
    adaptive_gate: bool = False,
    group_size: int = 4,
    cap: int = 1536,
    penalty_start: int = 64,
    length_penalty: float = 0.35,
    kl_beta: float = 0.02,
    wiki_anchor_weight: float = 0.05,
    wiki_anchor_every: int = 4,
    body_lr: float = 5e-4,
    gate_lr: float = 5e-3,
    seed: int = 42,
    out_dir: Path,
):
    torch.manual_seed(seed)
    branch_dir = out_dir / branch_name
    branch_dir.mkdir(parents=True, exist_ok=True)

    detach_v8(model)
    attach_v8(
        model,
        layers=V8_DEFAULT_LAYERS,
        num_slots=num_slots,
        num_loops=num_loops,
        rank=rank,
        adaptive_gate=adaptive_gate,
    )
    optimizer = make_optimizer(model, body_lr=body_lr, gate_lr=gate_lr, weight_decay=0.01)

    anchor_pool = list(anchor_rows)
    random.Random(f"v8b-anchor:{seed}").shuffle(anchor_pool)
    anchor_cursor = 0

    logs = []
    t_start = time.perf_counter()
    updates = 0
    mixed_groups = 0
    all_correct_updates = 0
    anchor_steps = 0

    for step, row in enumerate(train_rows, 1):
        prompt_text = render_problem(tokenizer, row)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
        prompt_len = int(prompt_ids.shape[1])

        model.eval()
        clear_v8_cache(model)
        results = rollout(model, tokenizer, row, cap, sampling=SAMPLING, copies=group_size, prompt=prompt_text)

        rewards, active_penalty, all_correct = compute_group_rewards(
            results,
            step=step,
            penalty_start=penalty_start,
            length_penalty=length_penalty,
            cap=cap,
        )
        r_arr = np.asarray(rewards, dtype=np.float64)
        r_mean, r_std = float(r_arr.mean()), float(r_arr.std())
        correct_cnt = sum(int(r["correct"]) for r in results)
        if 0 < correct_cnt < group_size:
            mixed_groups += 1

        step_log = {
            "step": step,
            "id": row["id"],
            "bucket": row.get("eval_bucket", row["family"]),
            "correct": correct_cnt,
            "group_size": group_size,
            "all_correct": all_correct,
            "active_penalty": active_penalty,
            "rewards": rewards,
            "mean_reward": r_mean,
            "std_reward": r_std,
            "thinking_tokens": [r["thinking_tokens"] for r in results],
            "invalid_thinking": sum(int(r["format_status"] == "invalid_thinking") for r in results),
            "cap_hits": sum(int(r["stop_reason"] == "token_cap") for r in results),
            "updated": False,
            "loss": 0.0,
            "kl": 0.0,
            "anchor_kl": 0.0,
            "grad_norm": 0.0,
            "elapsed_sec": time.perf_counter() - t_start,
        }

        if r_std >= 1e-6:
            advantages = [(r - r_mean) / (r_std + 1e-6) for r in rewards]
            optimizer.zero_grad(set_to_none=True)
            total_loss_val = 0.0
            total_kl_val = 0.0
            valid_rollouts = 0

            for res, adv in zip(results, advantages):
                comp_ids = res["completion_ids"]
                if not comp_ids:
                    continue
                comp_t = torch.tensor([comp_ids], dtype=torch.long, device=model.device)
                full_ids = torch.cat([prompt_ids, comp_t], dim=1)

                ref_lp = sequence_logprobs(model, full_ids, prompt_len, use_v8=False)
                pol_lp = sequence_logprobs(model, full_ids, prompt_len, use_v8=True)

                diff = (ref_lp - pol_lp).clamp(-20.0, 20.0)
                kl = (torch.exp(diff) - diff - 1.0).mean()
                pg_loss = -(adv * pol_lp.mean())
                loss = (pg_loss + kl_beta * kl) / float(group_size)
                loss.backward()

                total_loss_val += float(loss.detach().item())
                total_kl_val += float(kl.detach().item()) / float(group_size)
                valid_rollouts += 1

            if valid_rollouts > 0:
                if (
                    wiki_anchor_weight > 0.0
                    and wiki_anchor_every > 0
                    and anchor_pool
                    and ((updates + 1) % wiki_anchor_every == 0)
                ):
                    doc = anchor_pool[anchor_cursor % len(anchor_pool)]
                    anchor_cursor += 1
                    akl = anchor_kl_loss(model, doc["tokens"])
                    if akl is not None:
                        (wiki_anchor_weight * akl).backward()
                        step_log["anchor_kl"] = float(akl.detach().item())
                        anchor_steps += 1

                grad_norm = float(torch.nn.utils.clip_grad_norm_(v8_parameters(model).values(), 1.0).item())
                optimizer.step()
                updates += 1
                if all_correct:
                    all_correct_updates += 1
                step_log["updated"] = True
                step_log["loss"] = total_loss_val
                step_log["kl"] = total_kl_val
                step_log["grad_norm"] = grad_norm

        logs.append(step_log)
        if step % 16 == 0 or step == len(train_rows):
            recent = logs[-16:]
            acc_recent = sum(x["correct"] for x in recent) / (len(recent) * group_size)
            med_tok = median([t for x in recent for t in x["thinking_tokens"]])
            gstats = v8_gate_stats(model)
            g_mean = np.mean([v["readout_gate_abs_mean"] for v in gstats.values()]) if gstats else 0.0
            print(
                f"[{branch_name} {step:3d}/{len(train_rows)}] "
                f"upd={updates:3d} (4/4={all_correct_updates:3d}) mixed={mixed_groups:3d} "
                f"acc16={acc_recent*100:5.1f}% med_tok={med_tok:6.1f} "
                f"|gate|={g_mean:.4f} kl={step_log['kl']:.4f} akl={step_log['anchor_kl']:.4f} "
                f"t={step_log['elapsed_sec']:.1f}s",
                flush=True,
            )

    write_rows(branch_dir / "train.jsonl", logs)
    ckpt_dir = branch_dir / "checkpoint"
    save_v8(model, ckpt_dir, {
        "branch": branch_name,
        "seed": seed,
        "adaptive_gate": adaptive_gate,
        "train_groups": len(train_rows),
        "updates": updates,
        "all_correct_updates": all_correct_updates,
        "mixed_groups": mixed_groups,
        "anchor_steps": anchor_steps,
        "gate_stats": v8_gate_stats(model),
    })
    return ckpt_dir, {
        "branch": branch_name,
        "adaptive_gate": adaptive_gate,
        "train_groups": len(train_rows),
        "updates": updates,
        "all_correct_updates": all_correct_updates,
        "mixed_groups": mixed_groups,
        "anchor_steps": anchor_steps,
        "train_seconds": time.perf_counter() - t_start,
        "peak_vram_mib": float(torch.cuda.max_memory_allocated() / (1024 * 1024)),
        "gate_stats": v8_gate_stats(model),
    }


def main():
    parser = argparse.ArgumentParser(description="Phase v8b-1 / v8b-2: Group-Conditional GRPO")
    parser.add_argument("--data-dir", type=Path, default=Path("runs/latent-pilot-v6/data"))
    parser.add_argument("--hard-gsm-cache", type=Path, default=Path("runs/v8b-hard-gsm96.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--branch-name", type=str, default=None)
    parser.add_argument("--adaptive-gate", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-groups", type=int, default=128)
    parser.add_argument("--hard-gsm-count", type=int, default=96)
    parser.add_argument("--penalty-start", type=int, default=64)
    parser.add_argument("--length-penalty", type=float, default=0.35)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--wiki-anchor-weight", type=float, default=0.05)
    parser.add_argument("--wiki-anchor-every", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--cap", type=int, default=1536)
    parser.add_argument("--num-slots", type=int, default=8)
    parser.add_argument("--num-loops", type=int, default=0)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--body-lr", type=float, default=5e-4)
    parser.add_argument("--gate-lr", type=float, default=5e-3)
    parser.add_argument("--eval-dev", action="store_true", default=True)
    parser.add_argument("--no-eval-dev", dest="eval_dev", action="store_false")
    args = parser.parse_args()

    if args.branch_name is None:
        args.branch_name = "v8b-adaptive" if args.adaptive_gate else "v8b-static"

    if args.smoke:
        args.base_groups = 4
        args.hard_gsm_count = 2
        args.penalty_start = 2
        args.cap = 256

    args.output.mkdir(parents=True, exist_ok=True)
    anchor_train = read_rows(args.data_dir / "anchor_train.jsonl")
    anchor_val = read_rows(args.data_dir / "anchor_validation.jsonl")
    dev_rows = read_rows(args.data_dir / "grpo_validation.jsonl")
    if args.smoke:
        dev_rows = dev_rows[:4]
        anchor_val = anchor_val[:10]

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

    hard_gsm = select_hard_gsm_rows(
        model,
        tokenizer,
        args.data_dir,
        count=args.hard_gsm_count,
        cache_path=None if args.smoke else args.hard_gsm_cache,
    )
    train_rows, _ = build_v8b_train_rows(
        args.data_dir,
        hard_gsm,
        seed=args.seed,
        base_groups=args.base_groups,
        smoke=args.smoke,
    )
    write_rows(args.output / "train-split.jsonl", train_rows)

    torch.cuda.reset_peak_memory_stats()
    print(
        f"\n=== Training {args.branch_name} (seed={args.seed}, groups={len(train_rows)}, "
        f"cap={args.cap}, adaptive_gate={args.adaptive_gate}, wiki_w={args.wiki_anchor_weight}) ===",
        flush=True,
    )
    ckpt_dir, train_info = train_v8b_branch(
        model,
        tokenizer,
        train_rows,
        anchor_train,
        branch_name=args.branch_name,
        num_slots=args.num_slots,
        num_loops=args.num_loops,
        rank=args.rank,
        adaptive_gate=args.adaptive_gate,
        group_size=args.group_size,
        cap=args.cap,
        penalty_start=args.penalty_start,
        length_penalty=args.length_penalty,
        kl_beta=args.kl_beta,
        wiki_anchor_weight=args.wiki_anchor_weight,
        wiki_anchor_every=args.wiki_anchor_every,
        body_lr=args.body_lr,
        gate_lr=args.gate_lr,
        seed=args.seed,
        out_dir=args.output,
    )

    report = {
        "config": {
            "model": MODEL_ID,
            "revision": REVISION,
            "branch_name": args.branch_name,
            "adaptive_gate": args.adaptive_gate,
            "seed": args.seed,
            "train_groups": len(train_rows),
            "base_groups": args.base_groups,
            "hard_gsm_count": args.hard_gsm_count,
            "penalty_start": args.penalty_start,
            "length_penalty": args.length_penalty,
            "kl_beta": args.kl_beta,
            "wiki_anchor_weight": args.wiki_anchor_weight,
            "wiki_anchor_every": args.wiki_anchor_every,
            "group_size": args.group_size,
            "cap": args.cap,
            "num_slots": args.num_slots,
            "num_loops": args.num_loops,
            "rank": args.rank,
            "body_lr": args.body_lr,
            "gate_lr": args.gate_lr,
        },
        "checkpoint": str(ckpt_dir),
        "train": train_info,
    }

    if args.eval_dev:
        gc.collect()
        torch.cuda.empty_cache()
        print(f"\n=== Evaluating {args.branch_name} on grpo_validation ({len(dev_rows)} dev) ===", flush=True)
        r1024, r2048 = eval_dual_cap(model, tokenizer, dev_rows, label=args.branch_name, max_cap=2048, short_cap=1024)
        write_rows(args.output / f"dev-{args.branch_name}-cap1024.jsonl", r1024)
        write_rows(args.output / f"dev-{args.branch_name}-cap2048.jsonl", r2048)

        with bypass_v8(model):
            wt_b0 = eval_wikitext_nll(model, anchor_val, is_v8=False, prompt_mode="half")
        wt_v8 = eval_wikitext_nll(model, anchor_val, is_v8=True, prompt_mode="half")
        wt_v8["nll_ratio_vs_b0"] = wt_v8["nll"] / wt_b0["nll"]

        report["dev"] = {
            "cap1024": summarize_records(r1024),
            "cap2048": summarize_records(r2048),
        }
        report["wikitext_continuation"] = {
            "b0": wt_b0,
            args.branch_name: wt_v8,
        }
        s1, s2 = report["dev"]["cap1024"], report["dev"]["cap2048"]
        print(
            f"\n=== Dev Summary [{args.branch_name}] ===\n"
            f"  cap=1024: acc={s1['accuracy']*100:5.2f}% tok/ok={s1['tokens_per_correct']:.1f} "
            f"p95={s1['p95_seconds']:.2f}s cap={s1['cap_hits']} inv={s1['invalid_thinking']}\n"
            f"  cap=2048: acc={s2['accuracy']*100:5.2f}% tok/ok={s2['tokens_per_correct']:.1f} "
            f"p95={s2['p95_seconds']:.2f}s cap={s2['cap_hits']} inv={s2['invalid_thinking']}\n"
            f"  WT_NLL(cont): {wt_v8['nll']:.4f} (ratio={wt_v8['nll_ratio_vs_b0']:.4f})",
            flush=True,
        )

    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
