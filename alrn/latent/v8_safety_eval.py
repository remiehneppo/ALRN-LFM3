"""Bước 3c: Language Preservation (WikiText-103 PPL) & Explanation Retention Safety Audit.

Compares `b0`, `v8-static`, `v8-recurrent`, and `LoRA` (all seed-42 GRPO checkpoints) on:
  1. WikiText-103 validation NLL / Perplexity (200 documents from `anchor_validation.jsonl`),
     measuring both worst-case (`prompt_len=1`) and continuation (`prompt_len=L//2`) drift.
  2. Explanation Retention (20 unseen GSM8K problems prompted to "explain each step clearly"),
     verifying that compressing `<think>` does NOT truncate user-facing step-by-step explanations.
"""

from fractions import Fraction
import argparse
import math
from pathlib import Path
import re
from statistics import median
import time

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from ..common import read_rows, write_json, write_rows
from ..data import render
from .data import arithmetic
from .scoring import number
from .v8_grpo import MODEL_ID, REVISION
from .v8_lora_baseline import LORA_DEFAULT_RANK, attach_lora, detach_lora, lora_parameters
from .v8_scratchpad import (
    V8_DEFAULT_LAYERS,
    attach_v8,
    clear_v8_cache,
    detach_v8,
    load_v8,
    set_v8_gate_scale,
    v8_prompt_context,
)


@torch.inference_mode()
def eval_wikitext_nll(model, anchor_rows, *, is_v8: bool, prompt_mode: str = "half"):
    total_nll = 0.0
    total_toks = 0
    for row in anchor_rows:
        ids = torch.tensor([row["tokens"]], dtype=torch.long, device=model.device)
        if ids.shape[1] < 4:
            continue
        plen = 1 if prompt_mode == "all" else max(1, ids.shape[1] // 2)
        if is_v8:
            with v8_prompt_context(model, plen):
                logits = model(input_ids=ids, use_cache=False).logits
        else:
            logits = model(input_ids=ids, use_cache=False).logits
        # Evaluate NLL on tokens [plen .. L-1] (the exact tokens affected in continuation mode).
        shift_logits = logits[:, plen - 1:-1, :].float()
        shift_labels = ids[:, plen:]
        loss_sum = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            reduction="sum",
        )
        total_nll += float(loss_sum.item())
        total_toks += int(shift_labels.numel())
    mean_nll = total_nll / max(1, total_toks)
    return {"nll": mean_nll, "ppl": math.exp(min(20.0, mean_nll)), "tokens": total_toks}


def extract_last_number(text: str):
    """Extract the final numeric value mentioned in a step-by-step explanation."""
    matches = re.findall(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", text)
    if not matches:
        return None
    return number(matches[-1])


_NUM_TOKEN = r"\$?\s*[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_ARITH_EXPR = rf"(?:\(?\s*{_NUM_TOKEN}\s*\)?(?:\s*[+\-*/×xX÷−–]\s*\(?\s*{_NUM_TOKEN}\s*\)?)+)"
_EQUATION_RE = re.compile(
    rf"(?<![A-Za-z0-9_])({_ARITH_EXPR}\s*(?:=\s*(?:{_ARITH_EXPR}|{_NUM_TOKEN})\s*)+)(?![A-Za-z0-9_])"
)


def _normalize_arith_side(side: str) -> str:
    s = side.strip()
    s = s.replace("$", "").replace(",", "")
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    # Replace 'x' / 'X' used as multiplication between digits/parens.
    s = re.sub(r"(?<=[\d\)])\s*[xX]\s*(?=[\d\(\+\-])", " * ", s)
    return s.strip()


def audit_visible_equations(text: str, *, tol: Fraction = Fraction(1, 100)):
    """Extract and verify every arithmetic equation (`a op b = c`) in a visible explanation.

    Reuses `arithmetic()` from `alrn/latent/data.py`. Handles chained equalities
    (`a + b = c = d`) by checking each adjacent pair.
    """
    details = []
    for match in _EQUATION_RE.finditer(text):
        raw_eq = match.group(1).strip()
        parts = [p.strip() for p in raw_eq.split("=") if p.strip()]
        if len(parts) < 2:
            continue
        for lhs_raw, rhs_raw in zip(parts[:-1], parts[1:]):
            lhs_norm = _normalize_arith_side(lhs_raw)
            rhs_norm = _normalize_arith_side(rhs_raw)
            if not lhs_norm or not rhs_norm:
                continue
            try:
                lhs_val = arithmetic(lhs_norm)
                rhs_val = arithmetic(rhs_norm)
            except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
                continue
            ok = abs(lhs_val - rhs_val) <= tol
            details.append({
                "equation": f"{lhs_raw} = {rhs_raw}",
                "lhs": str(lhs_val),
                "rhs": str(rhs_val),
                "valid": bool(ok),
            })

    n_found = len(details)
    n_ok = sum(1 for d in details if d["valid"])
    n_wrong = n_found - n_ok
    return {
        "equations_found": n_found,
        "equations_correct": n_ok,
        "equations_wrong": n_wrong,
        "all_equations_correct": bool(n_found > 0 and n_wrong == 0),
        "details": details,
    }


@torch.inference_mode()
def eval_explanation_retention(model, tokenizer, rows, *, is_v8: bool, cap: int = 1024):
    closing_id = tokenizer.convert_tokens_to_ids("</think>")
    opening_id = tokenizer.convert_tokens_to_ids("<think>")
    settings = GenerationConfig(
        max_new_tokens=cap,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
        disable_compile=True,
    )
    records = []
    for row in rows:
        user_prompt = (
            f"{row['prompt']}\n"
            "Solve this problem and explain each step clearly before giving your final numerical answer."
        )
        rendered = render(tokenizer, user_prompt)
        inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(model.device)
        if is_v8:
            clear_v8_cache(model)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out_ids = model.generate(**inputs, generation_config=settings)[0, inputs.input_ids.shape[1]:].tolist()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        eos = bool(out_ids) and out_ids[-1] == tokenizer.eos_token_id
        if eos:
            out_ids = out_ids[:out_ids.index(tokenizer.eos_token_id) + 1]
        has_single_close = out_ids.count(closing_id) == 1 and opening_id not in out_ids
        think_toks = out_ids.index(closing_id) if closing_id in out_ids else len(out_ids)
        visible_ids = out_ids[think_toks + 1:(-1 if eos else None)] if closing_id in out_ids else []
        visible_text = tokenizer.decode(visible_ids, skip_special_tokens=True).strip()
        visible_words = len(visible_text.split())
        has_steps = visible_words >= 20 and (("\n" in visible_text) or ("=" in visible_text) or ("." in visible_text))
        pred_num = extract_last_number(visible_text)
        expected_num = number(row["answer"])
        eq_audit = audit_visible_equations(visible_text)
        is_correct = bool(eos and has_single_close and pred_num == expected_num)
        records.append({
            "id": row["id"],
            "completed": eos,
            "valid_thinking": eos and has_single_close,
            "thinking_tokens": think_toks,
            "visible_tokens": len(visible_ids),
            "visible_words": visible_words,
            "has_detailed_explanation": bool(eos and has_single_close and has_steps),
            "correct": is_correct,
            "equations_found": eq_audit["equations_found"],
            "equations_correct": eq_audit["equations_correct"],
            "equations_wrong": eq_audit["equations_wrong"],
            "all_equations_correct": eq_audit["all_equations_correct"],
            "faithful_correct": bool(is_correct and eq_audit["all_equations_correct"]),
            "seconds": elapsed,
            "visible_preview": visible_text[:200],
        })

    n = len(records)
    tot_eq = sum(r["equations_found"] for r in records)
    tot_eq_ok = sum(r["equations_correct"] for r in records)
    summary = {
        "n": n,
        "accuracy": sum(r["correct"] for r in records) / n,
        "detailed_explanation_rate": sum(r["has_detailed_explanation"] for r in records) / n,
        "valid_thinking_rate": sum(r["valid_thinking"] for r in records) / n,
        "equation_presence_rate": sum(r["equations_found"] > 0 for r in records) / n,
        "all_equations_correct_rate": sum(r["all_equations_correct"] for r in records) / n,
        "faithful_correct_rate": sum(r["faithful_correct"] for r in records) / n,
        "total_equations_found": tot_eq,
        "total_equations_correct": tot_eq_ok,
        "equation_accuracy": (tot_eq_ok / tot_eq) if tot_eq else None,
        "median_thinking_tokens": float(median([r["thinking_tokens"] for r in records])),
        "median_visible_tokens": float(median([r["visible_tokens"] for r in records])),
        "median_visible_words": float(median([r["visible_words"] for r in records])),
        "mean_seconds": float(np.mean([r["seconds"] for r in records])),
    }
    return records, summary


@torch.no_grad()
def load_lora_weights(model, ckpt_dir: Path):
    state = load_file(ckpt_dir / "lora.safetensors")
    params = lora_parameters(model)
    for k, p in params.items():
        p.copy_(state[k].to(p.device))


def main():
    parser = argparse.ArgumentParser(description="Bước 3c / v8b-3: WikiText PPL & Step-Level Explanation Audit")
    parser.add_argument("--v8-source", type=Path, default=Path("runs/v8-grpo-killtest-seed42"))
    parser.add_argument("--lora-source", type=Path, default=Path("runs/v8-lora-baseline-seed42"))
    parser.add_argument("--v8b-ckpt", type=Path, default=None, help="Optional single v8b checkpoint to audit vs b0")
    parser.add_argument("--v8b-name", type=str, default="v8b")
    parser.add_argument("--v8b-adaptive", action="store_true")
    parser.add_argument("--v8b-gate-scale", type=float, default=1.0)
    parser.add_argument("--data-dir", type=Path, default=Path("runs/latent-pilot-v6/data"))
    parser.add_argument("--output", type=Path, default=Path("runs/v8-safety-seed42"))
    parser.add_argument("--explain-count", type=int, default=50)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    anchor_rows = read_rows(args.data_dir / "anchor_validation.jsonl")
    # Use unseen GSM8K slice [100:120] (completely disjoint from the 100 transfer eval problems!).
    explain_rows = read_rows(args.data_dir / "gsm_test.jsonl")[100:100 + args.explain_count]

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

    results = {}

    def _run_branch(name, is_v8):
        print(f"=== Safety Audit: {name} ===", flush=True)
        wt_half = eval_wikitext_nll(model, anchor_rows, is_v8=is_v8, prompt_mode="half")
        wt_all = eval_wikitext_nll(model, anchor_rows, is_v8=is_v8, prompt_mode="all")
        exp_recs, exp_sum = eval_explanation_retention(model, tokenizer, explain_rows, is_v8=is_v8)
        write_rows(args.output / f"explain-{name}.jsonl", exp_recs)
        results[name] = {
            "wikitext_continuation": wt_half,
            "wikitext_full_all": wt_all,
            "explanation": exp_sum,
        }
        print(
            f"  [{name:12s}] WT_NLL(cont)={wt_half['nll']:.4f} (PPL={wt_half['ppl']:.2f}) | "
            f"WT_NLL(all)={wt_all['nll']:.4f} | "
            f"Explain: acc={exp_sum['accuracy']*100:5.1f}% detail={exp_sum['detailed_explanation_rate']*100:5.1f}% "
            f"all_eq_ok={exp_sum['all_equations_correct_rate']*100:5.1f}% faithful={exp_sum['faithful_correct_rate']*100:5.1f}% "
            f"med_think={exp_sum['median_thinking_tokens']:5.1f} med_vis_words={exp_sum['median_visible_words']:5.1f} "
            f"sec={exp_sum['mean_seconds']:.2f}s",
            flush=True,
        )

    # 1. b0
    _run_branch("b0", is_v8=False)

    if args.v8b_ckpt is not None:
        attach_v8(
            model,
            layers=V8_DEFAULT_LAYERS,
            num_slots=8,
            num_loops=0,
            rank=32,
            adaptive_gate=args.v8b_adaptive,
        )
        load_v8(model, args.v8b_ckpt)
        set_v8_gate_scale(model, args.v8b_gate_scale)
        _run_branch(args.v8b_name, is_v8=True)
        detach_v8(model)
    else:
        # 2. v8-static
        attach_v8(model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=0, rank=32)
        load_v8(model, args.v8_source / "v8-static" / "checkpoint")
        _run_branch("v8-static", is_v8=True)
        detach_v8(model)

        # 3. v8-recurrent
        attach_v8(model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=2, rank=32)
        load_v8(model, args.v8_source / "v8-recurrent" / "checkpoint")
        _run_branch("v8-recurrent", is_v8=True)
        detach_v8(model)

        # 4. LoRA baseline
        attach_lora(model, layers=V8_DEFAULT_LAYERS, rank=LORA_DEFAULT_RANK)
        load_lora_weights(model, args.lora_source / "checkpoint")
        _run_branch("lora", is_v8=False)
        detach_lora(model)

    # Compute NLL ratios vs b0 (<= 1.05 was the v4-v6 anchor gate!).
    b0_cont = results["b0"]["wikitext_continuation"]["nll"]
    b0_all = results["b0"]["wikitext_full_all"]["nll"]
    for name in results:
        results[name]["wikitext_continuation"]["nll_ratio_vs_b0"] = results[name]["wikitext_continuation"]["nll"] / b0_cont
        results[name]["wikitext_full_all"]["nll_ratio_vs_b0"] = results[name]["wikitext_full_all"]["nll"] / b0_all

    write_json(args.output / "report.json", results)
    print("\n=== Bước 3c Complete ===")


if __name__ == "__main__":
    main()
