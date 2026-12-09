from fractions import Fraction
import re
import time

import numpy as np
import torch
from transformers import GenerationConfig

from ..data import render

GRADER_VERSION = "v8-numeric-choice-v2"
NUMERIC_FAMILIES = frozenset({"gsm8k", "svamp", "gsm1k", "gsm_symbolic"})
CHOICE_FAMILIES = frozenset({"mmlu_pro"})
FINAL_ANSWER_FAMILIES = frozenset({"gsm8k", "svamp", "gsm1k", "gsm_symbolic", "bbh"})

_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}")
_UNIT_REJECT_WORDS = frozenset({"or", "and", "to", "vs", "versus"})


def number(text):
    text = text.strip()
    match = _BOXED.fullmatch(text)
    if match:
        text = match[1].strip()
    text = re.sub(r"^(?:\\\$|[$€£])\s*", "", text)
    text = re.sub(r"\s*(?:\\%|%)\s*$", "", text).strip()
    match = re.fullmatch(r"([+-]?)\\(?:d?frac)\{([^{}]+)\}\{([^{}]+)\}", text)
    polarity = 1
    if match:
        sign, numerator, denominator = match.groups()
        polarity = -1 if sign == "-" else 1
        numerator = re.sub(r"^(?:\\\$|[$€£])\s*", "", numerator.strip())
        denominator = re.sub(r"\s*(?:\\%|%)\s*$", "", denominator.strip())
        text = f"{numerator}/{denominator}"
    match = re.fullmatch(rf"({_NUMBER})(?:\s*/\s*({_NUMBER}))?", text)
    if match:
        try:
            numerator, denominator = match.groups()
            return str(polarity * Fraction(numerator.replace(",", "")) /
                       (Fraction(denominator.replace(",", "")) if denominator else 1))
        except (ValueError, ZeroDivisionError):
            pass
    return None


def final_number(answer):
    boxed = list(_BOXED.finditer(answer))
    if len(boxed) > 1:
        return None
    if len(boxed) == 1:
        if re.search(r"\d", answer[boxed[0].end():]):
            return None
        return number(boxed[0].group(1))
    parsed = number(answer)
    if parsed is not None:
        return parsed
    unit_match = re.fullmatch(
        rf"((?:\\\$|[$€£])?\s*{_NUMBER}(?:\s*/\s*{_NUMBER})?(?:\s*(?:\\%|%))?)\s+([A-Za-z][A-Za-z\s\-]{{0,30}})",
        answer.strip(),
    )
    if unit_match:
        num_part, unit_part = unit_match.groups()
        words = unit_part.lower().split()
        if 1 <= len(words) <= 4 and not any(word in _UNIT_REJECT_WORDS for word in words):
            return number(num_part)
    return None


def final_choice(answer: str, valid_letters: str = "ABCDEFGHIJ") -> str | None:
    """Extract a single unambiguous multiple-choice letter (A-J) from a model completion."""
    if not answer or not isinstance(answer, str):
        return None
    allowed = set(valid_letters.upper())

    def _match_letter(text: str) -> str | None:
        s = text.strip().rstrip(".").strip()
        m = re.fullmatch(
            r"(?:(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\s*:?\s*)?(?:option\s+)?\(?([A-Za-z])\)?",
            s,
            flags=re.I,
        )
        if m:
            ch = m.group(1).upper()
            return ch if ch in allowed else None
        return None

    boxed = list(_BOXED.finditer(answer))
    if len(boxed) > 1:
        return None
    if len(boxed) == 1:
        trailing = answer[boxed[0].end():].strip().rstrip(".").strip()
        if trailing and re.search(r"[A-Za-z0-9]", trailing):
            return None
        return _match_letter(boxed[0].group(1))

    direct = _match_letter(answer)
    if direct is not None:
        return direct

    cleaned = answer.strip()
    m_prefix = re.match(r"^(?:\(([A-Za-z])\)|([A-Za-z])\.)(?:\s+\S.*)?$", cleaned, flags=re.S)
    if m_prefix:
        ch = (m_prefix.group(1) or m_prefix.group(2)).upper()
        if ch in allowed:
            other_markers = {x.upper() for x in re.findall(r"\(([A-Za-z])\)", cleaned)}
            if len(other_markers - {ch}) == 0:
                return ch
    return None


def verify_completion(tokenizer, ids, row, cap):
    closing = tokenizer.convert_tokens_to_ids("</think>")
    eos = bool(ids) and ids[-1] == tokenizer.eos_token_id
    reason = "eos" if eos else "token_cap" if len(ids) >= cap else "missing_eos"
    thinking = ids.index(closing) if closing in ids else len(ids) - int(eos)
    result = dict(correct=False, answer=None, thinking_tokens=thinking, output_tokens=len(ids),
                  completed=reason == "eos", stop_reason=reason, format_status=reason)
    if reason != "eos":
        return result
    if ids.count(closing) != 1 or tokenizer.convert_tokens_to_ids("<think>") in ids:
        return {**result, "format_status": "invalid_thinking"}
    answer = tokenizer.decode(ids[thinking + 1:-1], skip_special_tokens=False).strip()
    answer = re.sub(r"^(?:the (?:final )?answer is\s*:?|####)\s*", "", answer, flags=re.I)
    answer = answer.removesuffix(".").strip()
    if row["family"] in NUMERIC_FAMILIES:
        parsed = final_number(answer)
        expected = number(row["answer"])
        if expected is None:
            raise ValueError(f"Invalid numeric target: {row['id']}")
    elif row["family"] in CHOICE_FAMILIES:
        parsed = final_choice(answer)
        expected = row["answer"].strip().upper()
        if len(expected) != 1 or expected not in "ABCDEFGHIJ":
            raise ValueError(f"Invalid choice target: {row['id']}")
    else:
        parsed = answer or None
        expected = row["answer"]
    return {**result, "answer": parsed, "correct": parsed == expected,
            "format_status": "ok" if parsed is not None else "invalid_answer"}


def reward(result, penalty):
    return (1 - penalty * min(result["thinking_tokens"], 1024) / 1024) if result["correct"] else 0.0


def render_problem(tokenizer, row):
    prompt = row["prompt"]
    if row["family"] in CHOICE_FAMILIES:
        prompt += "\nAfter thinking, give only the final option letter (A-J)."
    elif row["family"] in FINAL_ANSWER_FAMILIES:
        prompt += "\nAfter thinking, give only the final answer."
    return render(tokenizer, prompt)


@torch.inference_mode()
def rollout(model, tokenizer, row, cap, *, sampling=None, copies=1, prompt=None, deadline=None):
    inputs = tokenizer(prompt if prompt is not None else render_problem(tokenizer, row),
                       add_special_tokens=False, return_tensors="pt").to(model.device)
    settings = GenerationConfig(max_new_tokens=cap, do_sample=sampling is not None, num_return_sequences=copies,
                                **(sampling or {}),
                                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                                use_cache=True, disable_compile=True)
    from transformers import MaxTimeCriteria, StoppingCriteriaList
    stopping = StoppingCriteriaList()
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("GPU budget reached")
        stopping.append(MaxTimeCriteria(remaining))
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = model.generate(**inputs, generation_config=settings, stopping_criteria=stopping)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("GPU budget reached during generation")
    results = []
    for output in outputs[:, inputs.input_ids.shape[1]:].tolist():
        if tokenizer.eos_token_id in output:
            output = output[:output.index(tokenizer.eos_token_id) + 1]
        results.append({**verify_completion(tokenizer, output, row, cap), "seconds": elapsed,
                        "completion_ids": output})
    return results


def paired(left, right, field, draws, seed):
    case_ids = sorted({case_id for _, case_id in left})
    if left.keys() != right.keys() or not case_ids:
        raise ValueError("Missing matched cases")
    seeds = {seed for seed, _ in left}
    if len(left) != len(seeds) * len(case_ids):
        raise ValueError("Unbalanced paired seeds")
    rng = np.random.default_rng(seed)
    strata = {}
    for case_id in case_ids:
        row = left[min(seeds), case_id]
        stratum = row["family"], row.get("depth")
        delta = np.mean([int(left[s, case_id][field]) - int(right[s, case_id][field]) for s in seeds])
        strata.setdefault(stratum, []).append(delta)
    samples = np.zeros(draws)
    for values in strata.values():
        values = np.asarray(values)
        samples += values[rng.integers(len(values), size=(draws, len(values)))].sum(axis=1) / len(case_ids)
    per_seed = {str(s): sum(int(left[s, i][field]) - int(right[s, i][field]) for i in case_ids) / len(case_ids)
                for s in sorted(seeds)}
    return {"difference": float(sum(map(sum, strata.values())) / len(case_ids)),
            "ci95": np.quantile(samples, [0.025, 0.975]).tolist(), "cases": len(case_ids),
            "per_seed_difference": per_seed, "ci_unit": "prompt conditional on trained seeds"}
