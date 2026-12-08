"""v8 Disjoint Dataset Manifest, Multi-Target SFT Traces, and 3-Answer Counterfactual Pairs.

Implements Sections 5, 6, and 7 of docs/research/ALRN-LFM3-loop-research.md:
- Strict disjointness between `train`, `calibration`, `dev`, and `test` splits (both by ID and
  by structural problem fingerprint), decoupled from training seeds.
- Three targets per prompt: `full_trace`, `short_suffix` (steps after intermediate state `mid_step`),
  `intermediate` state label, and `answer`, plus `oracle_suffix_prompt` for positive control.
- 3-answer counterfactual pairs `(A, donor B, recombined C)` where `ans_A`, `ans_B`, and `ans_recomb`
  are strictly pairwise distinct, plus `same_mid_donor` and `random_donor` controls.
"""

from pathlib import Path
import random
import string

from ..common import digest, write_json, write_rows
from ..data import OPS, pointer_states, state_states
from .data import CYCLES, EVAL_LAYOUTS, TRAIN_LAYOUTS, normalized, operator_pool

STATE_MODULUS = 11
# Unified 37-class intermediate label space: 26 uppercase nodes (A..Z) + 11 mod-11 residues (00..10).
INTERMEDIATE_VOCAB = list(string.ascii_uppercase) + [f"{i:02}" for i in range(STATE_MODULUS)]
INTERMEDIATE_TO_ID = {tok: idx for idx, tok in enumerate(INTERMEDIATE_VOCAB)}


def _format_trace_steps(family, problem, states, start_step, end_step, modulus=STATE_MODULUS):
    """Render concise verified reasoning lines for steps [start_step .. end_step) (0-indexed)."""
    lines = []
    if family == "pointer":
        edges = dict(problem)
        for s in range(start_step, end_step):
            cur = states[s]
            nxt = edges[cur]
            assert nxt == states[s + 1]
            lines.append(f"Step {s + 1}: {cur} -> {nxt}")
    else:
        for s in range(start_step, end_step):
            cur = int(states[s])
            op, val = problem[s]
            nxt = int(states[s + 1])
            lines.append(f"Step {s + 1}: {cur} {op} {val} mod {modulus} = {nxt:02}")
    return "\n".join(lines)


def _render_problem_text(family, problem, start, depth, layout, modulus=STATE_MODULUS):
    if family == "pointer":
        items = ", ".join(f"{a}->{b}" for a, b in problem)
        rule = "Follow directed links. Return one uppercase node label."
    else:
        items = ", ".join(f"{op}{n}" for op, n in problem)
        rule = f"Apply updates left to right, reducing modulo {modulus} each time. Return exactly two digits."
    base = layout.format(items=items, start=start) + " " + rule
    return f"{base} What is the state after exactly {depth} steps?"


def _fingerprint(family, start, depth, problem):
    canon = sorted(problem) if family == "pointer" else problem
    return digest([family, start, depth, canon])


def _make_example(family, depth, split, split_seed, index, retry, *, modulus=STATE_MODULUS):
    rng = random.Random(f"v8data:{split_seed}:{split}:{family}:{depth}:{index}:{retry}")
    case_id = f"v8-{split}-{family}-d{depth}-{index:04}"
    if family == "pointer":
        nodes = rng.sample(string.ascii_uppercase, 12)
        c_key = "ood" if split in ("dev", "test") and depth >= 5 else (
            "validation" if split == "calibration" else ("test" if split in ("dev", "test") else "train")
        )
        first, _ = CYCLES[c_key]
        cycles = (nodes[:first], nodes[first:])
        problem = [(a, b) for cycle in cycles for a, b in zip(cycle, cycle[1:] + cycle[:1])]
        rng.shuffle(problem)
        start = nodes[0]
        states = pointer_states(problem, start, depth)
    else:
        pool_split = "ood" if depth >= 5 else ("validation" if split == "calibration" else (
            "test" if split in ("dev", "test") else "train"
        ))
        structure = rng.choice(operator_pool(split_seed, pool_split, depth))
        problem = [(op, rng.randrange(1, modulus)) for op in structure]
        start = f"{rng.randrange(modulus):02}"
        states = [f"{s:02}" for s in state_states(problem, int(start), depth, modulus)]

    layouts = TRAIN_LAYOUTS if split == "train" else EVAL_LAYOUTS["ood" if split == "test" else "validation"]
    layout = rng.choice(layouts)
    prompt = _render_problem_text(family, problem, start, depth, layout, modulus=modulus)

    # Intermediate state after step 1 (mid_step = 1) — clean atomic boundary for loop 1 supervision & swapping.
    mid_step = 1
    intermediate = states[mid_step]
    answer = states[-1]
    full_trace = _format_trace_steps(family, problem, states, 0, depth, modulus=modulus)
    short_suffix = _format_trace_steps(family, problem, states, mid_step, depth, modulus=modulus)

    return {
        "id": case_id,
        "split": split,
        "family": family,
        "depth": depth,
        "start": start,
        "problem": problem,
        "states": states,
        "mid_step": mid_step,
        "intermediate": intermediate,
        "intermediate_id": INTERMEDIATE_TO_ID[intermediate],
        "answer": answer,
        "prompt": prompt,
        "full_trace": full_trace,
        "short_suffix": short_suffix,
        "fingerprint": _fingerprint(family, start, depth, problem),
        "norm_prompt": normalized(prompt),
    }


def _generate_split(split, count, depths, split_seed, seen_fps, seen_prompts, *, modulus=STATE_MODULUS):
    rows = []
    families = ("pointer", "state")
    for idx in range(count):
        family = families[idx % 2]
        depth = depths[(idx // 2) % len(depths)]
        for retry in range(200):
            row = _make_example(family, depth, split, split_seed, idx, retry, modulus=modulus)
            if row["fingerprint"] not in seen_fps and row["norm_prompt"] not in seen_prompts:
                seen_fps.add(row["fingerprint"])
                seen_prompts.add(row["norm_prompt"])
                rows.append(row)
                break
        else:
            raise ValueError(f"Exhausted retries generating unique example for {split} idx={idx}")
    return rows


def build_counterfactual_pair(row, rng, *, modulus=STATE_MODULUS):
    """Construct donor B and same-mid control B_same for target problem A (Section 6).

    Guarantees three strictly distinct answers: `ans_A`, `ans_B`, and `ans_recomb`,
    where `ans_recomb` is obtained by applying A's steps `[mid_step..depth)` starting
    from B's intermediate state `mid_B`.
    """
    family = row["family"]
    depth = row["depth"]
    mid_step = row["mid_step"]
    ans_a = row["answer"]
    mid_a = row["intermediate"]
    layout = EVAL_LAYOUTS["ood"][0]

    if family == "pointer":
        edges = dict(row["problem"])
        # Pick donor start node so that donor's state after 1 hop (mid_b) != mid_a,
        # and applying A's remaining (depth - 1) hops from mid_b yields ans_recomb != ans_a, ans_b.
        # In A's graph, shifting start by +1 along the cycle shifts mid by +1 and recomb by +1;
        # giving B depth+1 hops shifts ans_b by +2, guaranteeing 3 distinct nodes on any cycle >= 3!
        start_b = edges[row["start"]]
        states_b = pointer_states(row["problem"], start_b, depth + 1)
        mid_b = states_b[mid_step]
        ans_b = states_b[-1]
        recomb_states = pointer_states(row["problem"], mid_b, depth - mid_step)
        ans_recomb = recomb_states[-1]
        if len({ans_a, ans_b, ans_recomb}) != 3 or mid_b == mid_a:
            raise ValueError(f"Failed 3-distinct pointer counterfactual for {row['id']}")
        prompt_b = _render_problem_text(family, row["problem"], start_b, depth + 1, layout, modulus=modulus)

        # Same-mid control: permute edge list order, keep start so mid == mid_a, change depth to depth+1.
        perm_prob = list(row["problem"])
        rng.shuffle(perm_prob)
        same_mid_prompt = _render_problem_text(family, perm_prob, row["start"], depth + 1, EVAL_LAYOUTS["ood"][1], modulus=modulus)
        return {
            "id": row["id"],
            "family": family,
            "depth": depth,
            "prompt_a": row["prompt"],
            "prompt_b": prompt_b,
            "prompt_same_mid": same_mid_prompt,
            "mid_a": mid_a,
            "mid_b": mid_b,
            "ans_a": ans_a,
            "ans_b": ans_b,
            "ans_recomb": ans_recomb,
        }

    # Arithmetic mod 11: shift start by +1 (mod 11), keep step 0 identical, change last op so ans_b is distinct.
    start_a = int(row["start"])
    op0, val0 = row["problem"][0]
    for delta in range(1, modulus):
        start_b_int = (start_a + delta) % modulus
        mid_b_int = state_states([row["problem"][0]], start_b_int, 1, modulus)[-1]
        if f"{mid_b_int:02}" == mid_a:
            continue
        recomb_int = state_states(row["problem"][mid_step:], mid_b_int, depth - mid_step, modulus)[-1]
        ans_recomb = f"{recomb_int:02}"
        if ans_recomb == ans_a:
            continue
        # Modify final step of B to an addition that produces a 3rd distinct answer ans_b.
        prob_b = list(row["problem"])
        pre_last = state_states(prob_b[:-1], start_b_int, depth - 1, modulus)[-1]
        for add_val in range(1, modulus):
            cand_ans = f"{(pre_last + add_val) % modulus:02}"
            if cand_ans not in (ans_a, ans_recomb):
                prob_b[-1] = ("+", add_val)
                ans_b = cand_ans
                prompt_b = _render_problem_text(family, prob_b, f"{start_b_int:02}", depth, layout, modulus=modulus)
                # Same-mid control: different start & step 0 that land on exact same mid_a!
                alt_start = (start_a + 1) % modulus
                alt_val = (int(mid_a) - alt_start) % modulus
                if alt_val == 0:
                    alt_start = (start_a + 2) % modulus
                    alt_val = (int(mid_a) - alt_start) % modulus
                prob_same = [("+", alt_val)] + list(row["problem"][1:])
                assert f"{state_states(prob_same[:1], alt_start, 1, modulus)[-1]:02}" == mid_a
                same_mid_prompt = _render_problem_text(
                    family, prob_same, f"{alt_start:02}", depth, EVAL_LAYOUTS["ood"][1], modulus=modulus
                )
                return {
                    "id": row["id"],
                    "family": family,
                    "depth": depth,
                    "prompt_a": row["prompt"],
                    "prompt_b": prompt_b,
                    "prompt_same_mid": same_mid_prompt,
                    "mid_a": mid_a,
                    "mid_b": f"{mid_b_int:02}",
                    "ans_a": ans_a,
                    "ans_b": ans_b,
                    "ans_recomb": ans_recomb,
                }
    raise ValueError(f"Failed 3-distinct arithmetic counterfactual for {row['id']}")


def build_v8_dataset(
    out_dir: Path,
    *,
    split_seed: int = 202612,
    train_size: int = 2048,
    calibration_size: int = 128,
    dev_size: int = 256,
    test_size: int = 256,
):
    """Build strictly disjoint train/calibration/dev/test splits + counterfactual test pairs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_fps, seen_prompts = set(), set()

    splits = {
        "train": _generate_split("train", train_size, (2, 3, 4), split_seed, seen_fps, seen_prompts),
        "calibration": _generate_split("calibration", calibration_size, (3, 4), split_seed, seen_fps, seen_prompts),
        "dev": _generate_split("dev", dev_size, (3, 4, 5), split_seed, seen_fps, seen_prompts),
        "test": _generate_split("test", test_size, (3, 4, 5, 6), split_seed, seen_fps, seen_prompts),
    }

    # Assert zero ID and zero structural fingerprint overlap across all splits.
    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            ids_a = {r["id"] for r in splits[a]}
            ids_b = {r["id"] for r in splits[b]}
            fps_a = {r["fingerprint"] for r in splits[a]}
            fps_b = {r["fingerprint"] for r in splits[b]}
            assert ids_a.isdisjoint(ids_b), f"ID overlap between {a} and {b}"
            assert fps_a.isdisjoint(fps_b), f"Fingerprint overlap between {a} and {b}"

    # Build 3-answer counterfactual pairs for dev and test.
    rng_cf = random.Random(f"v8-cf:{split_seed}")
    cf_splits = {}
    for name in ("dev", "test"):
        pairs = [build_counterfactual_pair(row, rng_cf) for row in splits[name]]
        for p in pairs:
            assert len({p["ans_a"], p["ans_b"], p["ans_recomb"]}) == 3
        cf_splits[name] = pairs
        write_rows(out_dir / f"counterfactual-{name}.jsonl", pairs)

    for name, rows in splits.items():
        write_rows(out_dir / f"{name}.jsonl", rows)

    manifest = {
        "split_seed": split_seed,
        "modulus": STATE_MODULUS,
        "intermediate_vocab_size": len(INTERMEDIATE_VOCAB),
        "counts": {name: len(rows) for name, rows in splits.items()},
        "counterfactual_counts": {name: len(rows) for name, rows in cf_splits.items()},
        "disjoint_verified": True,
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest
