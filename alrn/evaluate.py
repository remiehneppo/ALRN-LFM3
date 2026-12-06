from contextlib import closing
import json
import re
import sqlite3
import time

import torch
from transformers import GenerationConfig

from .common import canonical, digest, file_hash, identity, read_json, read_rows, write_json, write_rows
from .data import TESTS, load_split, render, tokenizer_for
from .model import adapter_identity, environment, load_adapter, load_model, require_gpu
from .train import run_root


def grade(family, completion, ended):
    thought, close, answer = completion.partition("</think>")
    if not ended:
        return None, "token_cap"
    if not close or "<think>" in thought or "<think>" in answer or "</think>" in answer:
        return None, "invalid_thinking"
    answer = answer.strip()
    if family == "pointer" and re.fullmatch(r"[A-Z]{2}", answer):
        return answer, "eos"
    if family == "state" and re.fullmatch(r"[0-9]{2}", answer) and int(answer) < 97:
        return answer, "eos"
    if family == "gsm8k":
        match = re.fullmatch(
            r"(?:[Tt]he answer is:?\s*|####\s*)?(?:\\boxed\{([^{}]+)\}|([^{}]+?))\.?", answer,
        )
        if match:
            number = match[1] or match[2]
            if re.fullmatch(r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", number.strip()):
                return str(int(number.replace(",", ""))), "eos"
    return None, "invalid_answer"


def generation_kwargs(cfg, tokenizer, cap):
    return GenerationConfig(
        do_sample=False, max_new_tokens=cap, repetition_penalty=cfg["repetition_penalty"],
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, use_cache=True,
        disable_compile=True,
    )


@torch.inference_mode()
def generate(model, tokenizer, row, generation):
    prompt = render(tokenizer, row["prompt"])
    if not prompt.endswith("<think>"):
        raise ValueError("Evaluation prompt must end with the opening thinking marker")
    batch = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ids = model.generate(**batch, generation_config=generation)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    output = ids[0, batch["input_ids"].shape[1]:].tolist()
    ended = bool(output and output[-1] == tokenizer.eos_token_id)
    text = tokenizer.decode(output[:-1] if ended else output, skip_special_tokens=False)
    answer, reason = grade(row["family"], text, ended)
    return {"id": row["id"], "family": row["family"], "depth": row["depth"],
            "answer": answer, "expected": row["answer"], "correct": answer == row["answer"],
            "completed": ended and reason != "invalid_thinking", "stop_reason": "eos" if ended else "token_cap",
            "format_status": reason, "output_tokens": len(output), "seconds": elapsed,
            "completion": text}


def result_group(path, provenance, model, tokenizer, rows, generation):
    manifest_path = path / "manifest.json"
    rows_path = path / "results.jsonl"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["provenance"] != provenance or manifest["sha256"] != file_hash(rows_path):
            raise ValueError(f"Evaluation identity or content changed at {path}")
        return
    path.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path / "progress.sqlite")) as journal:
        journal.execute("CREATE TABLE IF NOT EXISTS run (identity TEXT PRIMARY KEY)")
        journal.execute("CREATE TABLE IF NOT EXISTS result (id TEXT PRIMARY KEY, row TEXT NOT NULL)")
        signature = digest(provenance)
        prior = journal.execute("SELECT identity FROM run").fetchone()
        if prior is None:
            with journal:
                journal.execute("INSERT INTO run VALUES (?)", (signature,))
        elif prior[0] != signature:
            raise ValueError(f"Incompatible partial evaluation at {path}")
        done = {case_id: json.loads(row) for case_id, row in journal.execute("SELECT * FROM result")}
        pending = [row for row in rows if row["id"] not in done]
        if pending:
            warmup = GenerationConfig(**generation.to_dict())
            warmup.max_new_tokens = min(32, generation.max_new_tokens)
            for row in rows[:3]:
                generate(model, tokenizer, row, warmup)
        for index, row in enumerate(pending, 1):
            result = generate(model, tokenizer, row, generation)
            result.update(variant=provenance["variant"], seed=provenance["seed"],
                          mode=provenance["mode"], split=provenance["split"], cap=generation.max_new_tokens)
            with journal:
                journal.execute("INSERT INTO result VALUES (?, ?)", (row["id"], canonical(result)))
            done[row["id"]] = result
            if index == 1 or index % 25 == 0:
                print(f"{path}: {len(done)}/{len(rows)}", flush=True)
    write_rows(rows_path, (done[row["id"]] for row in rows))
    write_json(manifest_path, {"provenance": provenance, "sha256": file_hash(rows_path), "count": len(rows)})


def calibrate(cfg, tokenizer, runtime):
    root = cfg["work_dir"] / "calibration"
    rows = load_split(cfg, "validation")
    caps = cfg["short_caps"]
    lock_path = root / "cap.json"
    provenance = dict(config=identity(cfg), environment=runtime, split_sha256=digest(rows),
                      variant="b0", seed=None, mode="calibration", split="validation", cap=max(caps))
    if lock_path.exists():
        lock = read_json(lock_path)
        if lock["provenance"] != provenance:
            raise ValueError("Calibration identity changed")
        return lock
    model = load_model(cfg, "b0").eval()
    result_group(root, provenance, model, tokenizer, rows, generation_kwargs(cfg, tokenizer, max(caps)))
    del model
    torch.cuda.empty_cache()
    results = read_rows(root / "results.jsonl")
    rates = {str(cap): sum(row["completed"] and row["output_tokens"] <= cap for row in results) / len(rows)
             for cap in caps}
    chosen = next((cap for cap in caps if rates[str(cap)] >= cfg["completion_target"]), max(caps))
    lock = {"provenance": provenance, "short_cap": chosen, "completion_rates": rates,
            "target_met": rates[str(chosen)] >= cfg["completion_target"]}
    write_json(lock_path, lock)
    print(f"Locked short cap {chosen}; B0 completion rates {rates}", flush=True)
    return lock


def evaluation_plan(cfg, root, runtime, *, round_two, confirmation):
    train_rows = load_split(cfg, "train", round_two=round_two)
    valid_rows = load_split(cfg, "validation", round_two=round_two)
    checkpoints = []
    for variant in ("b3", "alrn"):
        for seed in cfg["seeds"]:
            parent = run_root(cfg, round_two) / "train" / variant / str(seed)
            best = read_json(parent / "selection.json")
            path = parent / f"epoch-{best['epoch']}"
            if (best != read_json(path / "manifest.json") or best["config"] != identity(cfg)
                    or best["environment"] != runtime or best["seed"] != seed
                    or best["adapter"] != adapter_identity(cfg, variant)
                    or not (path / "complete.json").is_file()
                    or best["train_split_sha256"] != digest(train_rows)
                    or best["validation_split_sha256"] != digest(valid_rows)
                    or best["weights_sha256"] != file_hash(path / "adapter.safetensors")):
                raise ValueError(f"Selected checkpoint is inconsistent at {path}")
            checkpoints.append((variant, seed, path, best))
    for seed in cfg["seeds"]:
        paired = [entry[3] for entry in checkpoints if entry[1] == seed]
        if (paired[0]["train_ids_sha256"], paired[0]["max_length"]) != (
            paired[1]["train_ids_sha256"], paired[1]["max_length"],
        ):
            raise ValueError(f"Different training examples or budgets for seed {seed}")

    splits = ("confirmation",) if confirmation else ("transfer",) if round_two else TESTS
    serialized = [dict(variant=v, seed=s, path=str(p.relative_to(cfg["work_dir"])), manifest=m)
                  for v, s, p, m in checkpoints]
    planned = dict(config=identity(cfg), environment=runtime, checkpoints=serialized, splits=list(splits))
    lock_path = root / "checkpoints.json"
    if lock_path.exists() and read_json(lock_path) != planned:
        raise ValueError(f"Selected checkpoints changed after locking {root}")
    write_json(lock_path, planned)
    return checkpoints, splits


def results_root(cfg, round_two=False, confirmation=False):
    return cfg["work_dir"] / "confirmation" if confirmation else run_root(cfg, round_two)


def evaluate(cfg, *, calibration_only=False, round_two=False, confirmation=False):
    require_gpu()
    runtime = environment()
    tokenizer = tokenizer_for(cfg)
    if calibration_only:
        calibrate(cfg, tokenizer, runtime)
        return
    root = results_root(cfg, round_two, confirmation)
    checkpoints, splits = evaluation_plan(cfg, root, runtime, round_two=round_two, confirmation=confirmation)
    cap = calibrate(cfg, tokenizer, runtime)
    budgets = {"short": cap["short_cap"], "self_terminate": cfg["long_cap"]}
    dataset = {split: load_split(cfg, split) for split in splits}
    for variant, seed, path, manifest in [("b0", None, None, None), *checkpoints]:
        model = load_model(cfg, variant).eval()
        if path is not None:
            load_adapter(model, cfg, variant, path)
        name = variant if seed is None else f"{variant}-{seed}"
        for mode, budget in budgets.items():
            generation = generation_kwargs(cfg, tokenizer, budget)
            for split, rows in dataset.items():
                provenance = dict(config=identity(cfg), environment=runtime, variant=variant, seed=seed,
                                  mode=mode, split=split, cap=budget, split_sha256=digest(rows),
                                  weights_sha256=manifest["weights_sha256"] if manifest else None)
                result_group(root / "eval" / name / mode / split, provenance, model, tokenizer, rows, generation)
        del model
        torch.cuda.empty_cache()
