import gc
from itertools import accumulate

import torch
from transformers import get_linear_schedule_with_warmup

from ..common import digest, file_hash, read_json, write_json
from ..data import render, tokenizer_for
from ..model import bypass_adapters, environment, load_adapter, load_model, require_gpu
from .data import split_rows
from .phase1 import (answer_inputs, constrained, logits_for, resume_training, save_training,
                     selections, setup, update)
from .runtime import provenance
from .scoring import rollout


def aligned_examples(tokenizer, row):
    student = answer_inputs(tokenizer, row["prompt"], row["answer"], include_eos=True)
    teacher = answer_inputs(tokenizer, row["teacher_prompt"], row["answer"], include_eos=True)
    if student[2] != teacher[2]:
        raise ValueError(f"Unaligned teacher tokens: {row['id']}")
    return student, teacher


def kl(student, teacher, temperature=2.0):
    return torch.nn.functional.kl_div((student / temperature).log_softmax(dim=-1),
                                      (teacher / temperature).softmax(dim=-1),
                                      reduction="batchmean") * temperature ** 2


def teacher_targets(cfg, budget, tokenizer, locked):
    path = cfg["work_dir"] / "teacher"
    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["provenance"] != locked or any(
            entry["sha256"] != file_hash(path / entry["file"]) for entry in manifest["targets"]
        ):
            raise ValueError("Teacher artifacts changed")
        return manifest
    path.mkdir(parents=True, exist_ok=True)
    candidates = split_rows(cfg, "distill_candidates")
    progress_path = path / "progress.json"
    progress = (read_json(progress_path) if progress_path.exists() else
                dict(provenance=locked, examined=0, direct_rejected=0, targets=[]))
    if progress["provenance"] != locked:
        raise ValueError("Teacher resume provenance changed")
    if any(item["sha256"] != file_hash(path / item["file"]) for item in progress["targets"]):
        raise ValueError("Teacher resume targets changed")
    remaining = range(progress["examined"], len(candidates)) if len(progress["targets"]) < 640 else ()
    if remaining:
        if not budget.available():
            return None
        model = load_model(cfg, "b0").eval()
    for i in remaining:
        if not budget.available():
            return None
        row = candidates[i]
        try:
            result = rollout(model, tokenizer, row, cfg["long_cap"], deadline=budget.deadline,
                             prompt=render(tokenizer, row["teacher_prompt"]))[0]
        except TimeoutError:
            return None
        if result["correct"]:
            _, example = aligned_examples(tokenizer, row)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                target, ids = logits_for(model, example)
            if torch.equal(target.argmax(dim=-1), ids):
                filename = f"{row['id']}.pt"
                temp = path / f"{filename}.tmp"
                torch.save({"logits": target.bfloat16().cpu(), "ids": ids.cpu()}, temp)
                temp.replace(path / filename)
                progress["targets"].append({"id": row["id"], "index": i, "file": filename,
                                            "sha256": file_hash(path / filename)})
            else:
                progress["direct_rejected"] = progress.get("direct_rejected", 0) + 1
        progress["examined"] = i + 1
        write_json(progress_path, progress)
        if len(progress["targets"]) == 640:
            break
    progress.update(eligible=len(progress["targets"]) == 640, source_count=len(candidates),
                    rejected=progress["examined"] - len(progress["targets"]))
    write_json(manifest_path, progress)
    return progress


def anchor_logits(model, row):
    tokens = row["tokens"]
    return logits_for(model, (tokens, list(range(len(tokens) - 1)), tokens[1:]))


def anchor_loss(model, row, with_nll=False):
    with bypass_adapters(model):
        with torch.no_grad():
            base, _ = anchor_logits(model, row)
    student, labels = anchor_logits(model, row)
    relative = kl(student, base, 1.0)
    return (relative.item(), torch.nn.functional.cross_entropy(student, labels).item()) if with_nll else relative


def validation(model, tokenizer, synthetic, natural, anchor, budget):
    valid = constrained(model, tokenizer, synthetic)
    natural_hits = []
    anchor_scores = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for row in natural:
            if not budget.available():
                raise TimeoutError("Distill validation time limit")
            example, _ = aligned_examples(tokenizer, row)
            logits, labels = logits_for(model, example)
            natural_hits.append(bool(torch.equal(logits.argmax(dim=-1), labels)))
        for row in anchor:
            if not budget.available():
                raise TimeoutError("Anchor validation time limit")
            anchor_scores.append(anchor_loss(model, row, with_nll=True))
    return {"state_accuracy": sum(valid) / len(valid), "natural_exact": sum(natural_hits) / len(natural_hits),
            "anchor_kl": sum(s[0] for s in anchor_scores) / len(anchor_scores),
            "anchor_nll": sum(s[1] for s in anchor_scores) / len(anchor_scores)}


def train_distill(cfg, budget):
    require_gpu()
    locked = provenance(cfg)
    gate = read_json(cfg["work_dir"] / "solver-gate.json")
    if gate["provenance"] != locked or not gate["passed"]:
        raise ValueError("Solver evidence gate has not opened distillation")
    solver = selections(cfg)
    if not solver or {f"{v}-{s}": file_hash(p / "adapter.safetensors") for (v, s), p in solver.items()} != gate["checkpoint_sha256"]:
        raise ValueError("Solver checkpoints differ from the passed gate")
    tokenizer = tokenizer_for(cfg)
    teacher = teacher_targets(cfg, budget, tokenizer, locked)
    if teacher is None or not teacher["eligible"]:
        print("Distillation pending: fewer than 640 verified teacher targets", flush=True)
        return
    root = cfg["work_dir"] / "teacher"
    candidates = split_rows(cfg, "distill_candidates")
    accepted = [dict(candidates[item["index"]], target_file=item["file"]) for item in teacher["targets"]]
    train, valid = accepted[:512], accepted[512:]
    anchors = split_rows(cfg, "anchor_train")
    anchor_valid = split_rows(cfg, "anchor_validation")
    synthetic = split_rows(cfg, "validation")
    size = cfg["batch_size"]
    batches = [train[i:i + size] for i in range(0, len(train), size)]
    # Eight of forty updates are anchor-only. Stream the longer anchor batches one document at a time.
    anchor_batch_size = len(anchors) // 8
    for i in range(8):
        batches.insert(5 * i + 4, anchors[i * anchor_batch_size:(i + 1) * anchor_batch_size])
    cursors = list(accumulate(map(len, batches), initial=0))
    dropout = float(cfg.get("distill_dropout", 0.05))
    for (variant, seed), source in solver.items():
        path = cfg["work_dir"] / "distill" / variant / str(seed)
        metadata = {**locked, "environment": environment(), "seed": seed,
                    "solver_sha256": file_hash(source / "adapter.safetensors"),
                    "teacher_sha256": digest(teacher), "sample_count": len(train), "anchor_count": len(anchors)}
        selection = path / "selected.json"
        if selection.exists():
            if read_json(selection)["provenance"] != metadata:
                raise ValueError(f"Distillation provenance changed: {path}")
            continue
        if not budget.available():
            return
        model, optimizer = setup(cfg, variant, seed, dropout=dropout)
        load_adapter(model, cfg, variant, source)
        scheduler = get_linear_schedule_with_warmup(optimizer, 2, len(batches))
        baseline_path = path / "baseline.json"
        try:
            if baseline_path.exists():
                baseline_record = read_json(baseline_path)
                if baseline_record["provenance"] != metadata:
                    raise ValueError("Distillation baseline provenance changed")
                baseline = baseline_record["metrics"]
            else:
                baseline = validation(model.eval(), tokenizer, synthetic, valid, anchor_valid, budget)
                write_json(baseline_path, {"provenance": metadata, "metrics": baseline})
            start = resume_training(model, cfg, variant, optimizer, scheduler, path, metadata, cursors=cursors)

            def objective(row):
                if row["family"] == "anchor":
                    return .05 * anchor_loss(model, row)
                example, _ = aligned_examples(tokenizer, row)
                student, labels = logits_for(model, example)
                target = torch.load(root / row["target_file"], weights_only=True, map_location="cpu")
                if not torch.equal(labels.cpu(), target["ids"]):
                    raise ValueError(f"Cached teacher alignment changed: {row['id']}")
                return (kl(student, target["logits"].to(model.device).float()) +
                        torch.nn.functional.cross_entropy(student, labels)) / 2

            for step in range(start + 1, len(batches) + 1):
                batch = batches[step - 1]
                if not budget.available(len(batch)):
                    return
                update(model, optimizer, scheduler, cfg, batch, objective)
                save_training(model, cfg, variant, optimizer, scheduler, path, step, metadata, cursor=cursors[step])
            metrics = validation(model.eval(), tokenizer, synthetic, valid, anchor_valid, budget)
        except TimeoutError:
            return
        retained = (metrics["state_accuracy"] > baseline["state_accuracy"] and
                    metrics["anchor_nll"] <= baseline["anchor_nll"] * 1.02)
        write_json(selection, {"step": len(batches), "retained": retained, "baseline": baseline,
                               "metrics": metrics, "provenance": metadata,
                               "fallback": str(source) if not retained else None})
        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
