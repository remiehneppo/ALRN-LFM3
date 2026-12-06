from pathlib import Path
import sys

from ..common import file_hash, read_json, write_json
from .data import verify
from .phase1 import variants_for
from .runtime import checkpoint_step, verify_checkpoint_sha


def optional(path):
    return read_json(path) if path.is_file() else None


def report(cfg):
    root = cfg["work_dir"]
    manifest = verify(cfg)
    variants = variants_for(cfg)
    records = {}
    for name in ("solver", "distill"):
        records[name] = {"seeds": {}}
        for variant in variants:
            for seed in cfg["seeds"]:
                path = root / name / variant / str(seed)
                progress = sorted(path.glob("step-*/complete.json"), key=checkpoint_step)
                latest = read_json(progress[-1])["step"] if progress else 0
                selection = optional(path / "selected.json")
                if selection:
                    checkpoint = Path(selection["fallback"]) if selection.get("fallback") else path / f"step-{selection['step']}"
                    verify_checkpoint_sha(checkpoint)
                trajectory = [
                    read_json(p)
                    for p in sorted(path.glob("step-*/validation.json"), key=checkpoint_step)
                ]
                if name == "solver":
                    consumed = latest * cfg["batch_size"]
                else:
                    consumed = (
                        selection["provenance"].get("sample_count")
                        if selection and "provenance" in selection
                        else (latest * cfg["batch_size"] if latest else 0)
                    )
                records[name]["seeds"][f"{variant}-{seed}"] = {
                    "optimizer_steps": latest,
                    "selection": selection,
                    "samples_consumed": consumed,
                    "validation_trajectory": trajectory,
                }
        records[name]["gate"] = optional(root / f"{name}-gate.json") or {
            "status": "chưa đủ bằng chứng", "passed": False,
        }
    grpo = root / "grpo"
    branches = {name: {"metrics": optional(grpo / name / "metrics.json"),
                       "selection": optional(grpo / name / "selected.json")}
                for name in ("correctness", "length")}
    probe = optional(root / "grpo-probe" / "gate.json")
    grpo_status = "exploratory" if probe or any(b["metrics"] for b in branches.values()) else "chờ"
    exp_root = root / "grpo-exploratory"
    grpo_exploratory = {}
    if exp_root.is_dir():
        for variant_dir in sorted(p for p in exp_root.iterdir() if p.is_dir()):
            grpo_exploratory[variant_dir.name] = {
                "probe": optional(variant_dir / "grpo-probe" / "gate.json"),
                "branches": {
                    name: {"metrics": optional(variant_dir / name / "metrics.json"),
                           "selection": optional(variant_dir / name / "selected.json")}
                    for name in ("correctness", "length")
                },
                "gate": optional(variant_dir / "gate.json"),
            }
    sensitivity = optional(root / "sensitivity.json")
    result = {"command": sys.argv, "work_dir": str(root), "data_manifest": manifest,
              "data_manifest_sha256": file_hash(root / "data" / "manifest.json"),
              "review": optional(root / "data-review.json"),
              "gpu_budget": optional(root / "budget.json"),
              "sensitivity": sensitivity["summary"] if sensitivity else None,
              "phase1_smoke": optional(root / "phase1-smoke" / "metrics.json"),
              "phase1": records, "teacher": optional(root / "teacher" / "manifest.json"),
              "teacher_progress": optional(root / "teacher" / "progress.json"),
              "cot_eval": optional(root / "cot-eval" / "report.json"),
              "grpo": {"seed": int(cfg["seeds"][0]), "smoke": optional(root / "grpo-smoke" / "compatibility.json"),
                       "probe": probe, "branches": branches,
                       "gate": optional(grpo / "gate.json") or {"status": grpo_status, "passed": False}},
              "grpo_exploratory": grpo_exploratory or None,
              "logs": sorted(str(path.relative_to(root)) for path in root.rglob("*.log"))}
    write_json(root / "report.json", result)
    print(root / "report.json")
