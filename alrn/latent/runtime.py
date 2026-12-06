from pathlib import Path
import sys
from threading import Event, Thread
import time

from ..common import digest, file_hash, identity, read_json, write_json
from .data import verify


def provenance(cfg):
    verify(cfg)
    package = Path(__file__).resolve().parents[1]
    sources = ("common.py", "data.py", "model.py", "train.py", "latent/data.py",
               "latent/phase1.py", "latent/distill.py", "latent/scoring.py",
               "latent/runtime.py", "latent/sensitivity.py")
    return {"config_sha256": digest(identity(cfg)),
            "manifest_sha256": file_hash(cfg["work_dir"] / "data" / "manifest.json"),
            "phase1_source_sha256": digest({name: file_hash(package / name) for name in sources})}


def checkpoint_step(path):
    target = path.parent if path.name.endswith(".json") else path
    return int(target.name.split("-")[1])


def verify_checkpoint_sha(checkpoint, expected_sha=None):
    manifest = read_json(checkpoint / "manifest.json")
    actual = file_hash(checkpoint / "adapter.safetensors")
    if actual != manifest["weights_sha256"]:
        raise ValueError(f"Adapter checksum mismatch at {checkpoint}")
    if expected_sha is not None and actual != expected_sha:
        raise ValueError(f"Checkpoint checksum changed at {checkpoint}")
    return manifest, actual


class Budget:
    def __init__(self, cfg, stage):
        self.path = cfg["work_dir"] / "budget.json"
        self.capacity = cfg["gpu_hours"] * 3600
        self.ledger = read_json(self.path) if self.path.exists() else {"entries": []}
        total_elapsed = 0.0
        non_eval_elapsed = 0.0
        for entry in self.ledger["entries"]:
            spent = entry.get("seconds", min(entry["allowance"], entry.get("heartbeat_seconds", entry["allowance"]) + 30))
            total_elapsed += spent
            if entry.get("stage") != "evaluation":
                non_eval_elapsed += spent
        if stage == "evaluation":
            allowance = max(0.0, self.capacity - total_elapsed)
        else:
            non_eval_cap = self.capacity * (1.0 - cfg["evaluation_reserve"])
            allowance = max(0.0, min(self.capacity - total_elapsed, non_eval_cap - non_eval_elapsed))
            if stage == "smoke":
                allowance = min(allowance, float(cfg.get("smoke_budget_seconds", 1800)))
        self.entry = dict(stage=stage, allowance=allowance, argv=sys.argv, started=time.time(),
                          heartbeat_seconds=0)
        self.start = time.monotonic()
        self.deadline = self.start + allowance
        self.stop = Event()
        self.heartbeat = Thread(target=self._track, daemon=True)

    def _track(self):
        while not self.stop.wait(30):
            self.entry["heartbeat_seconds"] = time.monotonic() - self.start
            write_json(self.path, self.ledger)

    def available(self, estimated=0):
        return time.monotonic() + estimated < self.deadline

    def __enter__(self):
        if not self.available():
            raise TimeoutError("GPU budget exhausted")
        self.ledger["entries"].append(self.entry)
        write_json(self.path, self.ledger)
        self.heartbeat.start()
        return self

    def __exit__(self, kind, value, trace):
        self.stop.set()
        self.heartbeat.join()
        self.entry.update(seconds=time.monotonic() - self.start,
                          status="stopped" if kind is not None else "returned")
        write_json(self.path, self.ledger)
