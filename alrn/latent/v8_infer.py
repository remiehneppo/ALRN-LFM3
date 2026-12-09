"""Minimal inference CLI for loading a trained v8 Attention-Only KV-Memory checkpoint on LFM3-1.7B."""

import argparse
import math
from pathlib import Path

from ..common import read_json
from .v8_grpo import MODEL_ID, REVISION
from .v8_scratchpad import attach_v8, load_v8, set_v8_gate_scale


# Legacy seed-123 release predates deployment settings in the manifest.
DEFAULT_CHECKPOINT = Path("runs/v8-deploy-static-a070/checkpoint")
PILOT_SHA256 = "cd077e8f1a59da8135810dadd7447d13c36696a023f5c8bf4bbce6a0d40a47f1"


def load_for_inference(model, checkpoint, gate_scale=None):
    manifest = read_json(checkpoint / "manifest.json")
    cfg = dict(manifest["v8"])
    default = 0.70 if manifest["weights_sha256"] == PILOT_SHA256 else 1.0
    saved_scale = cfg.pop("gate_scale", default)
    scale = float(saved_scale if gate_scale is None else gate_scale)
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("gate_scale must be finite and nonnegative")
    attach_v8(model, **cfg)
    load_v8(model, checkpoint)
    set_v8_gate_scale(model, scale)
    return scale


def main():
    from .v8_runtime import DeploymentPolicy, V8DeploymentRuntime

    parser = argparse.ArgumentParser(description="Run inference with a trained v8 KV-Memory checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Directory containing v8_scratchpad.safetensors and manifest.json",
    )
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--bypass", action="store_true", help="Disable v8 memory (run exact b0)")
    parser.add_argument("--gate-scale", type=float, help="Override checkpoint deployment scale")
    parser.add_argument("--domain", type=str, default="math", help="Request domain for policy routing")
    parser.add_argument("--no-thinking", action="store_true", help="Disable thinking (routes automatically to b0_bypass)")
    parser.add_argument("--temperature", type=float, default=None, help="Enable sampling when set (>0)")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--telemetry-log", type=Path, default=None, help="Optional JSONL telemetry output path")
    parser.add_argument("--request-id", type=str, default=None)
    parser.add_argument("--expected-sha256", type=str, default=None)
    args = parser.parse_args()

    expected_sha = args.expected_sha256
    if expected_sha is None:
        if args.checkpoint.resolve() in (
            DEFAULT_CHECKPOINT.resolve(),
            Path("runs/v8-confirm-3seed/seed-123/v8-static/checkpoint").resolve(),
        ):
            expected_sha = PILOT_SHA256
        else:
            expected_sha = read_json(args.checkpoint / "manifest.json")["weights_sha256"]

    policy = DeploymentPolicy(checkpoint=args.checkpoint, expected_weights_sha256=expected_sha)
    runtime = V8DeploymentRuntime.from_pretrained(
        policy,
        telemetry_path=args.telemetry_log,
        gate_scale_override=args.gate_scale,
    )
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "top_k": 0} if args.temperature else None
    result = runtime.generate(
        args.prompt,
        enable_thinking=not args.no_thinking,
        max_new_tokens=args.max_new_tokens,
        domain=args.domain,
        sampling=sampling,
        force_bypass=args.bypass,
        request_id=args.request_id,
    )
    v8_cfg = runtime.model._v8_state
    mode = (
        f"b0 ({result['route_reason']})"
        if result["route"] == "b0_bypass"
        else f"v8 (K={v8_cfg['num_slots']}, T={v8_cfg['num_loops']}, gate_scale={result['gate_scale']})"
    )
    print(f"[{mode}] tokens={result['total_completion_tokens']} think={result['thinking_tokens']} time={result['seconds']:.2f}s\n")
    print(result["text"])


if __name__ == "__main__":
    main()
