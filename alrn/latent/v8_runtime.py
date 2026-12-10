"""Production-ready deployment runtime, policy routing, streaming, and JSONL telemetry for v8-static."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, TextIteratorStreamer

from ..common import file_hash, read_json
from .v8_grpo import MODEL_ID, REVISION
from .v8_infer import PILOT_SHA256, load_for_inference
from .v8_scratchpad import bypass_v8, clear_v8_cache

DEPLOY_CHECKPOINT = Path("runs/v8-deploy-static-a070/checkpoint")

DEFAULT_ALLOWED_DOMAINS = (
    "math",
    "logic",
    "stem",
    "physics",
    "chemistry",
    "computer_science",
    "engineering",
    "law",
    "bbh_reasoning",
    "formal_fallacies",
    "multistep_arithmetic_two",
    "temporal_sequences",
    "disambiguation_qa",
    "date_understanding",
    "vi_math",
    "vietnamese_math",
    "vi_reasoning",
)

DEFAULT_BLOCKED_DOMAINS = (
    "general_text",
    "creative_writing",
    "dyck_languages",
)


@dataclass(frozen=True)
class DeploymentPolicy:
    """Verified deployment gates for v8-static @ 0.70 (Track A + Pilot Hardening)."""

    checkpoint: Path = DEPLOY_CHECKPOINT
    expected_weights_sha256: str = PILOT_SHA256
    gate_scale: float = 0.70
    max_cap_for_v8: int = 2048
    max_turns_for_v8: int = 6
    max_cap_by_domain: tuple[tuple[str, int], ...] = ()
    allowed_domains: tuple[str, ...] = DEFAULT_ALLOWED_DOMAINS
    blocked_domains: tuple[str, ...] = DEFAULT_BLOCKED_DOMAINS
    allow_sampling: bool = True
    require_thinking: bool = True


def verify_checkpoint(checkpoint: Path, expected_sha256: str) -> tuple[str, dict]:
    """Verify checkpoint manifest and weights SHA-256 before loading onto GPU."""
    manifest_path = checkpoint / "manifest.json"
    weights_path = checkpoint / "v8_scratchpad.safetensors"
    if not manifest_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint artifacts in {checkpoint}")
    manifest = read_json(manifest_path)
    actual_sha = file_hash(weights_path)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch in {weights_path}: expected {expected_sha256}, got {actual_sha}"
        )
    if manifest.get("weights_sha256") != actual_sha:
        raise ValueError(
            f"Manifest weights_sha256 ({manifest.get('weights_sha256')}) != file SHA-256 ({actual_sha})"
        )
    return actual_sha, manifest


def append_telemetry(telemetry_path: Path, record: dict) -> None:
    """Append one JSONL telemetry record safely."""
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    with telemetry_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


class V8DeploymentRuntime:
    """Thread-safe single-GPU runtime enforcing DeploymentPolicy routing and structured telemetry."""

    def __init__(
        self,
        *,
        model,
        tokenizer,
        policy: DeploymentPolicy,
        weights_sha256: str,
        gate_scale: float,
        telemetry_path: Path | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.policy = policy
        self.weights_sha256 = weights_sha256
        self.gate_scale = float(gate_scale)
        self.telemetry_path = telemetry_path
        self._lock = threading.Lock()
        self._telemetry_lock = threading.Lock()

    def _cap_limit_for_domain(self, norm_domain: str) -> int:
        for dom, cap in self.policy.max_cap_by_domain:
            if dom == norm_domain:
                return int(cap)
        return int(self.policy.max_cap_for_v8)

    def decide_route(
        self,
        *,
        enable_thinking: bool,
        max_new_tokens: int,
        domain: str,
        do_sample: bool,
        force_bypass: bool = False,
        user_turns: int = 1,
    ) -> tuple[str, str]:
        """Determine whether a request uses `v8_static` or falls back to `b0_bypass`."""
        if force_bypass:
            return "b0_bypass", "forced_bypass"
        if self.policy.require_thinking and not enable_thinking:
            return "b0_bypass", "thinking_disabled"
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        if user_turns > self.policy.max_turns_for_v8:
            return "b0_bypass", f"turns_exceed_max:{user_turns}>{self.policy.max_turns_for_v8}"
        if do_sample and not self.policy.allow_sampling:
            return "b0_bypass", "sampling_disabled"

        norm_domain = domain.strip().lower().replace(" ", "_")
        cap_limit = self._cap_limit_for_domain(norm_domain)
        if max_new_tokens > cap_limit:
            return "b0_bypass", f"cap_exceeds_max:{max_new_tokens}>{cap_limit}"
        if norm_domain in self.policy.blocked_domains:
            return "b0_bypass", f"blocked_domain:{norm_domain}"
        if norm_domain not in self.policy.allowed_domains:
            return "b0_bypass", f"unverified_domain:{norm_domain}"
        return "v8_static", "policy_match"

    @classmethod
    def from_pretrained(
        cls,
        policy: DeploymentPolicy | None = None,
        *,
        telemetry_path: Path | None = None,
        gate_scale_override: float | None = None,
    ) -> "V8DeploymentRuntime":
        policy = policy or DeploymentPolicy()
        weights_sha, _ = verify_checkpoint(policy.checkpoint, policy.expected_weights_sha256)
        target_scale = policy.gate_scale if gate_scale_override is None else float(gate_scale_override)
        if not math.isfinite(target_scale) or target_scale < 0:
            raise ValueError("gate_scale must be finite and nonnegative")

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
        loaded_scale = load_for_inference(model, policy.checkpoint, target_scale)
        return cls(
            model=model,
            tokenizer=tokenizer,
            policy=policy,
            weights_sha256=weights_sha,
            gate_scale=loaded_scale,
            telemetry_path=telemetry_path,
        )

    def _prepare_inputs(
        self,
        messages: list[dict],
        *,
        enable_thinking: bool,
        max_new_tokens: int,
        domain: str,
        sampling: dict | None,
        force_bypass: bool,
    ):
        if not messages:
            raise ValueError("`messages` must be non-empty")
        user_turns = sum(1 for m in messages if m.get("role") == "user")
        do_sample = sampling is not None
        route, route_reason = self.decide_route(
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            domain=domain,
            do_sample=do_sample,
            force_bypass=force_bypass,
            user_turns=max(1, user_turns),
        )
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            enable_thinking=enable_thinking,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        settings = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            **(sampling or {}),
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True,
            disable_compile=True,
        )
        return route, route_reason, user_turns, do_sample, inputs, settings

    def _finalize_output(
        self,
        *,
        out_ids: list[int],
        prompt_tokens: int,
        elapsed: float,
        route: str,
        route_reason: str,
        domain: str,
        enable_thinking: bool,
        max_new_tokens: int,
        do_sample: bool,
        user_turns: int,
        request_id: str | None,
    ) -> dict:
        if self.tokenizer.eos_token_id in out_ids:
            out_ids = out_ids[:out_ids.index(self.tokenizer.eos_token_id) + 1]

        eos = bool(out_ids) and out_ids[-1] == self.tokenizer.eos_token_id
        stop_reason = "eos" if eos else "token_cap" if len(out_ids) >= max_new_tokens else "missing_eos"
        closing = self.tokenizer.convert_tokens_to_ids("</think>")
        opening = self.tokenizer.convert_tokens_to_ids("<think>")

        if enable_thinking:
            thinking_tokens = out_ids.index(closing) if closing in out_ids else len(out_ids) - int(eos)
            if stop_reason != "eos":
                format_status = stop_reason
            elif out_ids.count(closing) != 1 or opening in out_ids:
                format_status = "invalid_thinking"
            else:
                format_status = "ok"
            answer_ids = out_ids[thinking_tokens + 1:-1] if format_status == "ok" else []
        else:
            thinking_tokens = 0
            format_status = "ok" if eos else stop_reason
            answer_ids = out_ids[:-1] if eos else out_ids

        text = self.tokenizer.decode(out_ids, skip_special_tokens=False)
        answer_text = self.tokenizer.decode(answer_ids, skip_special_tokens=False).strip()

        telemetry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "route": route,
            "route_reason": route_reason,
            "domain": domain,
            "user_turns": int(user_turns),
            "enable_thinking": bool(enable_thinking),
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "gate_scale": 0.0 if route == "b0_bypass" else self.gate_scale,
            "weights_sha256": self.weights_sha256,
            "prompt_tokens": int(prompt_tokens),
            "thinking_tokens": int(thinking_tokens),
            "total_completion_tokens": len(out_ids),
            "stop_reason": stop_reason,
            "format_status": format_status,
            "seconds": float(elapsed),
        }
        if self.telemetry_path is not None:
            with self._telemetry_lock:
                append_telemetry(self.telemetry_path, telemetry)

        return {
            **telemetry,
            "text": text,
            "answer_text": answer_text,
            "policy": asdict(self.policy) | {"checkpoint": str(self.policy.checkpoint)},
        }

    @torch.inference_mode()
    def generate_messages(
        self,
        messages: list[dict],
        *,
        enable_thinking: bool = True,
        max_new_tokens: int = 1024,
        domain: str = "math",
        sampling: dict | None = None,
        force_bypass: bool = False,
        request_id: str | None = None,
    ) -> dict:
        route, route_reason, user_turns, do_sample, inputs, settings = self._prepare_inputs(
            messages,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            domain=domain,
            sampling=sampling,
            force_bypass=force_bypass,
        )
        prompt_len = int(inputs.input_ids.shape[1])
        use_cuda = next(self.model.parameters()).is_cuda

        with self._lock:
            clear_v8_cache(self.model)
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else _nullcontext():
                if route == "b0_bypass":
                    with bypass_v8(self.model):
                        out = self.model.generate(**inputs, generation_config=settings)
                else:
                    out = self.model.generate(**inputs, generation_config=settings)
            if use_cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

        gen_ids = out[0, prompt_len:].tolist()
        return self._finalize_output(
            out_ids=gen_ids,
            prompt_tokens=prompt_len,
            elapsed=elapsed,
            route=route,
            route_reason=route_reason,
            domain=domain,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            user_turns=user_turns,
            request_id=request_id,
        )

    def generate(
        self,
        prompt: str,
        *,
        enable_thinking: bool = True,
        max_new_tokens: int = 1024,
        domain: str = "math",
        sampling: dict | None = None,
        force_bypass: bool = False,
        request_id: str | None = None,
    ) -> dict:
        return self.generate_messages(
            [{"role": "user", "content": prompt}],
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            domain=domain,
            sampling=sampling,
            force_bypass=force_bypass,
            request_id=request_id,
        )

    def stream_messages(
        self,
        messages: list[dict],
        *,
        enable_thinking: bool = True,
        max_new_tokens: int = 1024,
        domain: str = "math",
        sampling: dict | None = None,
        force_bypass: bool = False,
        request_id: str | None = None,
    ):
        """Stream decoded token deltas using TextIteratorStreamer, yielding final telemetry result."""
        route, route_reason, user_turns, do_sample, inputs, settings = self._prepare_inputs(
            messages,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            domain=domain,
            sampling=sampling,
            force_bypass=force_bypass,
        )
        prompt_len = int(inputs.input_ids.shape[1])
        use_cuda = next(self.model.parameters()).is_cuda
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=False)
        box: dict = {}

        def _worker():
            try:
                with self._lock, torch.inference_mode():
                    clear_v8_cache(self.model)
                    if use_cuda:
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else _nullcontext():
                        if route == "b0_bypass":
                            with bypass_v8(self.model):
                                out = self.model.generate(**inputs, generation_config=settings, streamer=streamer)
                        else:
                            out = self.model.generate(**inputs, generation_config=settings, streamer=streamer)
                    if use_cuda:
                        torch.cuda.synchronize()
                    box["elapsed"] = time.perf_counter() - t0
                    box["out_ids"] = out[0, prompt_len:].tolist()
            except Exception as exc:  # pragma: no cover - surfaced to caller after join
                box["error"] = exc
                streamer.end()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        for chunk in streamer:
            if chunk:
                yield {"type": "delta", "text": chunk}
        thread.join()
        if "error" in box:
            raise box["error"]

        result = self._finalize_output(
            out_ids=box["out_ids"],
            prompt_tokens=prompt_len,
            elapsed=box["elapsed"],
            route=route,
            route_reason=route_reason,
            domain=domain,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            user_turns=user_turns,
            request_id=request_id,
        )
        yield {"type": "final", "result": result}


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False
