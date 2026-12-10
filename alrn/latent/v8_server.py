"""OpenAI-compatible HTTP/SSE serving endpoint for v8-static @ 0.70 (stdlib ThreadingHTTPServer)."""

import argparse
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
import uuid

from .v8_runtime import DeploymentPolicy, V8DeploymentRuntime
from .v8_telemetry import load_telemetry_summary

SERVED_MODEL_ID = "lfm3-1.7b-v8-static"


def _split_reasoning_and_content(text: str, answer_text: str, enable_thinking: bool) -> tuple[str | None, str]:
    if not enable_thinking:
        return None, answer_text or text
    if "</think>" in text:
        think_part, rest = text.split("</think>", 1)
        think_clean = think_part.replace("<think>", "").strip()
        content_clean = answer_text or rest.strip()
        return think_clean, content_clean
    return text.replace("<think>", "").strip(), ""


def create_server(
    runtime,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to `runtime`."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error"):
            self._send_json(status, {"error": {"message": message, "type": err_type, "code": status}})

        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                pol = runtime.policy
                pol_dict = asdict(pol) if hasattr(pol, "__dataclass_fields__") else dict(pol)
                if "checkpoint" in pol_dict:
                    pol_dict["checkpoint"] = str(pol_dict["checkpoint"])
                self._send_json(200, {
                    "status": "ok",
                    "model": SERVED_MODEL_ID,
                    "checkpoint_sha256": runtime.weights_sha256,
                    "gate_scale": runtime.gate_scale,
                    "policy": pol_dict,
                })
                return
            if path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": SERVED_MODEL_ID,
                        "object": "model",
                        "created": 1765324800,
                        "owned_by": "alrn",
                    }],
                })
                return
            if path == "/v1/telemetry/summary":
                summary = load_telemetry_summary(runtime.telemetry_path)
                self._send_json(200, summary)
                return
            self._send_error_json(404, f"Unknown endpoint: {path}", err_type="not_found")

        def do_POST(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_error_json(404, f"Unknown endpoint: {path}", err_type="not_found")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_error_json(400, "Invalid Content-Length header")
                return
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_error_json(400, "Invalid JSON request body")
                return
            if not isinstance(req, dict):
                self._send_error_json(400, "JSON body must be an object")
                return

            messages = req.get("messages")
            if not isinstance(messages, list) or not messages or not all(
                isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)
                for m in messages
            ):
                self._send_error_json(400, "`messages` must be a non-empty list of {role, content} objects")
                return

            max_tokens = req.get("max_tokens", 1024)
            if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
                self._send_error_json(400, "`max_tokens` must be a positive integer")
                return

            temp = req.get("temperature")
            top_p = req.get("top_p", 0.95)
            sampling = None
            if temp is not None:
                if not isinstance(temp, (int, float)) or isinstance(temp, bool) or temp < 0:
                    self._send_error_json(400, "`temperature` must be >= 0")
                    return
                if float(temp) > 0:
                    if not isinstance(top_p, (int, float)) or not 0 < float(top_p) <= 1.0:
                        self._send_error_json(400, "`top_p` must be in (0, 1]")
                        return
                    sampling = {"temperature": float(temp), "top_p": float(top_p), "top_k": 0}

            enable_thinking = bool(req.get("enable_thinking", True))
            domain = str(req.get("domain", "math"))
            force_bypass = bool(req.get("force_bypass", False))
            stream = bool(req.get("stream", False))
            request_id = str(req.get("request_id") or f"chatcmpl-{uuid.uuid4().hex[:12]}")
            created = int(time.time())

            if not stream:
                try:
                    res = runtime.generate_messages(
                        messages,
                        enable_thinking=enable_thinking,
                        max_new_tokens=max_tokens,
                        domain=domain,
                        sampling=sampling,
                        force_bypass=force_bypass,
                        request_id=request_id,
                    )
                except ValueError as exc:
                    self._send_error_json(400, str(exc))
                    return
                reasoning, content = _split_reasoning_and_content(
                    res["text"], res["answer_text"], enable_thinking=enable_thinking
                )
                finish_reason = "length" if res["stop_reason"] == "token_cap" else "stop"
                prompt_tokens = int(res.get("prompt_tokens", 0))
                comp_tokens = int(res["total_completion_tokens"])
                self._send_json(200, {
                    "id": request_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": SERVED_MODEL_ID,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": content,
                            "reasoning_content": reasoning,
                        },
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": comp_tokens,
                        "total_tokens": prompt_tokens + comp_tokens,
                    },
                    "v8_meta": {
                        "route": res["route"],
                        "route_reason": res["route_reason"],
                        "gate_scale": res["gate_scale"],
                        "thinking_tokens": res["thinking_tokens"],
                        "format_status": res["format_status"],
                        "seconds": res["seconds"],
                    },
                })
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def _write_sse(payload: dict | str):
                line = f"data: {payload}\n\n" if isinstance(payload, str) else f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()

            try:
                _write_sse({
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": SERVED_MODEL_ID,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                })
                for event in runtime.stream_messages(
                    messages,
                    enable_thinking=enable_thinking,
                    max_new_tokens=max_tokens,
                    domain=domain,
                    sampling=sampling,
                    force_bypass=force_bypass,
                    request_id=request_id,
                ):
                    if event["type"] == "delta":
                        _write_sse({
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": SERVED_MODEL_ID,
                            "choices": [{"index": 0, "delta": {"content": event["text"]}, "finish_reason": None}],
                        })
                    elif event["type"] == "final":
                        res = event["result"]
                        finish_reason = "length" if res["stop_reason"] == "token_cap" else "stop"
                        _write_sse({
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": SERVED_MODEL_ID,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            "v8_meta": {
                                "route": res["route"],
                                "route_reason": res["route_reason"],
                                "gate_scale": res["gate_scale"],
                                "thinking_tokens": res["thinking_tokens"],
                                "total_completion_tokens": res["total_completion_tokens"],
                                "format_status": res["format_status"],
                                "seconds": res["seconds"],
                            },
                        })
                _write_sse("[DONE]")
            except BrokenPipeError:
                return

    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/v8-deploy-static-a070/checkpoint"))
    parser.add_argument("--telemetry-log", type=Path, default=Path("runs/pilot-telemetry.jsonl"))
    parser.add_argument("--gate-scale", type=float, default=None)
    args = parser.parse_args()

    policy = DeploymentPolicy(checkpoint=args.checkpoint)
    runtime = V8DeploymentRuntime.from_pretrained(
        policy,
        telemetry_path=args.telemetry_log,
        gate_scale_override=args.gate_scale,
    )
    server = create_server(runtime, host=args.host, port=args.port)
    print(f"[v8_server] Listening on http://{args.host}:{args.port} (model={SERVED_MODEL_ID})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
