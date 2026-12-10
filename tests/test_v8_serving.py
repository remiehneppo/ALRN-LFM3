import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest

import httpx

from alrn.common import digest, read_rows
from alrn.latent.v8_multiturn_vi_eval import (
    build_multiturn_math20,
    build_vi_reasoning30,
    run_multiturn_eval,
    run_vietnamese_eval,
)
from alrn.latent.v8_runtime import DeploymentPolicy, append_telemetry
from alrn.latent.v8_server import SERVED_MODEL_ID, create_server
from alrn.latent.v8_telemetry import summarize_telemetry


class _FakeRuntime:
    def __init__(self, telemetry_path: Path):
        self.policy = DeploymentPolicy()
        self.weights_sha256 = self.policy.expected_weights_sha256
        self.gate_scale = self.policy.gate_scale
        self.telemetry_path = telemetry_path

    def generate_messages(
        self,
        messages,
        *,
        enable_thinking=True,
        max_new_tokens=1024,
        domain="math",
        sampling=None,
        force_bypass=False,
        request_id=None,
    ):
        route = "b0_bypass" if (not enable_thinking or force_bypass) else "v8_static"
        rec = {
            "timestamp_utc": "2026-12-10T06:10:00+00:00",
            "request_id": request_id,
            "route": route,
            "route_reason": "thinking_disabled" if not enable_thinking else "policy_match",
            "domain": domain,
            "enable_thinking": enable_thinking,
            "max_new_tokens": max_new_tokens,
            "do_sample": sampling is not None,
            "gate_scale": 0.0 if route == "b0_bypass" else 0.7,
            "weights_sha256": self.weights_sha256,
            "thinking_tokens": 12 if enable_thinking else 0,
            "total_completion_tokens": 18 if enable_thinking else 6,
            "prompt_tokens": 25,
            "stop_reason": "eos",
            "format_status": "ok",
            "seconds": 0.25,
            "text": "2+2=4</think>4" if enable_thinking else "Hello!",
            "answer_text": "4" if enable_thinking else "Hello!",
        }
        append_telemetry(self.telemetry_path, {k: v for k, v in rec.items() if k not in ("text", "answer_text")})
        return rec

    def stream_messages(self, messages, **kwargs):
        yield {"type": "delta", "text": "2+2=4"}
        yield {"type": "delta", "text": "</think>4"}
        res = self.generate_messages(messages, **kwargs)
        yield {"type": "final", "result": res}


class TestMultiTurnAndVietnameseDatasets(unittest.TestCase):
    def test_dataset_builders_and_mock_eval(self):
        mt = build_multiturn_math20()
        vi = build_vi_reasoning30()
        self.assertEqual(len(mt), 20)
        self.assertEqual(sum(len(d["turns"]) for d in mt), 60)
        self.assertEqual(len(vi), 30)
        self.assertEqual(len({d["id"] for d in mt}), 20)
        self.assertEqual(len({r["id"] for r in vi}), 30)
        self.assertTrue(all("Sau khi suy luận" in r["prompt"] for r in vi))

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            prov = {"cap": 1024, "questions_sha256": digest(mt[:2]), "branches": {"b0": {}, "static": {}}}
            fp = digest(prov)

            def _run_turn(b, dlg, turn, msgs):
                ans = turn["answer"]
                return ({
                    "id": f"{dlg['id']}-t{turn['turn_index']}",
                    "family": "multiturn_math",
                    "correct": True,
                    "answer": ans,
                    "expected": ans,
                    "thinking_tokens": 15 if b == "static" else 40,
                    "total_completion_tokens": 20 if b == "static" else 45,
                    "format_status": "ok",
                    "stop_reason": "eos",
                    "seconds": 0.1 if b == "static" else 0.3,
                }, f"think</think>{ans}<|im_end|>")

            summary = run_multiturn_eval(
                dialogues=mt[:2], provenance=prov, run_fp=fp,
                run_turn_fn=_run_turn, warmup_fn=None, out_dir=out / "mt", block_size=1,
            )
            self.assertEqual(summary["static"]["all_3_turns_correct"], 2)
            self.assertEqual(summary["b0"]["all_3_turns_correct"], 2)

            prov_vi = {"cap": 1024, "questions_sha256": digest(vi[:4]), "branches": {"b0": {}, "static": {}}}
            vi_sum = run_vietnamese_eval(
                rows=vi[:4], provenance=prov_vi, run_fp=digest(prov_vi),
                run_one_fn=lambda b, r: ({
                    "id": r["id"], "family": "vi_math", "correct": True, "answer": r["answer"],
                    "expected": r["answer"], "thinking_tokens": 20, "total_completion_tokens": 25,
                    "format_status": "ok", "stop_reason": "eos", "seconds": 0.2,
                }, f"ok</think>{r['answer']}"),
                warmup_fn=None, out_dir=out / "vi", block_size=2,
            )
            self.assertEqual(vi_sum["static"]["correct"], 4)


class TestTelemetryAndHttpServer(unittest.TestCase):
    def test_telemetry_aggregation_and_alerts(self):
        recs = [
            {
                "timestamp_utc": "2026-12-10T01:00:00+00:00",
                "route": "v8_static", "domain": "math", "stop_reason": "eos",
                "format_status": "ok", "thinking_tokens": 100, "total_completion_tokens": 110, "seconds": 1.2,
            },
            {
                "timestamp_utc": "2026-12-10T02:00:00+00:00",
                "route": "b0_bypass", "domain": "general_text", "stop_reason": "token_cap",
                "format_status": "invalid_thinking", "thinking_tokens": 1024, "total_completion_tokens": 1024, "seconds": 13.0,
            },
        ]
        summary = summarize_telemetry(recs)
        self.assertEqual(summary["total_requests"], 2)
        self.assertEqual(summary["cap_hits"], 1)
        self.assertEqual(summary["invalid_thinking"], 1)
        self.assertEqual(len(summary["alerts"]), 2)
        self.assertIn("2026-12-10", summary["by_day"])

    def test_http_endpoints_and_streaming_sse(self):
        with TemporaryDirectory() as tmp:
            tlog = Path(tmp) / "telemetry.jsonl"
            rt = _FakeRuntime(tlog)
            server = create_server(rt, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                with httpx.Client(base_url=base, timeout=5.0) as client:
                    h = client.get("/health")
                    self.assertEqual(h.status_code, 200)
                    self.assertEqual(h.json()["model"], SERVED_MODEL_ID)

                    m = client.get("/v1/models")
                    self.assertEqual(m.status_code, 200)
                    self.assertEqual(m.json()["data"][0]["id"], SERVED_MODEL_ID)

                    bad = client.post("/v1/chat/completions", json={"messages": []})
                    self.assertEqual(bad.status_code, 400)

                    r1 = client.post("/v1/chat/completions", json={
                        "messages": [{"role": "user", "content": "2+2?"}],
                        "domain": "math", "max_tokens": 256,
                    })
                    self.assertEqual(r1.status_code, 200)
                    body1 = r1.json()
                    self.assertEqual(body1["choices"][0]["message"]["content"], "4")
                    self.assertEqual(body1["choices"][0]["message"]["reasoning_content"], "2+2=4")
                    self.assertEqual(body1["v8_meta"]["route"], "v8_static")

                    r2 = client.post("/v1/chat/completions", json={
                        "messages": [{"role": "user", "content": "Hi"}],
                        "enable_thinking": False, "domain": "general_text",
                    })
                    self.assertEqual(r2.status_code, 200)
                    self.assertEqual(r2.json()["v8_meta"]["route"], "b0_bypass")

                    with client.stream("POST", "/v1/chat/completions", json={
                        "messages": [{"role": "user", "content": "2+2?"}],
                        "stream": True,
                    }) as resp:
                        self.assertEqual(resp.status_code, 200)
                        lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]
                    self.assertEqual(lines[-1], "data: [DONE]")
                    self.assertTrue(any("2+2=4" in ln for ln in lines))

                    ts = client.get("/v1/telemetry/summary")
                    self.assertEqual(ts.status_code, 200)
                    self.assertEqual(ts.json()["total_requests"], 3)
                    self.assertEqual(len(read_rows(tlog)), 3)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
