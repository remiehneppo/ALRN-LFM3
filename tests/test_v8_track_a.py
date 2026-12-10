from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from alrn.common import digest, file_hash, read_json, read_rows, write_json, write_rows
from alrn.latent.scoring import final_choice, render_problem, verify_completion
from alrn.latent.v8_bench_analysis import paired_bootstrap
from alrn.latent.v8_cap_extend import (
    extend_cap_hits,
    select_eos_verify_ids,
    verify_eos_determinism,
)
from alrn.latent.v8_runtime import DeploymentPolicy, V8DeploymentRuntime, append_telemetry, verify_checkpoint
from alrn.latent.v8_sampling_eval import analyze_sampling_records, run_sampling_eval
from alrn.latent.v8_track_a_data import prepare_bbh_unseen, select_mmlu_pro_reasoning


class TestV8CapExtend(unittest.TestCase):
    def _rec(self, qid, *, correct, tok, stop="eos", ans="10"):
        return {
            "id": qid,
            "family": "gsm1k",
            "correct": correct,
            "answer": ans if stop == "eos" else None,
            "expected": "10",
            "thinking_tokens": max(0, tok - 3),
            "total_completion_tokens": tok,
            "format_status": "ok" if stop == "eos" else stop,
            "stop_reason": stop,
            "seconds": tok * 0.01,
        }

    def test_cap_extend_eos_verify_interrupt_resume_and_merge(self):
        questions = [
            {"id": "q0", "family": "gsm1k", "category": "physics", "prompt": "P0", "answer": "10"},
            {"id": "q1", "family": "gsm1k", "category": "chemistry", "prompt": "P1", "answer": "10"},
            {"id": "q2", "family": "gsm1k", "category": "law", "prompt": "P2", "answer": "10"},
            {"id": "q3", "family": "gsm1k", "category": "engineering", "prompt": "P3", "answer": "10"},
        ]
        base_records = {
            "b0": {
                "q0": self._rec("q0", correct=True, tok=200, stop="eos"),
                "q1": self._rec("q1", correct=True, tok=300, stop="eos"),
                "q2": self._rec("q2", correct=False, tok=1024, stop="token_cap"),
                "q3": self._rec("q3", correct=False, tok=1024, stop="token_cap"),
            },
            "static": {
                "q0": self._rec("q0", correct=True, tok=100, stop="eos"),
                "q1": self._rec("q1", correct=True, tok=120, stop="eos"),
                "q2": self._rec("q2", correct=True, tok=250, stop="eos"),
                "q3": self._rec("q3", correct=False, tok=1024, stop="token_cap"),
            },
        }
        base_comps = {
            b: {q["id"]: f"base-{b}-{q['id']}" for q in questions}
            for b in ("b0", "static")
        }
        verify_ids = select_eos_verify_ids(questions, base_records, 2)
        self.assertEqual(set(verify_ids), {"q0", "q1"})

        # Mismatched EOS check must raise immediately.
        with self.assertRaises(ValueError):
            verify_eos_determinism(
                verify_ids,
                {q["id"]: q for q in questions},
                base_records,
                lambda b, row: (self._rec(row["id"], correct=True, tok=999, stop="eos"), "bad"),
            )

        prov = {
            "cap": 2048,
            "revision": "rev",
            "gpu": "gpu",
            "torch": "2.x",
            "transformers": "5.x",
            "questions_sha256": digest(questions),
            "branches": {"b0": {"mode": "b0"}, "static": {"mode": "static"}},
        }
        run_fp = digest(prov)
        with TemporaryDirectory() as tmp:
            base_dir = Path(tmp) / "base"
            out_dir = Path(tmp) / "ext"
            base_dir.mkdir()
            out_dir.mkdir()

            def _run_one(b, row):
                qid = row["id"]
                if qid in ("q0", "q1"):
                    return dict(base_records[b][qid]), f"verified-{b}-{qid}"
                # Extend cap hits at 2048: q2 b0 recovers, q3 b0 stays wrong, q3 static recovers
                if b == "b0" and qid == "q2":
                    return self._rec(qid, correct=True, tok=1400, stop="eos"), "ext-b0-q2"
                if b == "b0" and qid == "q3":
                    return self._rec(qid, correct=False, tok=2048, stop="token_cap"), "ext-b0-q3"
                return self._rec(qid, correct=True, tok=1250, stop="eos"), f"ext-{b}-{qid}"

            rep1, complete1 = extend_cap_hits(
                base_dir=base_dir,
                base_report={"run_fingerprint": "base-fp"},
                questions=questions,
                base_records=base_records,
                base_completions=base_comps,
                provenance=prov,
                run_fp=run_fp,
                run_one=_run_one,
                warmup_fn=None,
                out_dir=out_dir,
                verify_eos=2,
                block_size=2,
                stop_after=1,
            )
            self.assertIsNone(rep1)
            self.assertFalse(complete1)
            self.assertFalse((out_dir / "report.json").exists())

            rep2, complete2 = extend_cap_hits(
                base_dir=base_dir,
                base_report={"run_fingerprint": "base-fp"},
                questions=questions,
                base_records=base_records,
                base_completions=base_comps,
                provenance=prov,
                run_fp=run_fp,
                run_one=_run_one,
                warmup_fn=None,
                out_dir=out_dir,
                verify_eos=2,
                block_size=2,
                stop_after=None,
            )
            self.assertTrue(complete2)
            self.assertEqual(rep2["extended_counts"], {"b0": 2, "static": 1})
            self.assertEqual(rep2["branches"]["b0"]["metrics"]["overall"]["correct"], 3)
            self.assertEqual(rep2["branches"]["static"]["metrics"]["overall"]["correct"], 4)
            b0_rows = read_rows(out_dir / "transfer-b0.jsonl")
            self.assertEqual([r["extended_from_cap1024"] for r in b0_rows], [False, False, True, True])
            self.assertEqual([r.get("category") for r in b0_rows], [None, None, "law", "engineering"])
            st_rows = read_rows(out_dir / "transfer-static.jsonl")
            self.assertEqual([r["extended_from_cap1024"] for r in st_rows], [False, False, False, True])
            self.assertEqual(st_rows[3]["category"], "engineering")


class _DummyChoiceTokenizer:
    eos_token_id = 2
    pad_token_id = 0
    chat_template = "dummy"

    def __init__(self):
        self._vocab = {"<think>": 10, "</think>": 11, "<|eos|>": 2}
        self._rev = {10: "<think>", 11: "</think>", 2: "<|eos|>"}

    def convert_tokens_to_ids(self, tok):
        return self._vocab[tok]

    def apply_chat_template(self, messages, *, tokenize=False, enable_thinking=True, add_generation_prompt=True):
        return messages[0]["content"]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self._rev.get(i, "") for i in ids)

    def encode_answer(self, ans_text: str):
        aid = 200 + len(self._rev)
        self._rev[aid] = ans_text
        return [99, 99, 11, aid, 2]


class TestChoiceAndTrackAData(unittest.TestCase):
    def test_final_choice_and_verify_completion(self):
        self.assertEqual(final_choice("A"), "A")
        self.assertEqual(final_choice("(C)"), "C")
        self.assertEqual(final_choice(r"\boxed{H}"), "H")
        self.assertEqual(final_choice(r"\boxed{(J)}"), "J")
        self.assertEqual(final_choice("Option B."), "B")
        self.assertEqual(final_choice("(D) Because gravity increases"), "D")
        self.assertIsNone(final_choice("Apple is a fruit"))
        self.assertIsNone(final_choice(r"\boxed{A} or \boxed{B}"))
        self.assertIsNone(final_choice("(A) or (B)"))

        tok = _DummyChoiceTokenizer()
        row = {"id": "mp-1", "family": "mmlu_pro", "category": "physics", "prompt": "Q?\nOptions:\nA. x", "answer": "G"}
        self.assertIn("final option letter (A-J)", render_problem(tok, row))
        res = verify_completion(tok, tok.encode_answer(r"\boxed{G}"), row, cap=1024)
        self.assertTrue(res["correct"])
        self.assertEqual(res["answer"], "G")

    def test_select_mmlu_pro_and_bbh_unseen_if_present(self):
        items = []
        qid = 0
        for cat in ("physics", "chemistry", "computer science", "engineering", "law"):
            for i in range(5):
                items.append({
                    "question_id": qid,
                    "question": f"Q {cat} {i}?",
                    "options": ["o0", "o1", "o2", "o3"],
                    "answer": "B",
                    "answer_index": 1,
                    "category": cat,
                })
                qid += 1
        selected = select_mmlu_pro_reasoning(items, per_category=2, seed=42)
        self.assertEqual(len(selected), 10)
        self.assertEqual({r["category"] for r in selected}, {"physics", "chemistry", "computer science", "engineering", "law"})

        bbh_path = Path("runs/latent-pilot-v6/data/bbh.jsonl")
        if bbh_path.exists():
            with TemporaryDirectory() as tmp:
                rows, m = prepare_bbh_unseen(Path(tmp))
                self.assertEqual(len(rows), 120)
                self.assertEqual(m["row_count"], 120)


class TestSamplingAndStratifiedBootstrap(unittest.TestCase):
    def test_stratified_bootstrap_and_sampling_resume(self):
        rows = [
            {"id": "q0", "family": "gsm1k", "prompt": "P0", "answer": "2"},
            {"id": "q1", "family": "gsm1k", "prompt": "P1", "answer": "4"},
        ]
        prov = {"cap": 1024, "questions_sha256": digest(rows), "branches": {"b0": {}, "static": {}}}
        fp = digest(prov)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)

            def _run_one(branch, item):
                ok = branch == "static" or item["sample_seed"] == 101
                return ({
                    "id": item["id"],
                    "family": item["family"],
                    "correct": ok,
                    "answer": item["answer"] if ok else "0",
                    "expected": item["answer"],
                    "thinking_tokens": 20 if branch == "static" else 60,
                    "total_completion_tokens": 24 if branch == "static" else 64,
                    "format_status": "ok",
                    "stop_reason": "eos",
                    "seconds": 0.2 if branch == "static" else 0.6,
                }, "comp")

            rep1, comp1 = run_sampling_eval(
                rows=rows, seeds=(101, 202), provenance=prov, run_fp=fp,
                run_one=_run_one, warmup_fn=None, out_dir=out, block_size=2, stop_after=3,
            )
            self.assertFalse(comp1)
            self.assertIsNone(rep1)

            rep2, comp2 = run_sampling_eval(
                rows=rows, seeds=(101, 202), provenance=prov, run_fp=fp,
                run_one=_run_one, warmup_fn=None, out_dir=out, block_size=2, stop_after=None,
            )
            self.assertTrue(comp2)
            an = rep2["analysis"]
            self.assertAlmostEqual(an["static"]["accuracy"], 1.0)
            self.assertAlmostEqual(an["b0"]["accuracy"], 0.5)
            self.assertEqual(an["static"]["consistency"]["all_correct"], 2)
            self.assertEqual(an["b0"]["consistency"]["mixed"], 2)

        # Stratified modes for bbh_unseen and mmlu_pro
        s_rows = [
            {"id": "a", "family": "bbh", "task": "t1", "correct": True, "total_completion_tokens": 10, "seconds": 0.1},
            {"id": "b", "family": "bbh", "task": "t2", "correct": False, "total_completion_tokens": 20, "seconds": 0.2},
        ]
        b_rows = [
            {"id": "a", "family": "bbh", "task": "t1", "correct": False, "total_completion_tokens": 30, "seconds": 0.3},
            {"id": "b", "family": "bbh", "task": "t2", "correct": False, "total_completion_tokens": 40, "seconds": 0.4},
        ]
        boot = paired_bootstrap(s_rows, b_rows, mode="bbh_unseen", draws=100, seed=42)
        self.assertEqual(boot["unit"], "stratified_by_task")


class TestDeploymentRuntimePolicy(unittest.TestCase):
    def test_decide_route_and_telemetry_and_checkpoint_hash(self):
        policy = DeploymentPolicy()
        self.assertEqual(policy.max_cap_for_v8, 2048)
        self.assertTrue(policy.allow_sampling)
        rt = V8DeploymentRuntime(
            model=None,
            tokenizer=None,
            policy=policy,
            weights_sha256=policy.expected_weights_sha256,
            gate_scale=policy.gate_scale,
        )
        self.assertEqual(
            rt.decide_route(enable_thinking=True, max_new_tokens=1024, domain="math", do_sample=False),
            ("v8_static", "policy_match"),
        )
        self.assertEqual(
            rt.decide_route(enable_thinking=True, max_new_tokens=2048, domain="Computer Science", do_sample=True),
            ("v8_static", "policy_match"),
        )
        self.assertEqual(
            rt.decide_route(enable_thinking=True, max_new_tokens=1024, domain="vi_math", do_sample=False, user_turns=3),
            ("v8_static", "policy_match"),
        )
        self.assertEqual(
            rt.decide_route(enable_thinking=True, max_new_tokens=1024, domain="math", do_sample=False, user_turns=7),
            ("b0_bypass", "turns_exceed_max:7>6"),
        )
        self.assertEqual(
            rt.decide_route(enable_thinking=False, max_new_tokens=1024, domain="math", do_sample=False),
            ("b0_bypass", "thinking_disabled"),
        )
        self.assertEqual(
            rt.decide_route(enable_thinking=True, max_new_tokens=4096, domain="math", do_sample=False),
            ("b0_bypass", "cap_exceeds_max:4096>2048"),
        )
        self.assertEqual(
            rt.decide_route(enable_thinking=True, max_new_tokens=1024, domain="general_text", do_sample=False),
            ("b0_bypass", "blocked_domain:general_text"),
        )
        self.assertEqual(
            rt.decide_route(enable_thinking=True, max_new_tokens=1024, domain="unknown_domain", do_sample=False),
            ("b0_bypass", "unverified_domain:unknown_domain"),
        )
        self.assertEqual(
            rt.decide_route(enable_thinking=True, max_new_tokens=1024, domain="math", do_sample=False, force_bypass=True),
            ("b0_bypass", "forced_bypass"),
        )

        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            ckpt.mkdir()
            weights = ckpt / "v8_scratchpad.safetensors"
            weights.write_bytes(b"fake-weights")
            sha = file_hash(weights)
            write_json(ckpt / "manifest.json", {"weights_sha256": sha, "v8": {}})
            got_sha, _ = verify_checkpoint(ckpt, sha)
            self.assertEqual(got_sha, sha)
            with self.assertRaises(ValueError):
                verify_checkpoint(ckpt, "0" * 64)

            tlog = Path(tmp) / "telemetry.jsonl"
            append_telemetry(tlog, {"request_id": "r1", "route": "v8_static", "thinking_tokens": 50})
            append_telemetry(tlog, {"request_id": "r2", "route": "b0_bypass", "thinking_tokens": 0})
            logged = read_rows(tlog)
            self.assertEqual([r["request_id"] for r in logged], ["r1", "r2"])


if __name__ == "__main__":
    unittest.main()
