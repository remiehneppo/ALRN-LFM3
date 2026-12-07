from collections import Counter
from copy import deepcopy
from functools import reduce
from importlib.util import find_spec
from itertools import islice
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, set_seed

from alrn.common import config, digest, file_hash, identity, read_json, write_json
from alrn.data import tokenizer_for
from alrn.latent.cot_eval import compare_cot
from alrn.latent.data import SIZES, forbidden_prompts, normalized, step_pair, stream
from alrn.latent import phase1
from alrn.latent.distill import aligned_examples, kl, teacher_targets
from alrn.latent.runtime import Budget
from alrn.latent.scoring import final_number, paired, reward, verify_completion
from alrn.model import (adapter_identity, attach, capture_router_features, collect_gate_traces,
                        detach, gate_stats, get_router, load_model, record_router_decisions,
                        save_adapter, set_active_loops, set_use_router)
from alrn.train import optimizer_for

ROOT = Path(__file__).resolve().parents[1]
CFG = config(ROOT / "latent-pilot.toml")
CFG_V3 = config(ROOT / "latent-pilot-v3.toml")
CFG_V4 = config(ROOT / "latent-pilot-v4.toml")
CFG_V5 = config(ROOT / "latent-pilot-v5.toml")
CFG_V6 = config(ROOT / "latent-pilot-v6.toml")


def tiny_lfm3_model(cuda=False):
    cfg = AutoConfig.from_pretrained(
        CFG_V3["model"], revision=CFG_V3["revision"], code_revision=CFG_V3["revision"], trust_remote_code=True,
    )
    cfg.hidden_size = 32
    cfg.intermediate_size = 64
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 8
    if not cuda:
        cfg.vocab_size = 128
        cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id = 0, 1, 2
    cfg.layer_types = ["full_attention", "conv", "sliding_attention", "conv"]
    cfg.num_hidden_layers = len(cfg.layer_types)
    cfg.sliding_window = 4
    set_seed(42)
    return AutoModelForCausalLM.from_config(
        cfg, trust_remote_code=True, attn_implementation="sdpa",
        dtype=torch.bfloat16 if cuda else torch.float32,
    ).to("cuda" if cuda else "cpu").eval()


class LatentDataTests(unittest.TestCase):
    def test_online_resume_balance_and_held_out(self):
        held = {s: list(stream(CFG, s, CFG["data_seed"])) for s in ("validation", "test", "ood")}
        structures = {(r["family"], r["depth"], tuple(r["structure"])) for rows in held.values() for r in rows}
        forbidden = {normalized(r[k]) for rows in held.values() for r in rows for k in ("state_prompt", "final_prompt")}
        for name, rows in held.items():
            self.assertEqual(len(rows), SIZES[name])
        for seed in CFG["seeds"]:
            rows = list(stream(CFG, "train", seed, forbidden))
            self.assertEqual(len(rows), SIZES["train"])
            self.assertEqual(rows[1024:1040], list(islice(stream(CFG, "train", seed, forbidden), 1024, 1040)))
            self.assertEqual(Counter(r["family"] for r in rows), {"pointer": 2048, "state": 2048})
            strata = Counter((r["family"], r["depth"]) for r in rows)
            self.assertLessEqual(max(strata.values()) - min(strata.values()), 1)
            keys = [normalized(r[k]) for r in rows for k in ("state_prompt", "final_prompt")]
            self.assertEqual(len(keys), len(set(keys)))
            self.assertTrue(forbidden.isdisjoint(keys))
            self.assertTrue(all((r["family"], r["depth"], tuple(r["structure"])) not in structures for r in rows))

    def test_v3_mod11_templates_and_eos_supervision(self):
        tokenizer = tokenizer_for(CFG_V3)
        for label in [f"{n:02}" for n in range(11)]:
            self.assertEqual(len(tokenizer.encode(label, add_special_tokens=False)), 1)
        held = {s: list(stream(CFG_V3, s, CFG_V3["data_seed"])) for s in ("validation", "test", "ood")}
        forbidden = forbidden_prompts(held)
        for split, rows in held.items():
            # Held-out splits use 2 balanced templates (both start-first and items-first).
            self.assertEqual(len({r["template"] for r in rows}), 2, msg=split)
        train_rows = list(islice(stream(CFG_V3, "train", CFG_V3["seeds"][0], forbidden), 256))
        self.assertEqual(len({r["template"] for r in train_rows}), 4)
        self.assertTrue(any(r["prompt"].startswith("Start at") for r in train_rows))
        self.assertTrue(any(r["prompt"].startswith("Given") for r in train_rows))
        row = next(r for r in train_rows if r["family"] == "state")
        self.assertEqual(len(row["labels"]), 11)
        _, _, targets = phase1.answer_inputs(tokenizer, row["multi_prompt"], row["answer"], include_eos=True)
        self.assertEqual(targets[-1], tokenizer.eos_token_id)

    def test_solver_against_independent_oracle(self):
        for cfg, mod in ((CFG, 97), (CFG_V3, 11)):
            for row in islice(stream(cfg, "train", 42), 40):
                start, hidden = row["start"], row["hidden"]

                def oracle(count):
                    if row["family"] == "pointer":
                        return reduce(lambda node, _: next(b for a, b in row["problem"] if a == node),
                                      range(count), start)

                    def update(state, instruction):
                        op, operand = instruction
                        return {"+": state + operand, "-": state - operand, "*": state * operand}[op]
                    return f"{reduce(update, row['problem'][:count], start) % mod:02}"

                self.assertEqual([oracle(n) for n in (hidden - 1, hidden, row["depth"])],
                                 [row["before"], row["state"], row["answer"]])

    def test_ood_multi_step_questions_withhold_verified_state(self):
        rows = list(stream(CFG, "ood", CFG["data_seed"]))
        self.assertEqual(len(rows), SIZES["ood"])
        self.assertTrue(any("The verified state" in row["final_prompt"] for row in rows))
        for row in rows:
            self.assertNotIn("The verified state", row["multi_prompt"])
            self.assertTrue(row["multi_prompt"].endswith(f"after exactly {row['depth']} steps?"))

    def test_hidden_step_and_aligned_target(self):
        row = dict(id="fixture", family="gsm8k", prompt="How many?", answer="12",
                   solution="Start with 3. Twice as many gives <<3*2=6>>6.\nAdd 6: <<6+6=12>>12.\n#### 12")
        example = step_pair(row)
        self.assertIsNotNone(example)
        self.assertNotIn("<<3*2=6>>", example["prompt"])
        self.assertIn("<<3*2=6>>", example["teacher_prompt"])
        student, teacher = aligned_examples(tokenizer_for(CFG), example)
        self.assertNotEqual(student[1], teacher[1])
        self.assertEqual(student[2], teacher[2])
        self.assertEqual(student[2][-1], tokenizer_for(CFG).eos_token_id)
        self.assertIsNone(step_pair({**row, "solution": row["solution"].replace("3*2=6", "3*2=7")}))
        identical = torch.tensor([[1.0, 2.0, 3.0]])
        self.assertAlmostEqual(kl(identical, identical).item(), 0.0, places=6)
        self.assertGreater(kl(identical, identical.flip(-1)).item(), 0)


class LatentScoringTests(unittest.TestCase):
    def test_verifier_gates_and_reward(self):
        tokenizer = tokenizer_for(CFG)

        def check(text, ended=True, cap=1024, expected="1/2"):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if ended:
                ids.append(tokenizer.eos_token_id)
            return verify_completion(tokenizer, ids, {"family": "gsm8k", "id": "fixture", "answer": expected}, cap)

        valid = check(r"thinking</think>\boxed{\frac{2}{4}}")
        self.assertTrue(valid["correct"])
        self.assertEqual(valid["thinking_tokens"], len(tokenizer.encode("thinking", add_special_tokens=False)))
        self.assertAlmostEqual(reward(valid, .05), 1 - .05 * valid["thinking_tokens"] / 1024)
        self.assertTrue(check("x</think>The answer is -1,002.", expected="-1002")["correct"])
        self.assertTrue(check("x</think>5 hours", expected="5")["correct"])
        self.assertTrue(check("x</think>$120", expected="120")["correct"])
        self.assertTrue(check(r"x</think>The city uses 40% so remaining is \boxed{8\%}", expected="8")["correct"])
        for bad in (
            "x</think>1/3",
            "x</think>1/2 or 1/3",
            "x</think>1/2\n#### 1/3",
            r"x</think>\boxed{1/2} and \boxed{1/3}",
            r"x</think>\boxed{1/2} and 1/3",
            "1/2",
            "x</think>1/0",
        ):
            self.assertEqual(reward(check(bad), .05), 0, msg=bad)
        self.assertEqual(final_number("120 dollars"), "120")
        self.assertEqual(check("x</think>1/2", ended=False)["stop_reason"], "missing_eos")
        self.assertEqual(check("x</think>1/2", ended=False, cap=3)["stop_reason"], "token_cap")
        self.assertFalse(check("x</think>1/2", ended=False, cap=3)["correct"])
        self.assertTrue(check("</think>42", cap=3, expected="42")["correct"])

    def test_paired_seed_average(self):
        a = {(s, str(i)): dict(family="state", depth=5 + i % 2, correct=True) for s in (42, 123) for i in range(10)}
        b = {key: {**row, "correct": key[0] == 42} for key, row in a.items()}
        self.assertEqual(paired(a, b, "correct", 100, 42),
                         {"difference": .5, "ci95": [.5, .5], "cases": 10,
                          "per_seed_difference": {"42": 0.0, "123": 1.0},
                          "ci_unit": "prompt conditional on trained seeds"})

    def test_final_and_multi_use_the_same_label_restriction_as_state(self):
        tokenizer = tokenizer_for(CFG)
        row = next(stream(CFG, "ood", CFG["data_seed"]))
        wanted = [row["state"], row["answer"], row["answer"]]
        logits = torch.zeros(3, 1, len(tokenizer))
        logits[:, 0, tokenizer.eos_token_id] = 3
        for index, label in enumerate(wanted):
            logits[index, 0, tokenizer.encode(label, add_special_tokens=False)[0]] = 2

        class Model:
            device = torch.device("cpu")

            def __call__(self, **kwargs):
                return SimpleNamespace(logits=logits)

        result = phase1.score_cases(Model(), tokenizer, [row])[0]
        self.assertEqual([result[key] for key in ("state", "answer", "multi")], [True] * 3)


class KVShareAndGateTests(unittest.TestCase):
    def setUp(self):
        self.cuda = os.environ.get("ALRN_TEST_CUDA") == "1"
        self.model = tiny_lfm3_model(cuda=self.cuda)
        self.ids = torch.tensor([[7, 9, 4, 11, 32, 15, 25, 16]], device=self.model.device)
        self.tiny_cfg = {**CFG_V3, "rank": 4, "layers": [0, 2]}

    def test_kvshare_cache_equivalence_call_counts_and_shortcircuit(self):
        model, ids = self.model, self.ids
        with self.assertRaisesRegex(ValueError, "attention layer"):
            attach(deepcopy(model), {**self.tiny_cfg, "layers": [1]}, "alrn_kvshare")

        with torch.no_grad():
            reference = model(ids, use_cache=False).logits
            for variant in ("b3", "identity_mlp", "alrn_mlp", "identity_kvshare", "alrn_kvshare"):
                with self.subTest(variant=variant):
                    attach(model, self.tiny_cfg, variant)
                    try:
                        for i in self.tiny_cfg["layers"]:
                            model.model.layers[i].alrn_adapter.enabled = False
                        bypass = model(ids, use_cache=False).logits
                        torch.testing.assert_close(bypass, reference, rtol=0, atol=0)

                        for i in self.tiny_cfg["layers"]:
                            model.model.layers[i].alrn_adapter.enabled = True
                        calls = Counter()
                        hooks = []
                        for idx in self.tiny_cfg["layers"]:
                            layer = model.model.layers[idx]
                            for name, mod in (
                                ("q", layer.self_attn.q_proj),
                                ("k", layer.self_attn.k_proj),
                                ("v", layer.self_attn.v_proj),
                                ("mlp", layer.feed_forward),
                            ):
                                hooks.append(mod.register_forward_hook(
                                    lambda *_, key=(idx, name): calls.update([key]),
                                ))
                        try:
                            full = model(ids, use_cache=False).logits
                        finally:
                            for hook in hooks:
                                hook.remove()

                        for idx in self.tiny_cfg["layers"]:
                            if variant == "alrn_kvshare":
                                self.assertEqual(calls[idx, "q"], 2)
                                self.assertEqual(calls[idx, "k"], 1)
                                self.assertEqual(calls[idx, "v"], 1)
                                self.assertEqual(calls[idx, "mlp"], 2)
                            elif variant == "alrn_mlp":
                                self.assertEqual(calls[idx, "q"], 1)
                                self.assertEqual(calls[idx, "mlp"], 2)
                            else:
                                self.assertEqual(calls[idx, "q"], 1)
                                self.assertEqual(calls[idx, "mlp"], 1)

                        # Prefill + token-by-token decode with cache must match no-cache and keep 1x KV cache length.
                        prefix = model(ids[:, :5], use_cache=True)
                        parts = [prefix.logits]
                        for pos in range(5, ids.shape[1]):
                            step_out = model(ids[:, pos:pos + 1], past_key_values=prefix.past_key_values, use_cache=True)
                            parts.append(step_out.logits)
                        self.assertEqual(prefix.past_key_values.get_seq_length(0), ids.shape[1])
                        tol = dict(atol=0.20, rtol=0.04) if self.cuda else dict(atol=2e-5, rtol=2e-4)
                        torch.testing.assert_close(torch.cat(parts, dim=1), full, **tol)

                        # Causal prefix invariance: altering suffix tokens does not alter prefix logits.
                        altered = ids.clone()
                        altered[:, -2:] = 5
                        self.assertEqual(
                            torch.max((model(altered, use_cache=False).logits[:, :5] - full[:, :5]).abs()).item(),
                            0.0,
                        )

                        # Zero-branch short-circuits without running pass 2.
                        if variant == "alrn_kvshare":
                            phase1.knockout(model, self.tiny_cfg, "zero")
                            z_calls = Counter()
                            z_hooks = []
                            for idx in self.tiny_cfg["layers"]:
                                layer = model.model.layers[idx]
                                for name, mod in (("q", layer.self_attn.q_proj), ("mlp", layer.feed_forward)):
                                    z_hooks.append(mod.register_forward_hook(
                                        lambda *_, key=(idx, name): z_calls.update([key]),
                                    ))
                            try:
                                zero_out = model(ids, use_cache=False).logits
                            finally:
                                for hook in z_hooks:
                                    hook.remove()
                            torch.testing.assert_close(zero_out, reference, rtol=0, atol=0)
                            for idx in self.tiny_cfg["layers"]:
                                self.assertEqual(z_calls[idx, "q"], 1)
                                self.assertEqual(z_calls[idx, "mlp"], 1)
                    finally:
                        detach(model, self.tiny_cfg)

    def test_gate_mobility_and_rezero_init(self):
        for gate_type in ("sigmoid", "rezero_tanh"):
            with self.subTest(gate_type=gate_type):
                model = tiny_lfm3_model(cuda=self.cuda)
                cfg = {**self.tiny_cfg, "gate_type": gate_type}
                attach(model, cfg, "alrn_kvshare")
                if gate_type == "rezero_tanh":
                    with torch.no_grad():
                        self.assertEqual(model.model.layers[0].alrn_adapter.gate_beta().item(), 0.0)
                frozen = {n: p._version for n, p in model.named_parameters() if not p.requires_grad}
                optimizer = optimizer_for(model, cfg)
                init_betas = {k: v["beta"] for k, v in gate_stats(model, cfg).items()}
                model.train()
                target = torch.tensor([[3]], device=model.device)
                for _ in range(20):
                    logits = model(self.ids, use_cache=False).logits[:, -1, :]
                    loss = torch.nn.functional.cross_entropy(logits.float(), target[0])
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                after_betas = {k: v["beta"] for k, v in gate_stats(model, cfg).items()}
                max_shift = max(abs(after_betas[k] - init_betas[k]) for k in init_betas)
                self.assertGreaterEqual(max_shift, 0.02)
                self.assertEqual(frozen, {n: p._version for n, p in model.named_parameters() if not p.requires_grad})

    @unittest.skipUnless(os.environ.get("ALRN_FULL_MODEL") == "1", "Requires ALRN_FULL_MODEL=1")
    def test_full_model_kvshare_cache_equivalence(self):
        # Verify real LFM3-1.7B BF16 cache == no-cache on both full_attention and sliding_attention layers.
        full_cfg = {**CFG_V3, "layers": [6, 8, 12, 14]}
        model = load_model(full_cfg, "b0").eval()
        ids = torch.tensor([[7, 9, 4, 11, 32, 15, 25, 16]], device=model.device)
        with torch.no_grad():
            for variant in ("b0", "b3", "alrn_mlp", "identity_kvshare", "alrn_kvshare"):
                with self.subTest(variant=variant):
                    attach(model, full_cfg, variant)
                    try:
                        full = model(ids, use_cache=False).logits
                        prefix = model(ids[:, :5], use_cache=True)
                        parts = [prefix.logits]
                        for pos in range(5, ids.shape[1]):
                            parts.append(model(ids[:, pos:pos + 1], past_key_values=prefix.past_key_values, use_cache=True).logits)
                        cat = torch.cat(parts, dim=1)
                        self.assertEqual(prefix.past_key_values.get_seq_length(6), ids.shape[1])
                        self.assertTrue(torch.equal(cat.argmax(-1), full.argmax(-1)))
                        torch.testing.assert_close(cat, full, atol=0.25, rtol=0.05)
                    finally:
                        detach(model, full_cfg)
            v4_full_cfg = {**CFG_V4, "layers": [6, 8, 12, 16]}
            attach(model, v4_full_cfg, "alrn_kvshare")
            try:
                set_active_loops(model, v4_full_cfg, 3)
                full = model(ids, use_cache=False).logits
                prefix = model(ids[:, :5], use_cache=True)
                parts = [prefix.logits]
                for pos in range(5, ids.shape[1]):
                    parts.append(model(ids[:, pos:pos + 1], past_key_values=prefix.past_key_values, use_cache=True).logits)
                cat = torch.cat(parts, dim=1)
                self.assertEqual(prefix.past_key_values.get_seq_length(6), ids.shape[1])
                self.assertTrue(torch.equal(cat.argmax(-1), full.argmax(-1)))
                torch.testing.assert_close(cat, full, atol=0.25, rtol=0.05)
            finally:
                detach(model, v4_full_cfg)
            v5_full_cfg = {**CFG_V5, "layers": [6, 8, 12, 16]}
            attach(model, v5_full_cfg, "alrn_kvshare")
            try:
                with torch.no_grad():
                    torch.manual_seed(0)
                    for idx in v5_full_cfg["layers"]:
                        ad = model.model.layers[idx].alrn_adapter
                        ad.gate_proj.weight.normal_(0.0, 0.02)
                        ad.up.weight.normal_(0.0, 0.01)
                set_active_loops(model, v5_full_cfg, 4)
                full = model(ids, use_cache=False).logits
                prefix = model(ids[:, :5], use_cache=True)
                parts = [prefix.logits]
                for pos in range(5, ids.shape[1]):
                    parts.append(model(ids[:, pos:pos + 1], past_key_values=prefix.past_key_values, use_cache=True).logits)
                cat = torch.cat(parts, dim=1)
                self.assertEqual(prefix.past_key_values.get_seq_length(6), ids.shape[1])
                self.assertTrue(torch.equal(cat.argmax(-1), full.argmax(-1)))
                torch.testing.assert_close(cat, full, atol=0.25, rtol=0.05)
            finally:
                detach(model, v5_full_cfg)
            v6_full_cfg = {**CFG_V6, "layers": [6, 8, 12, 16]}
            attach(model, v6_full_cfg, "alrn_kvshare")
            try:
                router = get_router(model, v6_full_cfg)
                with torch.no_grad():
                    torch.manual_seed(0)
                    for idx in v6_full_cfg["layers"]:
                        model.model.layers[idx].alrn_adapter.up.weight.normal_(0.0, 0.02)
                    torch.manual_seed(11)
                    router.run_head.weight.normal_(0.0, 0.03)
                    router.multi_head.weight.normal_(0.0, 0.03)
                    router.multi_head.bias.fill_(0.5)
                    router.extra_head.weight.normal_(0.0, 0.03)
                    router.extra_head.bias.fill_(2.0)
                set_use_router(model, v6_full_cfg, True)
                with record_router_decisions(model) as recorded:
                    full = model(ids, use_cache=False).logits
                self.assertGreaterEqual(len(set(recorded[0].reshape(-1).tolist())), 3)
                prefix = model(ids[:, :5], use_cache=True)
                parts = [prefix.logits]
                for pos in range(5, ids.shape[1]):
                    parts.append(model(ids[:, pos:pos + 1], past_key_values=prefix.past_key_values, use_cache=True).logits)
                cat = torch.cat(parts, dim=1)
                self.assertEqual(prefix.past_key_values.get_seq_length(6), ids.shape[1])
                self.assertTrue(torch.equal(cat.argmax(-1), full.argmax(-1)))
                torch.testing.assert_close(cat, full, atol=0.25, rtol=0.05)
            finally:
                detach(model, v6_full_cfg)


class MultiStepAndTrackATests(unittest.TestCase):
    def setUp(self):
        self.cuda = os.environ.get("ALRN_TEST_CUDA") == "1"
        self.model = tiny_lfm3_model(cuda=self.cuda)
        self.ids = torch.tensor([[7, 9, 4, 11, 32, 15, 25, 16]], device=self.model.device)
        self.tiny_v4 = {**CFG_V4, "rank": 4, "layers": [0, 2], "max_extra_loops": 3}

    def test_multistep_kvshare_call_counts_cache_and_gradients(self):
        model, ids, cfg = self.model, self.ids, self.tiny_v4
        attach(model, cfg, "alrn_kvshare")
        try:
            with torch.no_grad():
                for loops in (1, 2, 3, 4):
                    set_active_loops(model, cfg, loops)
                    calls = Counter()
                    hooks = []
                    for idx in cfg["layers"]:
                        layer = model.model.layers[idx]
                        for name, mod in (
                            ("q", layer.self_attn.q_proj),
                            ("k", layer.self_attn.k_proj),
                            ("v", layer.self_attn.v_proj),
                            ("mlp", layer.feed_forward),
                        ):
                            hooks.append(mod.register_forward_hook(lambda *_, key=(idx, name): calls.update([key])))
                    try:
                        full = model(ids, use_cache=False).logits
                    finally:
                        for h in hooks:
                            h.remove()
                    for idx in cfg["layers"]:
                        self.assertEqual(calls[idx, "q"], 1 + loops)
                        self.assertEqual(calls[idx, "k"], 1)
                        self.assertEqual(calls[idx, "v"], 1)
                        self.assertEqual(calls[idx, "mlp"], 1 + loops)
                    if loops in (3, 4):
                        prefix = model(ids[:, :5], use_cache=True)
                        parts = [prefix.logits]
                        for pos in range(5, ids.shape[1]):
                            parts.append(model(ids[:, pos:pos + 1], past_key_values=prefix.past_key_values, use_cache=True).logits)
                        self.assertEqual(prefix.past_key_values.get_seq_length(0), ids.shape[1])
                        tol = dict(atol=0.20, rtol=0.04) if self.cuda else dict(atol=2e-5, rtol=2e-4)
                        torch.testing.assert_close(torch.cat(parts, dim=1), full, **tol)

            # Verify gradients flow to step_embeddings and per-step alpha/beta with frozen backbone.
            set_active_loops(model, cfg, 3)
            frozen = {n: p._version for n, p in model.named_parameters() if not p.requires_grad}
            optimizer = optimizer_for(model, cfg)
            model.train()
            target = torch.tensor([3], device=model.device)
            for step in range(2):
                logits = model(ids, use_cache=False).logits[:, -1, :]
                loss = torch.nn.functional.cross_entropy(logits.float(), target)
                loss.backward()
                for idx in cfg["layers"]:
                    ad = model.model.layers[idx].alrn_adapter
                    self.assertTrue(torch.isfinite(ad.alpha.grad).all() and ad.alpha.grad.count_nonzero().item() == 3)
                    self.assertTrue(torch.isfinite(ad.beta.grad).all() and ad.beta.grad.count_nonzero().item() == 3)
                    self.assertTrue(torch.isfinite(ad.up.weight.grad).all() and ad.up.weight.grad.count_nonzero().item() > 0)
                    if step == 1:
                        self.assertTrue(torch.isfinite(ad.step_embeddings.grad).all())
                        self.assertGreater(ad.step_embeddings.grad.count_nonzero().item(), 0)
                        self.assertGreater(ad.down.weight.grad.count_nonzero().item(), 0)
                optimizer.step()
                optimizer.zero_grad()
            self.assertEqual(frozen, {n: p._version for n, p in model.named_parameters() if not p.requires_grad})
            stats = gate_stats(model, cfg)
            self.assertEqual(len(stats["0"]["beta"]), 3)
            self.assertEqual(len(stats["0"]["step_emb_norms"]), 3)
        finally:
            detach(model, cfg)

    def test_phase1_anchor_kl_and_retention(self):
        model, cfg = self.model, {**self.tiny_v4, "gate_type": "rezero_tanh"}
        attach(model, cfg, "alrn_kvshare")
        try:
            row = {"id": "anchor-0", "tokens": [7, 9, 4, 11, 32, 15, 25, 16]}
            with torch.no_grad():
                kl0, _ = phase1.anchor_kl_and_nll(model, row)
            self.assertAlmostEqual(kl0.item(), 0.0, places=5)
            with torch.no_grad():
                model.model.layers[0].alrn_adapter.beta.fill_(0.5)
                model.model.layers[0].alrn_adapter.up.weight.fill_(0.2)
            kl1, nll1 = phase1.anchor_kl_and_nll(model, row)
            self.assertGreater(kl1.item(), 0.0)
            self.assertTrue(torch.isfinite(nll1))
            self.assertTrue(model.model.layers[0].alrn_adapter.enabled)
        finally:
            detach(model, cfg)

    def test_exploratory_selection_and_cot_comparison(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            cfg = {**CFG_V3, "work_dir": work, "layers": [0, 2]}
            (work / "data").mkdir(parents=True)
            manifest_path = work / "data" / "manifest.json"
            write_json(manifest_path, {"config": identity(cfg), "generator_sha256": file_hash(Path(phase1.__file__).with_name("data.py")), "splits": {}})
            model = tiny_lfm3_model()
            attach(model, cfg, "alrn_kvshare")
            ckpt_dir = work / "solver" / "alrn_kvshare" / "42" / "step-64"
            prov = {
                "config_sha256": digest(identity(cfg)),
                "manifest_sha256": file_hash(manifest_path),
                "phase1_source_sha256": "stale_old_sha",
                "seed": 42,
                "environment": phase1.environment(),
            }
            save_adapter(model, cfg, "alrn_kvshare", ckpt_dir, {**prov, "step": 64})
            write_json(ckpt_dir / "complete.json", {"step": 64, "resume_sha256": "dummy"})
            write_json(work / "solver" / "alrn_kvshare" / "42" / "selected.json", {"step": 64, "provenance": prov})

            with self.assertRaisesRegex(ValueError, "provenance changed"):
                phase1.load_verified_selection(cfg, "alrn_kvshare", 42, allow_source_drift=False)
            loaded = phase1.load_verified_selection(cfg, "alrn_kvshare", 42, allow_source_drift=True)
            self.assertEqual(loaded["checkpoint_phase1_source_sha256"], "stale_old_sha")

            # Tampered adapter weights must still fail even with allow_source_drift=True.
            (ckpt_dir / "adapter.safetensors").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                phase1.load_verified_selection(cfg, "alrn_kvshare", 42, allow_source_drift=True)

        left = {(42, f"c{i}"): {"family": "gsm8k", "depth": None, "correct": True, "thinking_tokens": 200, "seconds": 2.0} for i in range(4)}
        right = {(42, f"c{i}"): {"family": "gsm8k", "depth": None, "correct": i < 3, "thinking_tokens": 400, "seconds": 4.0} for i in range(4)}
        cmp_res = compare_cot(CFG_V3, left, right)
        self.assertEqual(cmp_res["both_correct"]["n"], 3)
        self.assertAlmostEqual(cmp_res["both_correct"]["thinking_reduction"], 0.5)
        self.assertEqual(cmp_res["wins"], 1)
        self.assertEqual(cmp_res["losses"], 0)


class RecoveryAndControlTests(unittest.TestCase):
    def test_teacher_finalizes_recovered_quota_without_loading_model(self):
        with TemporaryDirectory() as tmp:
            cfg = {**CFG, "work_dir": Path(tmp)}
            root = cfg["work_dir"] / "teacher"
            target = root / "target.pt"
            root.mkdir()
            target.touch()
            targets = [{"file": target.name, "sha256": file_hash(target), "index": i} for i in range(640)]
            write_json(root / "progress.json", {"provenance": {}, "examined": 640, "targets": targets})
            with (patch("alrn.latent.distill.split_rows", return_value=[None] * 641),
                  patch("alrn.latent.distill.load_model") as load):
                finished = teacher_targets(cfg, None, None, {})
            load.assert_not_called()
            self.assertTrue(finished["eligible"])
            self.assertEqual(len(finished["targets"]), 640)

    def test_budget_preserves_evaluation_reserve(self):
        with TemporaryDirectory() as tmp:
            cfg = {**CFG_V3, "work_dir": Path(tmp), "gpu_hours": 10, "evaluation_reserve": 0.25}
            write_json(cfg["work_dir"] / "budget.json", {
                "entries": [
                    {"stage": "smoke", "allowance": 1800, "seconds": 1800},
                    {"stage": "sensitivity", "allowance": 3600, "seconds": 1800},
                    {"stage": "train", "allowance": 23400, "seconds": 23400},
                ]
            })
            # Total capacity = 36000s; 25% eval reserve = 9000s; non_eval_cap = 27000s.
            # non_eval_elapsed = 1800 + 1800 + 23400 = 27000s -> train gets 0, eval still has 9000s.
            with self.assertRaises(TimeoutError):
                with Budget(cfg, "train"):
                    pass
            eval_budget = Budget(cfg, "evaluation")
            self.assertAlmostEqual(eval_budget.entry["allowance"], 9000.0, places=3)

    @unittest.skipUnless(find_spec("trl"), "Requires the GRPO environment")
    def test_grpo_restores_summary_from_complete_checkpoint_and_checks_lineage(self):
        from alrn.latent.grpo import pick_branch_checkpoint, publish_branch_metrics, selection_steps

        self.assertEqual(list(selection_steps()), [128, 192, 256])
        candidates = [
            {"step": 128, "eligible": True, "accuracy": 0.70, "correct_median_thinking": 300},
            {"step": 192, "eligible": True, "accuracy": 0.78, "correct_median_thinking": 420},
            {"step": 256, "eligible": True, "accuracy": 0.72, "correct_median_thinking": 250},
        ]
        self.assertEqual(pick_branch_checkpoint(candidates, penalty=False)["step"], 192)
        self.assertEqual(pick_branch_checkpoint(candidates, penalty=True)["step"], 256)

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            checkpoint = path / "checkpoint-1"
            signature = {"source_sha256": "original"}
            write_json(checkpoint / "manifest.json", signature)
            write_json(checkpoint / "trainer_state.json", {"log_history": [{"step_time": 1.0}]})
            write_json(path / "rollout-groups/000.json", {"all_wrong": False})
            write_json(checkpoint / "complete.json", {"step": 1, "measurements": {"resumed_at": 0},
                       "sha256": {p.name: file_hash(p) for p in checkpoint.iterdir()}})
            publish_branch_metrics(path, checkpoint, signature)
            self.assertEqual(read_json(path / "metrics.json")["step_seconds"], [1.0])
            with self.assertRaisesRegex(ValueError, "provenance changed"):
                publish_branch_metrics(path, checkpoint, {"source_sha256": "different"})


class KnockoutTests(unittest.TestCase):
    def test_removes_only_second_mlp_and_zeroes_gate(self):
        class Norm(nn.Module):
            def __init__(self, width, eps=1e-5):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(width))
                self.variance_epsilon = eps

            def forward(self, x):
                return x

        class Layer(nn.Module):
            use_sandwich_norm = False
            is_attention_layer = False

            def __init__(self):
                super().__init__()
                self.operator_norm = nn.Identity()
                self.ffn_norm = Norm(2)
                self.feed_forward = nn.Identity()

            def conv(self, hidden_states, **kwargs):
                return hidden_states

            def forward(self, hidden_states, *args, **kwargs):
                return 4 * hidden_states

        model = nn.Module()
        model.model = nn.Module()
        layer = Layer()
        model.model.layers = nn.ModuleList([layer])
        attach(model, {**CFG, "layers": [0], "beta_logit": 0.0}, "alrn")
        x = torch.ones(1, 1, 2)
        calls = []
        with layer.feed_forward.register_forward_hook(lambda *args: calls.append(1)):
            torch.testing.assert_close(layer(x), 5 * x)
            self.assertEqual(len(calls), 2)
            layer.alrn_adapter.second_pass = False
            torch.testing.assert_close(layer(x), 3.5 * x)
            self.assertEqual(len(calls), 3)
            layer.alrn_adapter.second_pass = True
            layer.alrn_adapter.zero_branch = True
            torch.testing.assert_close(layer(x), 4 * x)

        detach(model, {"layers": [0]})
        attach(model, {**CFG, "layers": [0], "beta_logit": 0.0}, "identity")
        self.assertFalse(layer.alrn_adapter.second_pass)
        self.assertTrue(layer.alrn_adapter.alpha.requires_grad)
        torch.testing.assert_close(layer(x), 3.5 * x)


class StateGatedV5Tests(unittest.TestCase):
    def test_state_gated_init_and_per_token_mobility(self):
        self.assertEqual(adapter_identity(CFG_V4, "alrn_kvshare").get("gate_mode"), None)
        self.assertEqual(adapter_identity(CFG_V5, "alrn_kvshare").get("gate_mode"), "state_gated")

        model = tiny_lfm3_model()
        tiny_v5 = {**CFG_V5, "rank": 4, "layers": [0, 2]}
        attach(model, tiny_v5, "alrn_kvshare")
        try:
            ad = model.model.layers[0].alrn_adapter
            self.assertEqual(ad.beta.ndim, 0)
            self.assertIsNotNone(ad.gate_proj)
            self.assertEqual(float(ad.gate_proj.weight.norm().item()), 0.0)
            expected_beta = torch.sigmoid(torch.tensor(CFG_V5["beta_logit"])).item()
            normed = ad._normed_state(torch.randn(1, 3, 32), 0)
            betas = ad.gate_beta(0, normed)
            self.assertEqual(betas.shape, (1, 3, 1))
            torch.testing.assert_close(betas, torch.full((1, 3, 1), expected_beta), atol=1e-6, rtol=1e-6)

            # Train gate_proj + beta on two distinct token states: stop -> 0, go -> 1.
            optimizer = optimizer_for(model, tiny_v5)
            gate_group = next(g for g in optimizer.param_groups if any(p is ad.beta for p in g["params"]))
            proj_group = next(g for g in optimizer.param_groups if any(p is ad.gate_proj.weight for p in g["params"]))
            self.assertAlmostEqual(gate_group["lr"], tiny_v5["gate_lr"])
            self.assertAlmostEqual(proj_group["lr"], tiny_v5["learning_rate"])

            torch.manual_seed(7)
            base_vec = torch.randn(32)
            x_pair = torch.stack([base_vec, -base_vec], dim=0).unsqueeze(0)
            for _ in range(600):
                optimizer.zero_grad()
                b = ad.gate_beta(0, ad._normed_state(x_pair, 0)).squeeze(-1)
                loss = b[0, 0] + (1.0 - b[0, 1])
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                final_b = ad.gate_beta(0, ad._normed_state(x_pair, 0)).squeeze(-1)
            self.assertLess(final_b[0, 0].item(), 0.1)
            self.assertGreater(final_b[0, 1].item(), 0.5)
            self.assertIn("gate_proj_norm", gate_stats(model, tiny_v5)["0"])
        finally:
            detach(model, tiny_v5)

    def test_state_gated_anchor_beta_grad_with_checkpointing(self):
        model = tiny_lfm3_model()
        tiny_v5 = {**CFG_V5, "rank": 4, "layers": [0, 2]}
        attach(model, tiny_v5, "alrn_kvshare")
        try:
            model.activation_checkpointing_enable({"use_reentrant": False})
            model.train()
            set_active_loops(model, tiny_v5, 4)
            row = {"id": "anchor-0", "tokens": [7, 9, 4, 11, 32, 15, 25, 16]}
            kl_loss, nll, beta_mean, beta_steps = phase1.anchor_kl_nll_and_beta(model, row, keep_grad=True)
            self.assertIsNone(beta_steps)
            self.assertIsNotNone(beta_mean)
            self.assertTrue(torch.isfinite(kl_loss) and torch.isfinite(nll))
            loss = 0.25 * kl_loss + 0.05 * beta_mean
            loss.backward()
            for idx in tiny_v5["layers"]:
                ad = model.model.layers[idx].alrn_adapter
                self.assertEqual(ad.last_step_betas, [])
                self.assertFalse(ad.record_gates)
                self.assertIsNotNone(ad.gate_proj.weight.grad)
                self.assertTrue(torch.isfinite(ad.gate_proj.weight.grad).all())
                self.assertGreater(ad.gate_proj.weight.grad.count_nonzero().item(), 0)
            self.assertTrue(any(getattr(m, "gradient_checkpointing", False) for m in model.modules()))
        finally:
            detach(model, tiny_v5)

    def test_overshoot_schedule_deterministic(self):
        rows = list(islice(stream(CFG_V5, "train", 42), 20))
        first = [phase1._train_loops(CFG_V5, 42, 7, r, "state") for r in rows]
        second = [phase1._train_loops(CFG_V5, 42, 7, r, "state") for r in rows]
        self.assertEqual(first, second)
        self.assertIn(1, first)
        self.assertTrue(any(t > 1 for t in first))
        self.assertTrue(all(1 <= t <= CFG_V5["train_max_loops"] for t in first))

        multi = [phase1._train_loops(CFG_V5, 42, 7, r, "multi") for r in rows]
        for r, t in zip(rows, multi):
            need = min(CFG_V5["max_extra_loops"], r["depth"] - 1)
            self.assertGreaterEqual(t, need)
            self.assertLessEqual(t, CFG_V5["train_max_loops"])
        self.assertTrue(any(t > min(CFG_V5["max_extra_loops"], r["depth"] - 1) for r, t in zip(rows, multi)))


class HardRouterV6Tests(unittest.TestCase):
    def test_router_stop_grad_and_optimizer_group(self):
        self.assertIsNone(adapter_identity(CFG_V4, "alrn_kvshare").get("router_mode"))
        self.assertIsNone(adapter_identity(CFG_V5, "alrn_kvshare").get("router_mode"))
        self.assertEqual(adapter_identity(CFG_V6, "alrn_kvshare").get("router_mode"), "layer6_hard")

        model = tiny_lfm3_model()
        tiny_v6 = {**CFG_V6, "rank": 4, "layers": [0, 2]}
        attach(model, tiny_v6, "alrn_kvshare")
        try:
            router = get_router(model, tiny_v6)
            self.assertIsNotNone(router)
            self.assertIsNone(model.model.layers[2].alrn_adapter.router)
            optimizer = optimizer_for(model, tiny_v6)
            self.assertEqual(len(optimizer.param_groups), 3)
            router_group = next(g for g in optimizer.param_groups if any(p is router.run_head.weight for p in g["params"]))
            self.assertAlmostEqual(router_group["lr"], tiny_v6["router_lr"])
            self.assertAlmostEqual(router_group["weight_decay"], tiny_v6["router_weight_decay"])

            model.activation_checkpointing_enable({"use_reentrant": False})
            model.train()
            ids = torch.tensor([[7, 9, 4, 11, 32, 15, 25, 16]])
            with capture_router_features(model) as box:
                _ = model(ids, use_cache=False).logits
                z6 = box["z6"]
            loss = phase1._router_loss(router, z6, pos_indices=[0, 7], target_run=1.0, target_multi=1.0, target_extra=2.0)
            loss.backward()
            for name, param in router.named_parameters():
                self.assertIsNotNone(param.grad, msg=name)
                self.assertTrue(torch.isfinite(param.grad).all(), msg=name)
            for idx in tiny_v6["layers"]:
                ad = model.model.layers[idx].alrn_adapter
                self.assertTrue(ad.up.weight.grad is None or ad.up.weight.grad.count_nonzero().item() == 0)
                self.assertTrue(ad.down.weight.grad is None or ad.down.weight.grad.count_nonzero().item() == 0)
                self.assertTrue(ad.beta.grad is None or ad.beta.grad.count_nonzero().item() == 0)
                self.assertTrue(ad.alpha.grad is None or ad.alpha.grad.count_nonzero().item() == 0)
        finally:
            detach(model, tiny_v6)

    def test_router_hard_early_exit_skips_pass2_when_zero(self):
        model = tiny_lfm3_model()
        ids = torch.tensor([[7, 9, 4, 11, 32, 15, 25, 16]])
        with torch.no_grad():
            base_logits = model(ids, use_cache=False).logits
        tiny_v6 = {**CFG_V6, "rank": 4, "layers": [0, 2]}
        attach(model, tiny_v6, "alrn_kvshare")
        try:
            router = get_router(model, tiny_v6)
            with torch.no_grad():
                router.run_head.bias.fill_(-10.0)
                for idx in tiny_v6["layers"]:
                    model.model.layers[idx].alrn_adapter.up.weight.normal_(0.0, 0.1)
            set_use_router(model, tiny_v6, True)
            calls = Counter()
            hooks = []
            for idx in tiny_v6["layers"]:
                layer = model.model.layers[idx]
                hooks.append(layer.self_attn.q_proj.register_forward_hook(lambda *_, k=(idx, "q"): calls.update([k])))
                hooks.append(layer.feed_forward.register_forward_hook(lambda *_, k=(idx, "mlp"): calls.update([k])))
            try:
                with torch.no_grad():
                    routed_logits = model(ids, use_cache=False).logits
            finally:
                for h in hooks:
                    h.remove()
            for idx in tiny_v6["layers"]:
                self.assertEqual(calls[idx, "q"], 1)
                self.assertEqual(calls[idx, "mlp"], 1)
            torch.testing.assert_close(routed_logits, base_logits, atol=0.0, rtol=0.0)
        finally:
            detach(model, tiny_v6)

    def test_router_mixed_per_token_loops_prefill_matches_incremental_cpu(self):
        model = tiny_lfm3_model()
        ids = torch.tensor([[7, 9, 4, 11, 32, 15, 25, 16]])
        tiny_v6 = {**CFG_V6, "rank": 4, "layers": [0, 2]}
        attach(model, tiny_v6, "alrn_kvshare")
        try:
            router = get_router(model, tiny_v6)
            with torch.no_grad():
                torch.manual_seed(11)
                for idx in tiny_v6["layers"]:
                    model.model.layers[idx].alrn_adapter.up.weight.normal_(0.0, 0.1)
                router.run_head.weight.normal_(0.0, 0.5)
                router.multi_head.weight.normal_(0.0, 0.5)
                router.extra_head.weight.normal_(0.0, 0.5)
                router.extra_head.bias.fill_(2.0)
            set_use_router(model, tiny_v6, True)
            with torch.no_grad():
                with record_router_decisions(model) as recorded:
                    full = model(ids, use_cache=False).logits
                self.assertGreaterEqual(len(set(recorded[0].reshape(-1).tolist())), 3)
                prefix = model(ids[:, :5], use_cache=True)
                parts = [prefix.logits]
                for pos in range(5, ids.shape[1]):
                    parts.append(model(ids[:, pos:pos + 1], past_key_values=prefix.past_key_values, use_cache=True).logits)
                self.assertEqual(prefix.past_key_values.get_seq_length(0), ids.shape[1])
                torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=2e-5, rtol=2e-4)
        finally:
            detach(model, tiny_v6)

    def test_cot_anchor_row_formatting(self):
        tokenizer = tokenizer_for(CFG_V6)
        row = {
            "id": "gsm-ex",
            "prompt": "Alice has 3 apples and buys 2 more. How many apples does Alice have?",
            "solution": "She starts with 3 apples and adds 2, giving <<3+2=5>>5.\n#### 5",
            "answer": "5",
        }
        anc = phase1._cot_anchor_row(tokenizer, row)
        self.assertEqual(anc["family"], "cot_anchor")
        self.assertLessEqual(len(anc["tokens"]), 256)
        self.assertEqual(anc["tokens"][-1], tokenizer.eos_token_id)
        self.assertIn(tokenizer.convert_tokens_to_ids("<think>"), anc["tokens"])
        self.assertIn(tokenizer.convert_tokens_to_ids("</think>"), anc["tokens"])
        self.assertGreaterEqual(anc["cot_start"], 0)
        self.assertLess(anc["cot_start"], len(anc["tokens"]) - 1)
