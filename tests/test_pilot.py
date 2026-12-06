from collections import Counter, defaultdict
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, set_seed

from alrn import train as training
from alrn.common import config, digest, identity, read_json, read_rows, write_json
from alrn.data import (SPLITS, pointer_states, state_states, synthetic, tokenizer_for,
                       training_example)
from alrn.evaluate import generate, generation_kwargs, grade, result_group
from alrn.model import adapter_parameters, attach, detach, load_adapter, load_model, require_gpu, save_adapter
from alrn.report import comparison, decide
from alrn.train import answer_loss, optimizer_for

CFG = config(Path(__file__).resolve().parents[1] / "pilot.toml")


class DataTests(unittest.TestCase):
    def test_locked_synthetic_design(self):
        seen = set()
        pools = defaultdict(set)
        previous = set()
        for split, expected in zip(SPLITS, (2000, 240, 600, 200)):
            rows = list(synthetic(CFG, split, seen))
            self.assertEqual(len(rows), expected)
            self.assertEqual(len({r["id"] for r in rows}), expected)
            for row in rows:
                family, depth = row["family"], row["depth"]
                self.assertNotIn(row["hash"], previous)
                previous.add(row["hash"])
                self.assertEqual(digest(row["prompt"]), row["prompt_hash"])
                if family == "pointer":
                    states = pointer_states(row["problem"], row["start"], depth)
                    self.assertEqual(len(row["problem"]), 12)
                    self.assertEqual(row["answer"], states[-1])
                else:
                    states = state_states(row["problem"], int(row["start"]), depth)
                    pools[split, depth].add(tuple(op for op, _ in row["problem"][:depth]))
                    self.assertEqual(len(row["problem"]), 8)
                    self.assertEqual(row["answer"], f"{states[-1]:02}")
                self.assertEqual(row["states"], states)
            counts = Counter((r["family"], r["depth"]) for r in rows)
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        for depth in (2, 4, 6):
            groups = [pools[split, depth] for split in SPLITS[:3]]
            self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))

    def test_tokenizer_labels(self):
        tokenizer = tokenizer_for(CFG)
        for answer in ("00", "96", "AB", "ZX", "-12000"):
            example = training_example(tokenizer, "Give the final answer.", answer)
            labels = example["labels"]
            self.assertEqual(tokenizer.decode([x for x in labels if x != -100]), answer + tokenizer.eos_token)
            self.assertTrue(tokenizer.decode(example["input_ids"][:next(i for i, x in enumerate(labels)
                                                                        if x != -100)]).endswith("<think></think>"))
            self.assertEqual(labels[-1], -100)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.full = os.environ.get("ALRN_FULL_MODEL") == "1"
        cls.cuda = cls.full or os.environ.get("ALRN_TEST_CUDA") == "1"
        if cls.cuda:
            require_gpu()
        cls.cfg = deepcopy(CFG)
        if cls.full:
            cls.model = load_model(cls.cfg, "b0").eval()
        else:
            cls.cfg.update(rank=4, layers=[0, 1, 2, 3])
            config = AutoConfig.from_pretrained(
                CFG["model"], revision=CFG["revision"], code_revision=CFG["revision"], trust_remote_code=True,
            )
            config.hidden_size = 32
            config.intermediate_size = 64
            config.num_attention_heads = 4
            config.num_key_value_heads = 2
            config.head_dim = 8
            if not cls.cuda:
                config.vocab_size = 128
                config.bos_token_id, config.eos_token_id, config.pad_token_id = 0, 1, 2
            config.layer_types = ["full_attention", "conv", "sliding_attention", "conv"]
            config.num_hidden_layers = len(config.layer_types)
            config.sliding_window = 4
            set_seed(42)
            cls.model = AutoModelForCausalLM.from_config(
                config, trust_remote_code=True, attn_implementation="sdpa",
                dtype=torch.bfloat16 if cls.cuda else torch.float32,
            ).to("cuda" if cls.cuda else "cpu").eval()
        cls.ids = torch.tensor([[7, 9, 4, 11, 32, 15, 25, 16]], device=cls.model.device)

    def test_accelerate_resume_replays_next_epoch(self):
        if self.cuda:
            self.skipTest("Resume replay uses the small CPU decoder")

        def setup(cfg, variant, seed):
            set_seed(seed)
            model = attach(deepcopy(self.model), cfg, variant)
            model.activation_checkpointing_enable({"use_reentrant": False})
            return model, optimizer_for(model, cfg)

        samples = [
            dict(input_ids=[4, 7, 9, i, 2], attention_mask=[1] * 5, labels=[-100, -100, -100, i, 2])
            for i in range(12, 17)
        ]
        sample_ids = [str(i) for i in range(len(samples))]
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"ACCELERATE_USE_CPU": "true"}):
            variants = {}
            for name in ("resumed", "uninterrupted"):
                cfg = {**self.cfg, "work_dir": Path(temp) / name, "epochs": 2, "batch_size": 2}
                write_json(cfg["work_dir"] / "smoke.json", {
                    "config": identity(cfg), "environment": {}, "approved_max_length": 256,
                })

                def interrupt(path, value):
                    write_json(path, value)
                    if path.name == "complete.json" and value["epoch"] == 1:
                        raise InterruptedError("test interruption after committed epoch")

                with patch.multiple(training, require_gpu=lambda: None, setup_training=setup,
                                    environment=lambda: {}, load_split=lambda *a, **kw: samples,
                                    dataset=lambda *a: (samples, sample_ids)):
                    if name == "resumed":
                        with patch.object(training, "write_json", side_effect=interrupt):
                            with self.assertRaises(InterruptedError):
                                training.train(cfg, "alrn", 42)
                    training.train(cfg, "alrn", 42)
                    path = training.run_root(cfg) / "train" / "alrn" / "42" / "epoch-2"
                    variants[name] = read_json(path / "manifest.json")
            self.assertEqual(variants["resumed"], variants["uninterrupted"])

    def test_original_bypass_prefix_cache_and_mixer_call_counts(self):
        model, ids = self.model, self.ids
        with torch.no_grad():
            reference = model(ids, use_cache=False, logits_to_keep=1).logits
            for variant, mlp_calls in (("b3", 1), ("alrn", 2)):
                with self.subTest(variant=variant):
                    if variant == "alrn":
                        # Restore the original bound methods before mounting the second variant.
                        detach(model, self.cfg)
                    attach(model, self.cfg, variant)
                    layers = [model.model.layers[i] for i in self.cfg["layers"]]
                    for layer in layers:
                        layer.alrn_adapter.enabled = False
                    bypass = model(ids, use_cache=False, logits_to_keep=1).logits
                    torch.testing.assert_close(bypass, reference, rtol=0, atol=0)
                    calls = Counter()
                    hooks = []
                    for index, layer in enumerate(layers):
                        layer.alrn_adapter.enabled = True
                        mixer = layer.self_attn if layer.is_attention_layer else layer.conv
                        for name, module in (("mixer", mixer), ("mlp", layer.feed_forward)):
                            hooks.append(module.register_forward_hook(
                                lambda *_, key=(index, name): calls.update([key]),
                            ))
                    try:
                        full = model(ids, use_cache=False).logits
                    finally:
                        for hook in hooks:
                            hook.remove()
                    for index in range(len(layers)):
                        self.assertEqual(calls[index, "mixer"], 1)
                        self.assertEqual(calls[index, "mlp"], mlp_calls)
                    prefix = model(ids[:, :6], use_cache=True)
                    parts = [prefix.logits]
                    for index in range(6, ids.shape[1]):
                        next_token = model(ids[:, index:index + 1], past_key_values=prefix.past_key_values,
                                           use_cache=True)
                        parts.append(next_token.logits)
                    tolerance = dict(atol=0.20, rtol=0.04) if self.cuda else dict(atol=2e-6, rtol=2e-5)
                    prefix_without_cache = model(ids[:, :6], use_cache=False).logits
                    torch.testing.assert_close(prefix_without_cache, full[:, :6], **tolerance)
                    torch.testing.assert_close(prefix.logits, full[:, :6], **tolerance)
                    torch.testing.assert_close(torch.cat(parts, dim=1), full, **tolerance)
        detach(model, self.cfg)

    def test_gradients_frozen_backbone_and_adapter_reload(self):
        model, ids = self.model, self.ids
        for variant in ("b3", "alrn"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                attach(model, self.cfg, variant)
                model.train()
                model.config.use_cache = False
                model.activation_checkpointing_enable({"use_reentrant": False})
                params = adapter_parameters(model)
                frozen = {name: param._version for name, param in model.named_parameters() if not param.requires_grad}
                optimizer = optimizer_for(model, self.cfg)
                labels = torch.full_like(ids, -100)
                labels[:, -2:] = ids[:, -2:]
                batch = dict(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids))
                for step in range(2):
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cuda):
                        loss = answer_loss(model, batch)
                    loss.backward()
                    self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in params.values()))
                    self.assertTrue(any(p.grad.count_nonzero().item() for key, p in params.items() if ".up." in key))
                    self.assertEqual(any(p.grad.count_nonzero().item() for key, p in params.items() if ".down." in key),
                                     step == 1)
                    optimizer.step()
                    optimizer.zero_grad()
                self.assertEqual(frozen, {name: param._version for name, param in model.named_parameters()
                                          if not param.requires_grad})
                model.eval()
                with torch.no_grad():
                    expected = model(ids, use_cache=False).logits
                    path = Path(directory)
                    save_adapter(model, self.cfg, variant, path, {})
                    for param in params.values():
                        param.zero_()
                    with self.assertRaises(ValueError):
                        load_adapter(model, {**self.cfg, "rank": 1}, variant, path)
                    load_adapter(model, self.cfg, variant, path)
                    torch.testing.assert_close(model(ids, use_cache=False).logits, expected, rtol=0, atol=0)
                model.activation_checkpointing_disable()
                detach(model, self.cfg)

    def test_timed_generation_with_pinned_template_and_cache(self):
        if not self.cuda:
            self.skipTest("Timed generation requires CUDA")
        tokenizer = tokenizer_for(CFG)
        generation = generation_kwargs(CFG, tokenizer, 4)
        row = dict(id="fixture", prompt="Give the two-digit answer for 2 + 3.",
                   family="state", depth=2, answer="05")
        expected = ("eos", "token_cap")
        for variant in ("b3", "alrn"):
            attach(self.model, self.cfg, variant)
            try:
                result = generate(self.model.eval(), tokenizer, row, generation)
                self.assertIn(result["stop_reason"], expected)
                self.assertGreater(result["seconds"], 0)
                self.assertLessEqual(result["output_tokens"], 4)
            finally:
                detach(self.model, self.cfg)


class EvaluationTests(unittest.TestCase):
    def test_evaluation_journal_resumes_without_regenerating_finished_cases(self):
        cfg = generation_kwargs(CFG, tokenizer_for(CFG), 4)
        provenance = {"variant": "b0", "seed": None, "split": "test", "mode": "short"}
        rows = [{"id": f"case-{i}"} for i in range(5)]
        measured = []

        def fake_generate(model, tokenizer, row, generation):
            measured.append(row["id"])
            if len(measured) == 5:
                raise InterruptedError("test interruption after one committed result")
            return {"id": row["id"]}

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            with patch("alrn.evaluate.generate", side_effect=fake_generate):
                with self.assertRaises(InterruptedError):
                    result_group(path, provenance, None, None, rows, cfg)
                measured.clear()
                measured.extend(["previous invocation"] * 5)
                result_group(path, provenance, None, None, rows, cfg)
                # Three warm-up calls run before resumed measurements.
                self.assertEqual(measured[8:], [row["id"] for row in rows[1:]])
                self.assertEqual([row["id"] for row in read_rows(path / "results.jsonl")],
                                 [row["id"] for row in rows])
                with self.assertRaises(ValueError):
                    result_group(path, {**provenance, "seed": 42}, None, None, rows, cfg)

    def test_deterministic_format(self):
        self.assertEqual(grade("pointer", "steps\n</think>AB", True), ("AB", "eos"))
        self.assertEqual(grade("state", "steps\n</think>03", True), ("03", "eos"))
        self.assertEqual(grade("gsm8k", r"steps</think>\boxed{1,200}", True), ("1200", "eos"))
        for text in ("05", "</think>97", "</think>5", "</think>05 and 06", "</think>05</think>"):
            self.assertIsNone(grade("state", text, True)[0])
        self.assertEqual(grade("state", "</think>05", False), (None, "token_cap"))

    def test_paired_bootstrap_and_gates(self):
        values = np.array([[0, 13, 0.5], [0, 14, 0.6], [0, 15, 0.7], [0, 16, 0.8]])
        better = values + np.array([1, -2, -0.1])
        result = comparison({"b0": values, "b3": values, "alrn": better}, [[0, 1], [2, 3]], 256, 42)
        self.assertEqual(result["comparisons"]["alrn-b3"]["accuracy"]["ci95"], [1, 1])
        self.assertTrue(decide(result, result)["reasoning_pass"])
        self.assertTrue(decide(result, result)["efficiency_pass"])


if __name__ == "__main__":
    unittest.main()
