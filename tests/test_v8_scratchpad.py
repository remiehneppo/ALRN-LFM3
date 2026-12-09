import os
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from alrn.latent.v8_infer import load_for_inference
from alrn.latent.v8_scratchpad import (
    V8_DEFAULT_LAYERS,
    _extract_prompt_mask,
    attach_v8,
    bypass_v8,
    clear_v8_cache,
    detach_v8,
    load_v8,
    save_v8,
    set_v8_gate_scale,
    set_v8_loops,
    set_v8_reset_step,
    v8_gate_stats,
    v8_parameters,
    v8_prompt_context,
    v8_slot_hooks,
)

MODEL_ID = "LiquidAI/LFM3-1.7B"
REVISION = "1da06bec6a819da10b54c67e5c90972b46d81871"


class TestV8MaskCPU(unittest.TestCase):
    def test_bool_4d_mask_converts_false_to_negative_inf(self):
        # Batch=2, prompt_len=4; example 0 has left pad at pos 0, example 1 has no pad.
        bool_mask = torch.ones((2, 1, 6, 6), dtype=torch.bool)
        bool_mask[0, 0, :, 0] = False
        out = _extract_prompt_mask(bool_mask, prompt_len=4, batch_size=2, device="cpu", dtype=torch.float32)
        self.assertEqual(tuple(out.shape), (2, 1, 1, 4))
        self.assertLess(float(out[0, 0, 0, 0].item()), -1e30)
        self.assertEqual(float(out[0, 0, 0, 1].item()), 0.0)
        self.assertTrue(torch.all(out[1, 0, 0, :] == 0.0))

    def test_bool_2d_mask_converts_false_to_negative_inf(self):
        mask_2d = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 0]], dtype=torch.long)
        out = _extract_prompt_mask(mask_2d, prompt_len=4, batch_size=2, device="cpu", dtype=torch.float32)
        self.assertLess(float(out[0, 0, 0, 0].item()), -1e30)
        self.assertEqual(float(out[0, 0, 0, 3].item()), 0.0)
        self.assertTrue(torch.all(out[1, 0, 0, :] == 0.0))


@unittest.skipUnless(
    os.environ.get("ALRN_TEST_CUDA") == "1" and torch.cuda.is_available(),
    "Set ALRN_TEST_CUDA=1 on a CUDA machine to run LFM3 v8 scratchpad tests",
)
class TestV8ScratchpadCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
        cls.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            code_revision=REVISION,
            trust_remote_code=True,
            attn_implementation="sdpa",
            dtype=torch.bfloat16,
            device_map={"": "cuda"},
        ).eval()

    def tearDown(self):
        detach_v8(self.model)

    def _encode(self, user_text, comp_text=" Let's solve step by step."):
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        comp_ids = self.tokenizer(comp_text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        return prompt_ids, comp_ids

    def _activate_random_gates(self, seed=42):
        torch.manual_seed(seed)
        with torch.no_grad():
            for idx in V8_DEFAULT_LAYERS:
                sp = self.model.model.layers[idx].v8_scratchpad
                sp.readout_gate.fill_(0.35)
                sp.up.weight.normal_(0.0, 0.02)

    def test_step0_exact_b0_parity(self):
        attach_v8(self.model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=2, rank=32)
        prompt_ids, comp_ids = self._encode("What is 17 * 23? After thinking, give only the final answer.")
        full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
        prompt_len = prompt_ids.shape[1]

        with torch.no_grad():
            with bypass_v8(self.model):
                b0_logits = self.model(input_ids=full_ids, use_cache=False).logits
            with v8_prompt_context(self.model, prompt_len):
                v8_logits = self.model(input_ids=full_ids, use_cache=False).logits

        max_delta = float((v8_logits - b0_logits).abs().max().item())
        self.assertLessEqual(max_delta, 0.25, f"Step-0 v8 diverged from b0: max_delta={max_delta}")
        self.assertTrue(torch.equal(v8_logits.argmax(dim=-1), b0_logits.argmax(dim=-1)))

    def test_prefill_decode_matches_full_sequence_with_active_gates(self):
        torch.manual_seed(42)
        attach_v8(self.model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=2, rank=32)
        self._activate_random_gates(42)

        prompt_ids, comp_ids = self._encode("What is 17 * 23? After thinking, give only the final answer.")
        full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
        prompt_len = prompt_ids.shape[1]
        comp_len = comp_ids.shape[1]

        with torch.no_grad():
            with v8_prompt_context(self.model, prompt_len):
                full_logits = self.model(input_ids=full_ids, use_cache=False).logits

            clear_v8_cache(self.model)
            prefill_out = self.model(input_ids=prompt_ids, use_cache=True)
            pkv = prefill_out.past_key_values
            self.assertEqual(pkv.get_seq_length(V8_DEFAULT_LAYERS[0]), prompt_len)

            step_logits = [prefill_out.logits[:, -1:, :]]
            for step in range(comp_len):
                tok = comp_ids[:, step:step + 1]
                dec_out = self.model(input_ids=tok, past_key_values=pkv, use_cache=True)
                pkv = dec_out.past_key_values
                step_logits.append(dec_out.logits)
            self.assertEqual(pkv.get_seq_length(V8_DEFAULT_LAYERS[0]), prompt_len + comp_len)

            gen_logits = torch.cat(step_logits, dim=1)
            ref_logits = full_logits[:, prompt_len - 1:, :]
            max_delta = float((gen_logits - ref_logits).abs().max().item())
            mean_delta = float((gen_logits - ref_logits).abs().mean().item())

            with bypass_v8(self.model):
                b0_full = self.model(input_ids=full_ids, use_cache=False).logits[:, prompt_len - 1:, :]
                b0_po = self.model(input_ids=prompt_ids, use_cache=True)
                b0_pkv = b0_po.past_key_values
                b0_steps = [b0_po.logits[:, -1:, :]]
                for step in range(comp_len):
                    b0_dec = self.model(input_ids=comp_ids[:, step:step + 1], past_key_values=b0_pkv, use_cache=True)
                    b0_pkv = b0_dec.past_key_values
                    b0_steps.append(b0_dec.logits)
                b0_gen = torch.cat(b0_steps, dim=1)
            b0_max_delta = float((b0_gen - b0_full).abs().max().item())
            b0_mean_delta = float((b0_gen - b0_full).abs().mean().item())

            self.assertLessEqual(max_delta, b0_max_delta + 0.15)
            self.assertLessEqual(mean_delta, b0_mean_delta + 0.01)
            self.assertTrue(torch.equal(gen_logits.argmax(dim=-1), ref_logits.argmax(dim=-1)))
            self.assertGreater(float((ref_logits - b0_full).abs().max().item()), 0.5)

    def test_no_future_leakage_from_completion_into_slots(self):
        attach_v8(self.model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=2, rank=32)
        self._activate_random_gates(7)
        prompt_ids, comp_a = self._encode("Start at 3, add 4, multiply by 2 mod 11.", " First 3+4=7 then 14 mod 11 = 3.")
        _, comp_b = self._encode("Start at 3, add 4, multiply by 2 mod 11.", " Completely different tokens 999 xyz!")
        p_len = prompt_ids.shape[1]

        with torch.no_grad():
            with v8_prompt_context(self.model, p_len), v8_slot_hooks(self.model, capture_all=True) as cap_a:
                logits_a = self.model(input_ids=torch.cat([prompt_ids, comp_a], dim=1), use_cache=False).logits
            with v8_prompt_context(self.model, p_len), v8_slot_hooks(self.model, capture_all=True) as cap_b:
                logits_b = self.model(input_ids=torch.cat([prompt_ids, comp_b], dim=1), use_cache=False).logits

        for key in cap_a:
            if key == "__all__":
                continue
            self.assertTrue(torch.equal(cap_a[key], cap_b[key]), f"Future leakage detected in slots at {key}")
        self.assertTrue(torch.equal(logits_a[:, p_len - 1, :].argmax(-1), logits_b[:, p_len - 1, :].argmax(-1)))

    def test_batched_left_and_right_padding_matches_single(self):
        attach_v8(self.model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=2, rank=32)
        self._activate_random_gates(11)
        p1, c1 = self._encode("Short prompt: 2 + 2?", " 4")
        p2, c2 = self._encode("Much longer prompt with extra words: follow A->B, B->C, C->D starting at A.", " D")
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id

        # 1. Left-padded prompt batch (standard batched generation prefill).
        max_p = max(p1.shape[1], p2.shape[1])
        pad_len = max_p - p1.shape[1]
        p1_left = torch.cat([torch.full((1, pad_len), pad_id, dtype=torch.long, device="cuda"), p1], dim=1)
        batch_p = torch.cat([p1_left, p2], dim=0)
        mask_left = torch.ones_like(batch_p)
        mask_left[0, :pad_len] = 0

        with torch.no_grad():
            single_1 = self.model(input_ids=p1, use_cache=False).logits[:, -1, :]
            single_2 = self.model(input_ids=p2, use_cache=False).logits[:, -1, :]
            batch_out = self.model(input_ids=batch_p, attention_mask=mask_left, use_cache=False).logits[:, -1, :]

        self.assertTrue(torch.equal(batch_out[0].argmax(-1), single_1[0].argmax(-1)))
        self.assertTrue(torch.equal(batch_out[1].argmax(-1), single_2[0].argmax(-1)))

        # 2. Right-padded full-sequence batch with per-example prompt_lens tensor (SFT path).
        s1 = torch.cat([p1, c1], dim=1)
        s2 = torch.cat([p2, c2], dim=1)
        max_s = max(s1.shape[1], s2.shape[1])
        s1_right = torch.cat([s1, torch.full((1, max_s - s1.shape[1]), pad_id, dtype=torch.long, device="cuda")], dim=1)
        s2_right = torch.cat([s2, torch.full((1, max_s - s2.shape[1]), pad_id, dtype=torch.long, device="cuda")], dim=1)
        batch_s = torch.cat([s1_right, s2_right], dim=0)
        mask_right = torch.zeros_like(batch_s)
        mask_right[0, :s1.shape[1]] = 1
        mask_right[1, :s2.shape[1]] = 1
        plens = torch.tensor([p1.shape[1], p2.shape[1]], dtype=torch.long, device="cuda")

        with torch.no_grad():
            with v8_prompt_context(self.model, p1.shape[1]):
                ref_1 = self.model(input_ids=s1, use_cache=False).logits[0, p1.shape[1] - 1:s1.shape[1] - 1]
            with v8_prompt_context(self.model, p2.shape[1]):
                ref_2 = self.model(input_ids=s2, use_cache=False).logits[0, p2.shape[1] - 1:s2.shape[1] - 1]
            with v8_prompt_context(self.model, plens):
                batched_s = self.model(input_ids=batch_s, attention_mask=mask_right, use_cache=False).logits

        self.assertTrue(torch.equal(batched_s[0, p1.shape[1] - 1:s1.shape[1] - 1].argmax(-1), ref_1.argmax(-1)))
        self.assertTrue(torch.equal(batched_s[1, p2.shape[1] - 1:s2.shape[1] - 1].argmax(-1), ref_2.argmax(-1)))

    def test_slot_capture_swap_and_reset_step(self):
        attach_v8(self.model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=2, rank=32)
        self._activate_random_gates(13)
        p_a, _ = self._encode("Start at 3, add 4, multiply by 2 mod 11.")
        p_b, _ = self._encode("Start at 5, add 4, add 1 mod 11.")

        with torch.no_grad():
            with v8_slot_hooks(self.model, capture_keys=[(14, 0)]) as cap_a:
                logits_a = self.model(input_ids=p_a, use_cache=False).logits[:, -1, :]
            with v8_slot_hooks(self.model, capture_keys=[(14, 0)]) as cap_b:
                _ = self.model(input_ids=p_b, use_cache=False)

            # Self-swap (A into A) must match unswapped A exactly.
            with v8_slot_hooks(self.model, swap={(14, 0): cap_a[(14, 0)]}):
                logits_self = self.model(input_ids=p_a, use_cache=False).logits[:, -1, :]
            self.assertTrue(torch.equal(logits_a, logits_self))

            # Donor swap (B into A) must alter A's logits.
            with v8_slot_hooks(self.model, swap={(14, 0): cap_b[(14, 0)]}):
                logits_swapped = self.model(input_ids=p_a, use_cache=False).logits[:, -1, :]
            self.assertGreater(float((logits_swapped - logits_a).abs().max().item()), 0.05)

            # Reset-before-step-1 control must differ from continuous T=2.
            set_v8_reset_step(self.model, 1)
            logits_reset = self.model(input_ids=p_a, use_cache=False).logits[:, -1, :]
            set_v8_reset_step(self.model, None)
            self.assertGreater(float((logits_reset - logits_a).abs().max().item()), 0.05)

    def test_gradient_flow_to_all_v8_parameters_and_captured_slots(self):
        attach_v8(self.model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=2, rank=32)
        self._activate_random_gates(42)

        prompt_ids, comp_ids = self._encode("What is 17 * 23? After thinking, give only the final answer.")
        full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
        prompt_len = prompt_ids.shape[1]

        self.model.zero_grad(set_to_none=True)
        with v8_prompt_context(self.model, prompt_len), v8_slot_hooks(self.model, capture_keys=[(14, 0)]) as cap:
            logits = self.model(input_ids=full_ids, use_cache=False).logits
            aux_loss = cap[(14, 0)].float().pow(2).mean()
        shift_logits = logits[:, prompt_len - 1:-1, :].float()
        shift_labels = full_ids[:, prompt_len:]
        ce_loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1)
        )
        (ce_loss + 0.1 * aux_loss).backward()

        params = v8_parameters(self.model)
        self.assertGreater(len(params), 0)
        for name, param in params.items():
            self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}")
            self.assertGreater(float(param.grad.abs().max().item()), 0.0, f"Zero gradient for {name}")

        for name, param in self.model.named_parameters():
            if ".v8_scratchpad." not in name:
                self.assertIsNone(param.grad, f"Frozen backbone parameter received grad: {name}")

    def test_static_vs_recurrent_and_save_load(self):
        attach_v8(self.model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=2, rank=32)
        self._activate_random_gates(42)

        prompt_ids, comp_ids = self._encode("What is 17 * 23? After thinking, give only the final answer.")
        full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
        prompt_len = prompt_ids.shape[1]

        with torch.no_grad():
            set_v8_loops(self.model, 2)
            with v8_prompt_context(self.model, prompt_len):
                rec_logits = self.model(input_ids=full_ids, use_cache=False).logits[:, prompt_len - 1:, :]
            set_v8_loops(self.model, 0)
            with v8_prompt_context(self.model, prompt_len):
                static_logits = self.model(input_ids=full_ids, use_cache=False).logits[:, prompt_len - 1:, :]
        self.assertGreater(float((rec_logits - static_logits).abs().max().item()), 0.1)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            save_v8(self.model, ckpt, {"tag": "unit-test"})
            for param in v8_parameters(self.model).values():
                with torch.no_grad():
                    param.zero_()
            load_v8(self.model, ckpt)
            stats = v8_gate_stats(self.model)
            self.assertEqual(len(stats), len(V8_DEFAULT_LAYERS))
            self.assertGreater(stats[str(V8_DEFAULT_LAYERS[0])]["readout_gate_abs_mean"], 0.2)

    def test_inference_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            for adaptive in (False, True):
                with self.subTest(adaptive=adaptive):
                    attach_v8(self.model, num_loops=0, adaptive_gate=adaptive)
                    set_v8_gate_scale(self.model, 0.7)
                    save_v8(self.model, ckpt)
                    detach_v8(self.model)
                    self.assertEqual(load_for_inference(self.model, ckpt), 0.7)
                    self.assertEqual(self.model._v8_state["adaptive_gate"], adaptive)
                    detach_v8(self.model)
                    self.assertEqual(load_for_inference(self.model, ckpt, 0.0), 0.0)
                    detach_v8(self.model)

    def test_gate_scale_zero_matches_b0_and_scales_output(self):
        attach_v8(self.model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=0, rank=32)
        self._activate_random_gates(42)
        prompt_ids, comp_ids = self._encode("What is 17 * 23? After thinking, give only the final answer.")
        full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
        prompt_len = prompt_ids.shape[1]

        with torch.no_grad():
            with bypass_v8(self.model):
                b0_logits = self.model(input_ids=full_ids, use_cache=False).logits
            set_v8_gate_scale(self.model, 0.0)
            with v8_prompt_context(self.model, prompt_len):
                zero_logits = self.model(input_ids=full_ids, use_cache=False).logits
            set_v8_gate_scale(self.model, 0.5)
            with v8_prompt_context(self.model, prompt_len):
                half_logits = self.model(input_ids=full_ids, use_cache=False).logits
            set_v8_gate_scale(self.model, 1.0)
            with v8_prompt_context(self.model, prompt_len):
                full_logits = self.model(input_ids=full_ids, use_cache=False).logits

        self.assertLessEqual(float((zero_logits - b0_logits).abs().max().item()), 0.25)
        self.assertTrue(torch.equal(zero_logits.argmax(dim=-1), b0_logits.argmax(dim=-1)))
        self.assertGreater(float((half_logits - b0_logits).abs().max().item()), 0.2)
        self.assertGreater(float((full_logits - half_logits).abs().max().item()), 0.2)

    def test_adaptive_gate_parity_padding_no_leakage_and_grad(self):
        torch.manual_seed(42)
        attach_v8(self.model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=0, rank=32, adaptive_gate=True)

        prompt_ids, comp_ids = self._encode("What is 17 * 23? After thinking, give only the final answer.")
        full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
        prompt_len = prompt_ids.shape[1]
        comp_len = comp_ids.shape[1]

        # 1. Step-0 exact b0 parity with adaptive_gate=True.
        with torch.no_grad():
            with bypass_v8(self.model):
                b0_logits = self.model(input_ids=full_ids, use_cache=False).logits
            with v8_prompt_context(self.model, prompt_len):
                v8_step0 = self.model(input_ids=full_ids, use_cache=False).logits
        self.assertLessEqual(float((v8_step0 - b0_logits).abs().max().item()), 0.25)
        self.assertTrue(torch.equal(v8_step0.argmax(dim=-1), b0_logits.argmax(dim=-1)))

        # Activate readout_gate and prompt_gate_proj with non-zero weights.
        self._activate_random_gates(99)
        with torch.no_grad():
            for idx in V8_DEFAULT_LAYERS:
                sp = self.model.model.layers[idx].v8_scratchpad
                sp.prompt_gate_proj.weight.normal_(0.0, 0.05)
                sp.prompt_gate_proj.bias.uniform_(-0.3, 0.3)

        # 2. Prefill + decode matches full-sequence forward.
        with torch.no_grad():
            with v8_prompt_context(self.model, prompt_len):
                ref_logits = self.model(input_ids=full_ids, use_cache=False).logits[:, prompt_len - 1:, :]
            clear_v8_cache(self.model)
            po = self.model(input_ids=prompt_ids, use_cache=True)
            pkv = po.past_key_values
            steps = [po.logits[:, -1:, :]]
            for s in range(comp_len):
                dec = self.model(input_ids=comp_ids[:, s:s + 1], past_key_values=pkv, use_cache=True)
                pkv = dec.past_key_values
                steps.append(dec.logits)
            gen_logits = torch.cat(steps, dim=1)
        self.assertTrue(torch.equal(gen_logits.argmax(dim=-1), ref_logits.argmax(dim=-1)))

        # 3. Anti-future-leakage: different completion must not affect prompt-boundary logit.
        _, comp_alt = self._encode("What is 17 * 23? After thinking, give only the final answer.", " Totally different 999!")
        with torch.no_grad():
            with v8_prompt_context(self.model, prompt_len):
                alt_first = self.model(input_ids=torch.cat([prompt_ids, comp_alt], dim=1), use_cache=False).logits[:, prompt_len - 1, :]
        self.assertTrue(torch.equal(alt_first.argmax(dim=-1), ref_logits[:, 0, :].argmax(dim=-1)))

        # 4. Left-padded and right-padded batches match single-example forwards.
        p1, c1 = self._encode("Short prompt: 2 + 2?", " 4")
        p2, c2 = self._encode("Much longer prompt with extra words: follow A->B, B->C, C->D starting at A.", " D")
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        max_p = max(p1.shape[1], p2.shape[1])
        pad_len = max_p - p1.shape[1]
        p1_left = torch.cat([torch.full((1, pad_len), pad_id, dtype=torch.long, device="cuda"), p1], dim=1)
        batch_p = torch.cat([p1_left, p2], dim=0)
        mask_left = torch.ones_like(batch_p)
        mask_left[0, :pad_len] = 0
        with torch.no_grad():
            s1_out = self.model(input_ids=p1, use_cache=False).logits[:, -1, :]
            s2_out = self.model(input_ids=p2, use_cache=False).logits[:, -1, :]
            b_out = self.model(input_ids=batch_p, attention_mask=mask_left, use_cache=False).logits[:, -1, :]
        self.assertTrue(torch.equal(b_out[0].argmax(-1), s1_out[0].argmax(-1)))
        self.assertTrue(torch.equal(b_out[1].argmax(-1), s2_out[0].argmax(-1)))

        s1 = torch.cat([p1, c1], dim=1)
        s2 = torch.cat([p2, c2], dim=1)
        max_s = max(s1.shape[1], s2.shape[1])
        s1_r = torch.cat([s1, torch.full((1, max_s - s1.shape[1]), pad_id, dtype=torch.long, device="cuda")], dim=1)
        s2_r = torch.cat([s2, torch.full((1, max_s - s2.shape[1]), pad_id, dtype=torch.long, device="cuda")], dim=1)
        batch_s = torch.cat([s1_r, s2_r], dim=0)
        mask_right = torch.zeros_like(batch_s)
        mask_right[0, :s1.shape[1]] = 1
        mask_right[1, :s2.shape[1]] = 1
        plens = torch.tensor([p1.shape[1], p2.shape[1]], dtype=torch.long, device="cuda")
        with torch.no_grad():
            with v8_prompt_context(self.model, p1.shape[1]):
                ref_1 = self.model(input_ids=s1, use_cache=False).logits[0, p1.shape[1] - 1:s1.shape[1] - 1]
            with v8_prompt_context(self.model, p2.shape[1]):
                ref_2 = self.model(input_ids=s2, use_cache=False).logits[0, p2.shape[1] - 1:s2.shape[1] - 1]
            with v8_prompt_context(self.model, plens):
                batched_s = self.model(input_ids=batch_s, attention_mask=mask_right, use_cache=False).logits
        self.assertTrue(torch.equal(batched_s[0, p1.shape[1] - 1:s1.shape[1] - 1].argmax(-1), ref_1.argmax(-1)))
        self.assertTrue(torch.equal(batched_s[1, p2.shape[1] - 1:s2.shape[1] - 1].argmax(-1), ref_2.argmax(-1)))

        # 5. Gradient flow into prompt_gate_proj.weight and bias.
        self.model.zero_grad(set_to_none=True)
        with v8_prompt_context(self.model, prompt_len):
            logits = self.model(input_ids=full_ids, use_cache=False).logits
        shift_logits = logits[:, prompt_len - 1:-1, :].float()
        shift_labels = full_ids[:, prompt_len:]
        loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1)
        )
        loss.backward()
        for idx in V8_DEFAULT_LAYERS:
            sp = self.model.model.layers[idx].v8_scratchpad
            self.assertIsNotNone(sp.prompt_gate_proj.weight.grad)
            self.assertIsNotNone(sp.prompt_gate_proj.bias.grad)
            self.assertGreater(float(sp.prompt_gate_proj.weight.grad.abs().max().item()), 0.0)
            self.assertGreater(float(sp.prompt_gate_proj.bias.grad.abs().max().item()), 0.0)

        # 6. Save/load round-trip with adaptive_gate=True.
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            manifest = save_v8(self.model, ckpt, {"tag": "adaptive-test"})
            self.assertTrue(manifest["v8"]["adaptive_gate"])
            for param in v8_parameters(self.model).values():
                with torch.no_grad():
                    param.zero_()
            load_v8(self.model, ckpt)
            stats = v8_gate_stats(self.model)
            self.assertGreater(stats[str(V8_DEFAULT_LAYERS[0])]["prompt_gate_weight_norm"], 0.0)


if __name__ == "__main__":
    unittest.main()
