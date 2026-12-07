import os
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from alrn.latent.v8_scratchpad import (
    V8_DEFAULT_LAYERS,
    attach_v8,
    bypass_v8,
    clear_v8_cache,
    detach_v8,
    load_v8,
    save_v8,
    set_v8_loops,
    v8_gate_stats,
    v8_parameters,
    v8_prompt_context,
)

MODEL_ID = "LiquidAI/LFM3-1.7B"
REVISION = "1da06bec6a819da10b54c67e5c90972b46d81871"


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

    def _sample_ids(self):
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 17 * 23? After thinking, give only the final answer."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        comp_ids = self.tokenizer(" Let's multiply 17 by 23.", add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        return prompt_ids, comp_ids

    def test_step0_exact_b0_parity(self):
        attach_v8(self.model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=2, rank=32)
        prompt_ids, comp_ids = self._sample_ids()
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
        # Activate gates & up weights so memory genuinely modifies logits.
        with torch.no_grad():
            for idx in V8_DEFAULT_LAYERS:
                sp = self.model.model.layers[idx].v8_scratchpad
                sp.readout_gate.fill_(0.35)
                sp.up.weight.normal_(0.0, 0.02)

        prompt_ids, comp_ids = self._sample_ids()
        full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
        prompt_len = prompt_ids.shape[1]
        comp_len = comp_ids.shape[1]

        with torch.no_grad():
            # 1. Full-sequence forward (training / GRPO path).
            with v8_prompt_context(self.model, prompt_len):
                full_logits = self.model(input_ids=full_ids, use_cache=False).logits

            # 2. Prefill + step-by-step decode (generation path).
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

            gen_logits = torch.cat(step_logits, dim=1)  # positions [P-1 .. P+C-1]
            ref_logits = full_logits[:, prompt_len - 1:, :]

            max_delta = float((gen_logits - ref_logits).abs().max().item())
            mean_delta = float((gen_logits - ref_logits).abs().mean().item())
            # Compare against native b0 BF16 prefill+decode vs full-sequence tolerance.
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
            self.assertLessEqual(
                max_delta, b0_max_delta + 0.15,
                f"Prefill+decode mismatch: v8={max_delta:.4f} vs b0={b0_max_delta:.4f}",
            )
            self.assertLessEqual(
                mean_delta, b0_mean_delta + 0.01,
                f"Prefill+decode mean mismatch: v8={mean_delta:.6f} vs b0={b0_mean_delta:.6f}",
            )
            self.assertTrue(
                torch.equal(gen_logits.argmax(dim=-1), ref_logits.argmax(dim=-1)),
                "Argmax mismatch between prefill+decode and full-sequence forward",
            )

            # 3. Verify active memory actually changes logits relative to b0.
            effect = float((ref_logits - b0_full).abs().max().item())
            self.assertGreater(effect, 0.5, f"Active v8 memory had negligible effect: {effect}")

    def test_gradient_flow_to_all_v8_parameters(self):
        torch.manual_seed(42)
        attach_v8(self.model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=2, rank=32)
        with torch.no_grad():
            for idx in V8_DEFAULT_LAYERS:
                sp = self.model.model.layers[idx].v8_scratchpad
                sp.readout_gate.fill_(0.25)
                sp.up.weight.normal_(0.0, 0.01)

        prompt_ids, comp_ids = self._sample_ids()
        full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
        prompt_len = prompt_ids.shape[1]

        self.model.zero_grad(set_to_none=True)
        with v8_prompt_context(self.model, prompt_len):
            logits = self.model(input_ids=full_ids, use_cache=False).logits
        shift_logits = logits[:, prompt_len - 1:-1, :].float()
        shift_labels = full_ids[:, prompt_len:]
        loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1)
        )
        loss.backward()

        params = v8_parameters(self.model)
        self.assertGreater(len(params), 0)
        for name, param in params.items():
            self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}")
            self.assertGreater(float(param.grad.abs().max().item()), 0.0, f"Zero gradient for {name}")

        # Verify backbone stays frozen.
        for name, param in self.model.named_parameters():
            if ".v8_scratchpad." not in name:
                self.assertIsNone(param.grad, f"Frozen backbone parameter received grad: {name}")

    def test_static_vs_recurrent_and_save_load(self):
        attach_v8(self.model, layers=V8_DEFAULT_LAYERS, num_slots=8, num_loops=2, rank=32)
        with torch.no_grad():
            for idx in V8_DEFAULT_LAYERS:
                self.model.model.layers[idx].v8_scratchpad.readout_gate.fill_(0.3)

        prompt_ids, comp_ids = self._sample_ids()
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


if __name__ == "__main__":
    unittest.main()
