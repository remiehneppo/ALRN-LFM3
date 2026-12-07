from collections import Counter
import os
import unittest
from unittest.mock import patch

import torch

from alrn.latent.v7a import SlotCache, SlotPilot
from alrn.model import load_model
from test_latent import CFG_V4, tiny_lfm3_model


class V7aTests(unittest.TestCase):
    def test_block_slot_preserves_text_path_and_trains_through_cache(self):
        model = tiny_lfm3_model()
        prefix = torch.tensor([[7, 8, 9, 10, 11]])
        tail = torch.tensor([[12, 13]])
        cfg = {**CFG_V4, "layers": [0, 2]}
        with torch.no_grad():
            expected = model(torch.cat((prefix, tail), dim=1)).logits[:, -2:]
        pilot = SlotPilot(model, cfg, "block", initial_token=14, loops=2)
        with torch.no_grad():
            plain, cache = pilot(prefix, tail, use_slot=False)
        torch.testing.assert_close(plain, expected)
        self.assertEqual(cache.get_seq_length(), 7)

        writes = Counter()

        caches = []

        class CountedCache(SlotCache):
            def __init__(self, config):
                super().__init__(config)
                caches.append(self)

            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                writes["kv", layer_idx, key_states.shape[-2]] += 1
                return super().update(key_states, value_states, layer_idx, *args, **kwargs)

        def count_conv(module, args):
            writes["conv", module.layer_idx] += 1

        snapshots = []

        def cache_values(cache):
            return [tensor for index in (0, 2) for tensor in cache.slot_kv[index]] + [
                cache.layers[1].conv_states[0],
            ]

        def before_recurrence(module, args, output):
            cache = caches[-1]
            if cache.slot_kv is not None:
                snapshots.extend(tensor.detach().clone() for tensor in cache_values(cache))

        def after_recurrence(module, args):
            cache = caches[-1]
            if cache.slot_kv is not None:
                self.assertEqual(len(snapshots), 5)
                for actual, expected in zip(cache_values(cache), snapshots, strict=True):
                    self.assertTrue(torch.equal(actual, expected))

        hooks = [
            model.model.layers[2].register_forward_hook(before_recurrence),
            model.model.layers[3].register_forward_pre_hook(after_recurrence),
            *(model.model.layers[i].conv.register_forward_pre_hook(count_conv) for i in (1, 3)),
        ]
        try:
            with patch("alrn.latent.v7a.SlotCache", CountedCache):
                logits, cache = pilot(prefix, tail)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(writes, Counter({
            ("kv", 0, 5): 1, ("kv", 2, 5): 1, ("kv", 0, 1): 3, ("kv", 2, 1): 3,
            ("conv", 1): 4, ("conv", 3): 4,
        }))
        self.assertEqual(cache.get_seq_length(), 8)
        self.assertEqual(cache.get_seq_length(2), 8)
        self.assertFalse(torch.allclose(logits, plain))
        logits.float().square().mean().backward()
        for name, parameter in pilot.named_parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            else:
                self.assertIsNone(parameter.grad, name)

    @unittest.skipUnless(os.environ.get("ALRN_FULL_MODEL") == "1", "Requires ALRN_FULL_MODEL=1")
    def test_full_model_block_preserves_b0_text_logits_and_sliding_cache(self):
        cfg = CFG_V4
        model = load_model(cfg, "b0").eval()
        total = model.config.sliding_window + 4
        prefix = (torch.arange(total, device=model.device)[None, :] % 25) + 7
        tail = torch.tensor([[11, 12]], device=model.device)
        with torch.inference_mode():
            prefill = model(prefix, use_cache=True, logits_to_keep=1)
            expected = torch.cat([
                model(token, past_key_values=prefill.past_key_values, use_cache=True).logits
                for token in tail.split(1, dim=1)
            ], dim=1)
        pilot = SlotPilot(model, cfg, "block", initial_token=14, loops=2)
        with torch.inference_mode():
            plain, plain_cache = pilot(prefix, tail, use_slot=False)
            recurrent, cache = pilot(prefix, tail)
        torch.testing.assert_close(plain, expected, atol=0, rtol=0)
        self.assertTrue(torch.isfinite(recurrent).all())
        for layer in cfg["layers"]:
            self.assertEqual(plain_cache.get_seq_length(layer), total + 2)
            self.assertEqual(cache.get_seq_length(layer), total + 3)
