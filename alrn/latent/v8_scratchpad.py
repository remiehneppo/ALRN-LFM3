"""v8: Parallel K-Slot Attention-Only Recurrent KV-Memory Scratchpad for Tri-Hybrid LFM3.

Architecture:
- Attaches ONLY to global full_attention layers (default [6, 10, 14, 18]) so short-conv
  states remain 100% untouched and the latent plan stays visible across arbitrary <think> lengths.
- Runs T parallel recurrent refinement passes over K learnable slots (attending to frozen
  prompt K/V + bidirectional self-attention among the K slots, reusing the frozen layer's
  attention and SwiGLU MLP + a lightweight bottleneck recurrence adapter).
- Supports:
  * T=0 (static prefix memory), T=1 (single prompt-read pass), T>=2 (multi-pass recurrence).
  * `reset_before_step` ablation (same compute/layer calls as T=2, resetting slots to init
    before step 1 to test whether step 2 truly relies on step 1's output).
  * `capture_slots` & `swap_slots` hooks keyed by `(layer_idx, step_idx)` for auxiliary
    intermediate supervision during SFT and 3-answer counterfactual causal interventions.
- Injects memory into completion tokens (from prompt position P-1 onward) via a zero-initialized
  per-head ReZero gated cross-attention readout:
      out = out_b0 + tanh(readout_gate) * CrossAttn(q_tok, K_mem, V_mem)
"""

from contextlib import contextmanager
from functools import wraps
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from ..common import file_hash, read_json, write_json
from ..model import _apply_q_rope, _eager_attention, _repeat_kv

V8_DEFAULT_LAYERS = [6, 10, 14, 18]


def _bool_to_additive_mask(valid_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Convert a boolean validity mask (True=attend, False=mask) to additive float mask."""
    out = torch.zeros(valid_mask.shape, device=valid_mask.device, dtype=dtype)
    return out.masked_fill(~valid_mask, torch.finfo(dtype).min)


def _extract_prompt_valid_mask(attention_mask, prompt_len, batch_size, device):
    """Return a boolean (B, P) mask where valid prompt tokens are True and pads are False, or None."""
    if attention_mask is None:
        return None
    if attention_mask.ndim == 4:
        sliced = attention_mask[:, 0, prompt_len - 1, :prompt_len].to(device=device)
        if sliced.dtype == torch.bool:
            return sliced
        return sliced >= -1.0
    if attention_mask.ndim == 2:
        return attention_mask[:, :prompt_len].to(device=device, dtype=torch.bool)
    return None


def _extract_prompt_mask(attention_mask, prompt_len, batch_size, device, dtype):
    """Return an additive (B, 1, 1, P) mask where valid prompt tokens are 0 and pads are -inf."""
    if attention_mask is None:
        return None
    if attention_mask.ndim == 4:
        # Row (prompt_len - 1) sees all valid prompt positions 0..prompt_len-1.
        sliced = attention_mask[:, :1, prompt_len - 1:prompt_len, :prompt_len].to(device=device)
        if sliced.dtype == torch.bool:
            return _bool_to_additive_mask(sliced, dtype)
        return sliced.to(dtype=dtype)
    if attention_mask.ndim == 2:
        valid = attention_mask[:, :prompt_len].to(device=device, dtype=torch.bool)
        return _bool_to_additive_mask(valid[:, None, None, :], dtype)
    return None


def _cross_attend_memory(attn, query_states, k_mem, v_mem):
    """Compute cross-attention from token queries (B, H, S, D) to K memory entries (B, H_kv, K, D).

    Returns tensor of shape (B, S, H, D) matching LFM3 attention_interface output layout.
    """
    k_rep = _repeat_kv(k_mem, attn.num_key_value_groups)
    v_rep = _repeat_kv(v_mem, attn.num_key_value_groups)
    scores = torch.matmul(query_states, k_rep.transpose(2, 3)) * attn.scaling
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
    out = torch.matmul(weights, v_rep).transpose(1, 2).contiguous()
    return out


class LayerScratchpad(nn.Module):
    """Per-layer parallel K-slot recurrent KV-memory module."""

    def __init__(self, layer, *, num_slots=8, num_loops=2, rank=32, init_std=0.02, adaptive_gate=False):
        super().__init__()
        if num_slots < 1:
            raise ValueError(f"num_slots must be >= 1, got {num_slots}")
        if num_loops < 0:
            raise ValueError(f"num_loops must be >= 0, got {num_loops}")
        width = layer.ffn_norm.weight.numel()
        num_heads = layer.self_attn.config.num_attention_heads
        self.num_slots = int(num_slots)
        self.num_loops = int(num_loops)
        self.rank = int(rank)
        self.adaptive_gate = bool(adaptive_gate)

        # Learnable K slots (FP32 master weights, cast to residual dtype at forward).
        self.slot_embeddings = nn.Parameter(torch.randn(self.num_slots, width, dtype=torch.float32) * init_std)
        if self.num_loops > 0:
            self.step_embeddings = nn.Parameter(torch.zeros(self.num_loops, width, dtype=torch.float32))
            self.step_beta = nn.Parameter(torch.zeros(self.num_loops, dtype=torch.float32))
        else:
            self.step_embeddings = None
            self.step_beta = None

        self.norm = type(layer.ffn_norm)(width, eps=layer.ffn_norm.variance_epsilon)
        self.down = nn.Linear(width, self.rank, bias=False)
        self.up = nn.Linear(self.rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

        # Per-head ReZero gate initialized to 0 -> exact b0 parity at step 0.
        self.readout_gate = nn.Parameter(torch.zeros(1, 1, num_heads, 1, dtype=torch.float32))

        if self.adaptive_gate:
            self.prompt_gate_proj = nn.Linear(width, num_heads, bias=True)
            nn.init.zeros_(self.prompt_gate_proj.weight)
            nn.init.zeros_(self.prompt_gate_proj.bias)
        else:
            self.prompt_gate_proj = None

    def compute_adaptive_scale(self, prompt_hidden, valid_prompt_mask=None):
        """Compute prompt-conditioned per-head multiplier in (0, 2) from mean-pooled valid prompt states.

        Returns tensor of shape (B, 1, H, 1) or None when adaptive_gate is disabled.
        """
        if not self.adaptive_gate or self.prompt_gate_proj is None:
            return None
        h = prompt_hidden.float()
        if valid_prompt_mask is not None:
            m = valid_prompt_mask.to(device=h.device, dtype=torch.float32).unsqueeze(-1)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        else:
            pooled = h.mean(dim=1)
        alpha = 2.0 * torch.sigmoid(self.prompt_gate_proj(pooled.to(self.prompt_gate_proj.weight.dtype)))
        return alpha[:, None, :, None]

    def _slot_adapter(self, slots, step_idx):
        x = slots.float()
        if self.step_embeddings is not None:
            idx = min(step_idx, self.step_embeddings.shape[0] - 1)
            x = x + self.step_embeddings[idx]
        h = self.norm(x)
        return self.up(F.silu(self.down(h))).to(slots.dtype)

    def refine_and_project(
        self,
        layer,
        k_prompt,
        v_prompt,
        prompt_mask,
        active_loops,
        *,
        layer_idx=None,
        reset_before_step=None,
        capture_box=None,
        swap_box=None,
    ):
        """Run `active_loops` parallel recurrent steps over K slots and project (K_mem, V_mem).

        Hooks (keyed by `(layer_idx, step_idx)`):
        - `capture_box`: dict populated with slot tensor `(B, K, d)` right after `step_idx`
          (kept with grad for auxiliary supervision during training, or detached by caller).
        - `swap_box`: dict supplying replacement slot tensor `(B, K, d)` (or `(slot_slice, tensor)`)
          applied right after `step_idx` before the next loop or final KV projection.
        - `reset_before_step`: optional int (e.g., `1`). Before running `step_idx == reset_before_step`,
          resets `slots` back to initial `slot_embeddings` for the equal-compute reset control.
        """
        attn = layer.self_attn
        batch_size = k_prompt.shape[0]
        dtype = k_prompt.dtype
        device = k_prompt.device

        init_slots = self.slot_embeddings.unsqueeze(0).expand(batch_size, -1, -1).to(device=device, dtype=dtype)
        slots = init_slots
        loops = max(0, int(active_loops))

        # Build slot attention mask over [prompt (P), slots (K)]: slots attend to valid prompt + all K slots.
        slot_attn_mask = None
        if prompt_mask is not None:
            slot_zeros = torch.zeros((batch_size, 1, 1, self.num_slots), device=device, dtype=dtype)
            slot_attn_mask = torch.cat([prompt_mask, slot_zeros], dim=-1)  # (B, 1, 1, P + K)

        for step_idx in range(loops):
            if reset_before_step is not None and step_idx == int(reset_before_step):
                slots = init_slots

            s_in = slots + self._slot_adapter(slots, step_idx)
            normed = layer.operator_norm(s_in)
            input_shape = normed.shape[:-1]
            hidden_shape = (*input_shape, -1, attn.head_dim)

            q_s = attn.q_norm(attn.q_proj(normed).view(*hidden_shape)).transpose(1, 2)
            k_s = attn.k_norm(attn.k_proj(normed).view(*hidden_shape)).transpose(1, 2)
            v_s = attn.v_proj(normed).view(*hidden_shape).transpose(1, 2)

            k_all = torch.cat([k_prompt, k_s], dim=2)
            v_all = torch.cat([v_prompt, v_s], dim=2)

            k_rep = _repeat_kv(k_all, attn.num_key_value_groups)
            v_rep = _repeat_kv(v_all, attn.num_key_value_groups)
            scores = torch.matmul(q_s, k_rep.transpose(2, 3)) * attn.scaling
            if slot_attn_mask is not None:
                scores = scores + slot_attn_mask
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype)
            attn_out = torch.matmul(weights, v_rep).transpose(1, 2).contiguous()

            gate = torch.sigmoid(attn.gate_proj(normed)).unsqueeze(-1)
            attn_out = attn.o_proj((attn_out * gate).reshape(*input_shape, -1).contiguous())
            if layer.use_sandwich_norm:
                attn_out = layer.post_operator_norm(attn_out)
            u_s = s_in + attn_out

            ffn_out = layer.feed_forward(layer.ffn_norm(u_s))
            if layer.use_sandwich_norm:
                ffn_out = layer.post_ffn_norm(ffn_out)
            cand = u_s + ffn_out

            if self.step_beta is not None:
                beta_idx = min(step_idx, self.step_beta.shape[0] - 1)
                beta = torch.sigmoid(self.step_beta[beta_idx]).to(dtype)
            else:
                beta = torch.tensor(0.5, device=device, dtype=dtype)
            slots = slots + beta * (cand - slots)

            key = (layer_idx, step_idx)
            if capture_box is not None and (key in capture_box or capture_box.get("__all__", False)):
                capture_box[key] = slots
            if swap_box is not None and key in swap_box:
                replacement = swap_box[key]
                if isinstance(replacement, tuple):
                    slot_slice, donor = replacement
                    patched = slots.clone()
                    patched[:, slot_slice, :] = donor.to(device=device, dtype=dtype)
                    slots = patched
                else:
                    slots = replacement.to(device=device, dtype=dtype)

        # Static control (loops == 0) still passes through its adapter once.
        if loops == 0:
            slots = slots + self._slot_adapter(slots, 0)
            key = (layer_idx, 0)
            if capture_box is not None and (key in capture_box or capture_box.get("__all__", False)):
                capture_box[key] = slots
            if swap_box is not None and key in swap_box:
                replacement = swap_box[key]
                if isinstance(replacement, tuple):
                    slot_slice, donor = replacement
                    patched = slots.clone()
                    patched[:, slot_slice, :] = donor.to(device=device, dtype=dtype)
                    slots = patched
                else:
                    slots = replacement.to(device=device, dtype=dtype)

        normed_final = layer.operator_norm(slots)
        hidden_shape = (*normed_final.shape[:-1], -1, attn.head_dim)
        k_mem = attn.k_norm(attn.k_proj(normed_final).view(*hidden_shape)).transpose(1, 2)
        v_mem = attn.v_proj(normed_final).view(*hidden_shape).transpose(1, 2)
        return k_mem, v_mem


def _wrap_v8_layer(layer, state_box):
    original = layer.forward

    @wraps(original)
    def forward(hidden_states, position_embeddings=None, attention_mask=None, position_ids=None,
                past_key_values=None, seq_idx=None, **kwargs):
        if not state_box["enabled"]:
            return original(hidden_states, position_embeddings, attention_mask, position_ids,
                            past_key_values, seq_idx, **kwargs)

        scratchpad = layer.v8_scratchpad
        attn = layer.self_attn
        residual = hidden_states
        normed = layer.operator_norm(hidden_states)
        input_shape = normed.shape[:-1]
        batch_size, seq_len = input_shape
        hidden_shape = (*input_shape, -1, attn.head_dim)

        q = attn.q_norm(attn.q_proj(normed).view(*hidden_shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(normed).view(*hidden_shape)).transpose(1, 2)
        v = attn.v_proj(normed).view(*hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = _apply_q_rope(q, cos, sin), _apply_q_rope(k, cos, sin)

        past_len = 0
        if past_key_values is not None:
            past_len = past_key_values.get_seq_length(attn.layer_idx)
            k, v = past_key_values.update(k, v, attn.layer_idx)

        interface = ALL_ATTENTION_FUNCTIONS.get_interface(attn.config._attn_implementation, _eager_attention)
        out, _ = interface(
            attn, q, k, v, attention_mask, dropout=0.0, scaling=attn.scaling,
            sliding_window=attn.sliding_window, **kwargs,
        )

        base_gate = float(state_box.get("gate_scale", 1.0)) * torch.tanh(scratchpad.readout_gate).to(out.dtype)
        active_loops = state_box["active_loops"]
        hook_kwargs = dict(
            layer_idx=attn.layer_idx,
            reset_before_step=state_box["reset_before_step"],
            capture_box=state_box["capture_box"],
            swap_box=state_box["swap_box"],
        )

        if past_key_values is not None:
            if past_len == 0:
                # Prefill: refine K memory slots from prompt K/V and cache them for decode.
                prompt_mask = _extract_prompt_mask(attention_mask, seq_len, batch_size, q.device, q.dtype)
                valid_mask = _extract_prompt_valid_mask(attention_mask, seq_len, batch_size, q.device)
                alpha = scratchpad.compute_adaptive_scale(hidden_states, valid_mask)
                k_mem, v_mem = scratchpad.refine_and_project(layer, k, v, prompt_mask, active_loops, **hook_kwargs)
                state_box["cache"][attn.layer_idx] = (k_mem, v_mem, alpha)
                gate_scale = base_gate * alpha.to(out.dtype) if alpha is not None else base_gate
                mem_out = _cross_attend_memory(attn, q[:, :, -1:, :], k_mem, v_mem)
                out = torch.cat([out[:, :-1, :, :], out[:, -1:, :, :] + gate_scale * mem_out], dim=1)
            else:
                # Decode (T=0 fast path): reuse cached (K_mem, V_mem, alpha), zero recurrence.
                cached = state_box["cache"].get(attn.layer_idx)
                if cached is not None:
                    k_mem, v_mem, alpha = cached
                    if k_mem.shape[0] != batch_size and batch_size % k_mem.shape[0] == 0:
                        repeats = batch_size // k_mem.shape[0]
                        k_mem = k_mem.repeat_interleave(repeats, dim=0)
                        v_mem = v_mem.repeat_interleave(repeats, dim=0)
                        if alpha is not None:
                            alpha = alpha.repeat_interleave(repeats, dim=0)
                        state_box["cache"][attn.layer_idx] = (k_mem, v_mem, alpha)
                    gate_scale = base_gate * alpha.to(out.dtype) if alpha is not None else base_gate
                    mem_out = _cross_attend_memory(attn, q, k_mem, v_mem)
                    out = out + gate_scale * mem_out
        else:
            # Full-sequence forward (training / GRPO / SFT).
            prompt_lens = state_box["prompt_lens"]
            if prompt_lens is None:
                prompt_len = seq_len
                prompt_mask = _extract_prompt_mask(attention_mask, prompt_len, batch_size, q.device, q.dtype)
                valid_mask = _extract_prompt_valid_mask(attention_mask, prompt_len, batch_size, q.device)
                alpha = scratchpad.compute_adaptive_scale(hidden_states, valid_mask)
                gate_scale = base_gate * alpha.to(out.dtype) if alpha is not None else base_gate
                k_mem, v_mem = scratchpad.refine_and_project(layer, k, v, prompt_mask, active_loops, **hook_kwargs)
                mem_out = _cross_attend_memory(attn, q[:, :, -1:, :], k_mem, v_mem)
                out = torch.cat([out[:, :-1, :, :], out[:, -1:, :, :] + gate_scale * mem_out], dim=1)
            elif isinstance(prompt_lens, int):
                prompt_len = prompt_lens
                k_prompt = k[:, :, :prompt_len, :]
                v_prompt = v[:, :, :prompt_len, :]
                prompt_mask = _extract_prompt_mask(attention_mask, prompt_len, batch_size, q.device, q.dtype)
                valid_mask = _extract_prompt_valid_mask(attention_mask, prompt_len, batch_size, q.device)
                alpha = scratchpad.compute_adaptive_scale(hidden_states[:, :prompt_len, :], valid_mask)
                gate_scale = base_gate * alpha.to(out.dtype) if alpha is not None else base_gate
                k_mem, v_mem = scratchpad.refine_and_project(layer, k_prompt, v_prompt, prompt_mask, active_loops, **hook_kwargs)
                mem_out = _cross_attend_memory(attn, q[:, :, prompt_len - 1:, :], k_mem, v_mem)
                if prompt_len > 1:
                    out = torch.cat([out[:, :prompt_len - 1, :, :], out[:, prompt_len - 1:, :, :] + gate_scale * mem_out], dim=1)
                else:
                    out = out + gate_scale * mem_out
            else:
                plens = prompt_lens.to(device=q.device, dtype=torch.long)
                max_p = int(plens.max().item())
                k_prompt = k[:, :, :max_p, :]
                v_prompt = v[:, :, :max_p, :]
                pos = torch.arange(max_p, device=q.device)[None, :]
                valid_prompt = pos < plens[:, None]
                if attention_mask is not None:
                    if attention_mask.ndim == 2:
                        valid_prompt = valid_prompt & attention_mask[:, :max_p].to(device=q.device, dtype=torch.bool)
                    elif attention_mask.ndim == 4:
                        # Row (plens[b] - 1) marks valid prompt positions for each example b.
                        row_idx = (plens - 1).clamp_min(0)
                        b_idx = torch.arange(batch_size, device=q.device)
                        am_row = attention_mask[b_idx, 0, row_idx, :max_p].to(device=q.device)
                        if am_row.dtype == torch.bool:
                            valid_prompt = valid_prompt & am_row
                        else:
                            valid_prompt = valid_prompt & (am_row >= -1.0)
                alpha = scratchpad.compute_adaptive_scale(hidden_states[:, :max_p, :], valid_prompt)
                gate_scale = base_gate * alpha.to(out.dtype) if alpha is not None else base_gate
                prompt_mask = _bool_to_additive_mask(valid_prompt[:, None, None, :], q.dtype)
                k_mem, v_mem = scratchpad.refine_and_project(layer, k_prompt, v_prompt, prompt_mask, active_loops, **hook_kwargs)
                mem_out = _cross_attend_memory(attn, q, k_mem, v_mem)
                seq_pos = torch.arange(seq_len, device=q.device)[None, :]
                apply_mask = (seq_pos >= (plens[:, None] - 1)).to(out.dtype)[:, :, None, None]
                out = out + apply_mask * gate_scale * mem_out

        gate = torch.sigmoid(attn.gate_proj(normed)).unsqueeze(-1)
        attn_out = attn.o_proj((out * gate).reshape(*input_shape, -1).contiguous())
        if layer.use_sandwich_norm:
            attn_out = layer.post_operator_norm(attn_out)
        u = residual + attn_out

        ffn_out = layer.feed_forward(layer.ffn_norm(u))
        if layer.use_sandwich_norm:
            ffn_out = layer.post_ffn_norm(ffn_out)
        return u + ffn_out

    layer.forward = forward


def attach_v8(
    model,
    *,
    layers=None,
    num_slots=8,
    num_loops=2,
    rank=32,
    init_std=0.02,
    reset_before_step=None,
    adaptive_gate=False,
):
    """Freeze backbone and attach Recurrent KV-Memory Scratchpads to target full_attention layers."""
    target_layers = list(V8_DEFAULT_LAYERS if layers is None else layers)
    model.requires_grad_(False)
    state_box = {
        "enabled": True,
        "gate_scale": 1.0,
        "prompt_lens": None,
        "cache": {},
        "active_loops": int(num_loops),
        "reset_before_step": reset_before_step,
        "capture_box": None,
        "swap_box": None,
        "layers": target_layers,
        "num_slots": int(num_slots),
        "num_loops": int(num_loops),
        "rank": int(rank),
        "adaptive_gate": bool(adaptive_gate),
    }
    model._v8_state = state_box
    for idx in target_layers:
        layer = model.model.layers[idx]
        if not getattr(layer, "is_attention_layer", False):
            raise ValueError(f"v8 scratchpad requires an attention layer, got non-attention layer {idx}")
        if getattr(layer.self_attn, "sliding_window", None) is not None:
            raise ValueError(f"v8 scratchpad should target full_attention layers, got sliding layer {idx}")
        device = layer.ffn_norm.weight.device
        layer.v8_scratchpad = LayerScratchpad(
            layer,
            num_slots=num_slots,
            num_loops=num_loops,
            rank=rank,
            init_std=init_std,
            adaptive_gate=adaptive_gate,
        ).to(device)
        _wrap_v8_layer(layer, state_box)
    return model


def detach_v8(model):
    """Restore original layer forwards and remove attached v8 scratchpads."""
    state_box = getattr(model, "_v8_state", None)
    layer_indices = state_box["layers"] if state_box else range(len(model.model.layers))
    for idx in layer_indices:
        layer = model.model.layers[idx]
        if hasattr(layer, "v8_scratchpad"):
            if hasattr(layer.forward, "__wrapped__"):
                layer.forward = layer.forward.__wrapped__
            del layer.v8_scratchpad
    if hasattr(model, "_v8_state"):
        del model._v8_state


def clear_v8_cache(model):
    if hasattr(model, "_v8_state"):
        model._v8_state["cache"].clear()


def set_v8_loops(model, loops):
    if hasattr(model, "_v8_state"):
        model._v8_state["active_loops"] = int(loops)


def set_v8_reset_step(model, reset_before_step):
    if hasattr(model, "_v8_state"):
        model._v8_state["reset_before_step"] = reset_before_step


def set_v8_gate_scale(model, scale: float):
    if hasattr(model, "_v8_state"):
        model._v8_state["gate_scale"] = float(scale)


@contextmanager
def v8_prompt_context(model, prompt_lens):
    """Set prompt boundary for full-sequence forward passes (training / GRPO / SFT)."""
    state_box = model._v8_state
    prev = state_box["prompt_lens"]
    state_box["prompt_lens"] = prompt_lens
    try:
        yield
    finally:
        state_box["prompt_lens"] = prev


@contextmanager
def v8_slot_hooks(model, *, capture_keys=None, capture_all=False, swap=None):
    """Capture and/or swap slot states at `(layer_idx, step_idx)` during prefill/forward."""
    state_box = model._v8_state
    prev_cap = state_box["capture_box"]
    prev_swap = state_box["swap_box"]
    cap_box = None
    if capture_all or capture_keys:
        cap_box = {k: None for k in (capture_keys or ())}
        if capture_all:
            cap_box["__all__"] = True
    state_box["capture_box"] = cap_box
    state_box["swap_box"] = swap
    try:
        yield cap_box
    finally:
        state_box["capture_box"] = prev_cap
        state_box["swap_box"] = prev_swap


@contextmanager
def bypass_v8(model):
    """Temporarily disable v8 scratchpad (exact b0 / knockout mode)."""
    state_box = getattr(model, "_v8_state", None)
    if state_box is None:
        yield
        return
    prev = state_box["enabled"]
    state_box["enabled"] = False
    try:
        yield
    finally:
        state_box["enabled"] = prev


def v8_parameters(model):
    return {name: param for name, param in model.named_parameters() if ".v8_scratchpad." in name}


def v8_gate_stats(model):
    stats = {}
    state_box = getattr(model, "_v8_state", None)
    if state_box is None:
        return stats
    for idx in state_box["layers"]:
        sp = model.model.layers[idx].v8_scratchpad
        g = torch.tanh(sp.readout_gate.detach().float())
        entry = {
            "readout_gate_abs_mean": float(g.abs().mean().item()),
            "readout_gate_abs_max": float(g.abs().max().item()),
            "slot_norm": float(sp.slot_embeddings.detach().float().norm().item()),
            "up_norm": float(sp.up.weight.detach().float().norm().item()),
        }
        if sp.step_beta is not None:
            entry["step_beta"] = [float(torch.sigmoid(b).item()) for b in sp.step_beta.detach().float()]
        if sp.prompt_gate_proj is not None:
            entry["prompt_gate_weight_norm"] = float(sp.prompt_gate_proj.weight.detach().float().norm().item())
            entry["prompt_gate_bias_abs_mean"] = float(sp.prompt_gate_proj.bias.detach().float().abs().mean().item())
        stats[str(idx)] = entry
    return stats


def save_v8(model, path, metadata=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    weights = path / "v8_scratchpad.safetensors"
    temp = path / ".v8_scratchpad.safetensors.tmp"
    save_file({k: v.detach().cpu() for k, v in v8_parameters(model).items()}, temp)
    temp.replace(weights)
    state = model._v8_state
    manifest = {
        **(metadata or {}),
        "v8": {
            "layers": state["layers"],
            "num_slots": state["num_slots"],
            "num_loops": state["num_loops"],
            "rank": state["rank"],
            "reset_before_step": state["reset_before_step"],
            "gate_scale": state["gate_scale"],
            "adaptive_gate": state.get("adaptive_gate", False),
        },
        "weights_sha256": file_hash(weights),
    }
    write_json(path / "manifest.json", manifest)
    return manifest


@torch.no_grad()
def load_v8(model, path):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    weights = path / "v8_scratchpad.safetensors"
    if file_hash(weights) != manifest["weights_sha256"]:
        raise ValueError(f"v8 checkpoint checksum mismatch at {path}")
    loaded = load_file(weights)
    params = v8_parameters(model)
    if loaded.keys() != params.keys():
        raise ValueError(f"v8 parameter key mismatch at {path}")
    for name, param in params.items():
        if loaded[name].shape != param.shape or loaded[name].dtype != param.dtype:
            raise ValueError(f"v8 tensor shape/dtype mismatch for {name}")
        param.copy_(loaded[name].to(param.device))
    return manifest
