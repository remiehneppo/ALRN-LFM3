from contextlib import contextmanager
from functools import wraps
from importlib.metadata import version
import platform
import sys

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .common import file_hash, read_json, write_json

VARIANT_SPECS = {
    "b0": {"loop_kind": "none", "second_pass": False, "gated": False},
    "b3": {"loop_kind": "none", "second_pass": False, "gated": False},
    "alrn": {"loop_kind": "mlp", "second_pass": True, "gated": True},
    "alrn_mlp": {"loop_kind": "mlp", "second_pass": True, "gated": True},
    "identity": {"loop_kind": "mlp", "second_pass": False, "gated": True},
    "identity_mlp": {"loop_kind": "mlp", "second_pass": False, "gated": True},
    "alrn_kvshare": {"loop_kind": "kvshare", "second_pass": True, "gated": True},
    "identity_kvshare": {"loop_kind": "kvshare", "second_pass": False, "gated": True},
}
LOOPED_VARIANTS = ("alrn", "alrn_mlp", "alrn_kvshare")


def variant_spec(variant):
    if variant not in VARIANT_SPECS:
        raise ValueError(f"Unknown adapter variant: {variant}")
    return VARIANT_SPECS[variant]


def environment():
    device = torch.cuda.current_device() if torch.cuda.is_available() else None
    properties = torch.cuda.get_device_properties(device) if device is not None else None
    return {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "torch", "transformers", "accelerate", "huggingface-hub", "safetensors", "numpy", "pyarrow",
        )},
        "cuda": torch.version.cuda,
        "device": properties.name if properties else "cpu",
        "gpu_uuid": str(properties.uuid) if properties else None,
        "dtype": "bfloat16",
        "adapter_parameter_dtype": "float32",
        "attention": "sdpa",
        "eval_cache": "standard dynamic cache",
    }


def require_gpu():
    if sys.version_info[:2] != (3, 12) or torch.__version__ != "2.11.0+cu128" or version("transformers") != "5.23.0":
        raise RuntimeError("Use pilot Python 3.12, PyTorch 2.11.0+cu128 and Transformers 5.23.0")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The pilot requires a CUDA GPU with native BF16 support")


class LoopRouter(nn.Module):
    """Stop-grad loop budget predictor attached to the first looped layer."""

    def __init__(self, width, eps, norm_cls, dropout=0.1):
        super().__init__()
        self.norm = norm_cls(width, eps=eps)
        self.dropout = nn.Dropout(dropout)
        self.run_head = nn.Linear(width, 1)
        self.multi_head = nn.Linear(width, 1)
        self.extra_head = nn.Linear(width, 1)
        for head in (self.run_head, self.multi_head, self.extra_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, hidden_states):
        # Detach so router supervision never alters backbone or adapter hop features.
        h = self.dropout(self.norm(hidden_states.detach().float()))
        return (
            self.run_head(h).squeeze(-1),
            self.multi_head(h).squeeze(-1),
            self.extra_head(h).squeeze(-1),
        )

    @torch.no_grad()
    def predict_loops(self, hidden_states, max_loops):
        h = self.norm(hidden_states.detach().float())
        g_run = (self.run_head(h).squeeze(-1) >= 0.0).float()
        g_multi = (self.multi_head(h).squeeze(-1) >= 0.0).float()
        extra = self.extra_head(h).squeeze(-1).clamp_min(0.0)
        cont = g_run * (1.0 + g_multi * extra)
        return cont.round().clamp(0, int(max_loops)).to(torch.long)


class Adapter(nn.Module):
    """Bottleneck recurrence adapter with scalar or state-dependent gate."""

    def __init__(self, layer, cfg, variant, *, attach_router=False):
        super().__init__()
        spec = variant_spec(variant)
        width = layer.ffn_norm.weight.numel()
        self.norm = type(layer.ffn_norm)(width, eps=layer.ffn_norm.variance_epsilon)
        self.down = nn.Linear(width, cfg["rank"], bias=False)
        self.up = nn.Linear(cfg["rank"], width, bias=False)
        nn.init.zeros_(self.up.weight)
        self.gate_type = cfg.get("gate_type", "sigmoid")
        if self.gate_type not in ("sigmoid", "rezero_tanh"):
            raise ValueError(f"Unsupported gate_type: {self.gate_type}")
        self.gate_mode = cfg.get("gate_mode", "scalar")
        if self.gate_mode not in ("scalar", "state_gated"):
            raise ValueError(f"Unsupported gate_mode: {self.gate_mode}")
        self.router_mode = cfg.get("router_mode", "none")
        if self.router_mode not in ("none", "layer6_hard"):
            raise ValueError(f"Unsupported router_mode: {self.router_mode}")
        self.max_extra_loops = int(cfg.get("max_extra_loops", 1))
        if self.max_extra_loops < 1:
            raise ValueError(f"max_extra_loops must be >= 1, got {self.max_extra_loops}")
        self.active_loops = self.max_extra_loops
        self.router_max_loops = int(cfg.get("router_max_loops", max(self.max_extra_loops, 6)))
        self.gate_proj = None
        self.router = None
        if spec["gated"]:
            init_beta = 0.0 if self.gate_type == "rezero_tanh" else float(cfg["beta_logit"])
            if self.gate_mode == "state_gated":
                # Single bias shared across steps forces gate_proj to read state content rather than step index.
                self.beta = nn.Parameter(torch.tensor(init_beta, dtype=torch.float32))
                self.gate_proj = nn.Linear(width, 1, bias=False)
                nn.init.zeros_(self.gate_proj.weight)
                if self.max_extra_loops == 1:
                    self.alpha = nn.Parameter(torch.tensor(float(cfg["alpha_logit"]), dtype=torch.float32))
                    self.step_embeddings = None
                else:
                    self.alpha = nn.Parameter(torch.full((self.max_extra_loops,), float(cfg["alpha_logit"]), dtype=torch.float32))
                    self.step_embeddings = nn.Parameter(torch.zeros(self.max_extra_loops, width, dtype=torch.float32))
            elif self.max_extra_loops == 1:
                self.beta = nn.Parameter(torch.tensor(init_beta, dtype=torch.float32))
                self.alpha = nn.Parameter(torch.tensor(float(cfg["alpha_logit"]), dtype=torch.float32))
                self.step_embeddings = None
            else:
                self.beta = nn.Parameter(torch.full((self.max_extra_loops,), init_beta, dtype=torch.float32))
                self.alpha = nn.Parameter(torch.full((self.max_extra_loops,), float(cfg["alpha_logit"]), dtype=torch.float32))
                self.step_embeddings = nn.Parameter(torch.zeros(self.max_extra_loops, width, dtype=torch.float32))
        else:
            self.step_embeddings = None
        if attach_router and spec["gated"] and self.router_mode == "layer6_hard":
            self.router = LoopRouter(
                width, layer.ffn_norm.variance_epsilon, type(layer.ffn_norm),
                dropout=float(cfg.get("router_dropout", 0.1)),
            )
        self.variant = variant
        self.loop_kind = spec["loop_kind"]
        self.gated = spec["gated"]
        self.enabled = True
        self.second_pass = spec["second_pass"]
        self.zero_branch = False
        self.use_router = False
        self.route_box = None
        self.record_gates = False
        self.record_gates_grad = False
        self.last_step_betas = []
        self.dropout = nn.Dropout(float(cfg.get("bottleneck_dropout", 0.0)))

    def gate_beta(self, step_idx=0, normed_state=None):
        if self.gate_mode == "state_gated":
            raw = self.beta if normed_state is None else self.beta + self.gate_proj(normed_state)
        else:
            raw = self.beta if self.max_extra_loops == 1 else self.beta[min(step_idx, self.max_extra_loops - 1)]
        return raw.tanh() if self.gate_type == "rezero_tanh" else raw.sigmoid()

    def gate_alpha(self, step_idx=0):
        raw = self.alpha if self.max_extra_loops == 1 else self.alpha[min(step_idx, self.max_extra_loops - 1)]
        return raw.sigmoid()

    def _normed_state(self, hidden_states, step_idx=0):
        x = hidden_states.float()
        if self.step_embeddings is not None:
            x = x + self.step_embeddings[min(step_idx, self.max_extra_loops - 1)]
        return self.norm(x)

    def compute_step(self, hidden_states, step_idx=0):
        h_norm = self._normed_state(hidden_states, step_idx)
        delta = self.up(self.dropout(nn.functional.silu(self.down(h_norm)))).to(hidden_states.dtype)
        beta = self.gate_beta(step_idx, h_norm if self.gate_mode == "state_gated" else None)
        return delta, beta

    def forward(self, hidden_states, step_idx=0):
        # Inference keeps optimizer weights in FP32 while the residual stream stays BF16.
        h_norm = self._normed_state(hidden_states, step_idx)
        return self.up(self.dropout(nn.functional.silu(self.down(h_norm)))).to(hidden_states.dtype)


def _repeat_kv(hidden_states, n_rep):
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _eager_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key_states = _repeat_kv(key, module.num_key_value_groups)
    value_states = _repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()
    return attn_output, attn_weights


def _apply_q_rope(q, cos, sin):
    cos_f = cos.unsqueeze(1).float()
    sin_f = sin.unsqueeze(1).float()
    half = q.shape[-1] // 2
    qf = q.float()
    rotated = torch.cat((-qf[..., half:], qf[..., :half]), dim=-1)
    return ((qf * cos_f) + (rotated * sin_f)).to(q.dtype)


def _run_attention_pass1(layer, hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs):
    attn = layer.self_attn
    normed = layer.operator_norm(hidden_states)
    input_shape = normed.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    q = attn.q_norm(attn.q_proj(normed).view(*hidden_shape)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(normed).view(*hidden_shape)).transpose(1, 2)
    v = attn.v_proj(normed).view(*hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = _apply_q_rope(q, cos, sin), _apply_q_rope(k, cos, sin)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, attn.layer_idx)
    interface = ALL_ATTENTION_FUNCTIONS.get_interface(attn.config._attn_implementation, _eager_attention)
    out, _ = interface(attn, q, k, v, attention_mask, dropout=0.0, scaling=attn.scaling,
                       sliding_window=attn.sliding_window, **kwargs)
    gate = torch.sigmoid(attn.gate_proj(normed)).unsqueeze(-1)
    out = attn.o_proj((out * gate).reshape(*input_shape, -1).contiguous())
    if layer.use_sandwich_norm:
        out = layer.post_operator_norm(out)
    return out, k, v


def _run_attention_pass2_kvshare(layer, v_in, key_states, value_states, position_embeddings, attention_mask, **kwargs):
    attn = layer.self_attn
    normed = layer.operator_norm(v_in)
    input_shape = normed.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    q2 = attn.q_norm(attn.q_proj(normed).view(*hidden_shape)).transpose(1, 2)
    cos, sin = position_embeddings
    q2 = _apply_q_rope(q2, cos, sin)
    interface = ALL_ATTENTION_FUNCTIONS.get_interface(attn.config._attn_implementation, _eager_attention)
    out, _ = interface(attn, q2, key_states, value_states, attention_mask, dropout=0.0,
                       scaling=attn.scaling, sliding_window=attn.sliding_window, **kwargs)
    gate = torch.sigmoid(attn.gate_proj(normed)).unsqueeze(-1)
    out = attn.o_proj((out * gate).reshape(*input_shape, -1).contiguous())
    if layer.use_sandwich_norm:
        out = layer.post_operator_norm(out)
    return v_in + out


def wrap_layer(layer):
    original = layer.forward

    @wraps(original)
    def forward(hidden_states, position_embeddings=None, attention_mask=None, position_ids=None,
                past_key_values=None, seq_idx=None, **kwargs):
        adapter = layer.alrn_adapter
        if not adapter.enabled:
            return original(hidden_states, position_embeddings, attention_mask, position_ids,
                            past_key_values, seq_idx, **kwargs)
        residual = hidden_states
        key_states = value_states = None
        if adapter.loop_kind == "kvshare":
            attn_out, key_states, value_states = _run_attention_pass1(
                layer, hidden_states, position_embeddings, attention_mask, past_key_values,
                position_ids=position_ids, **kwargs,
            )
            u = attn_out + residual
        else:
            normed = layer.operator_norm(hidden_states)
            if layer.is_attention_layer:
                op_out, _ = layer.self_attn(
                    hidden_states=normed, position_embeddings=position_embeddings,
                    attention_mask=attention_mask, position_ids=position_ids,
                    past_key_values=past_key_values, **kwargs,
                )
            else:
                op_out = layer.conv(
                    hidden_states=normed, past_key_values=past_key_values,
                    attention_mask=attention_mask, seq_idx=seq_idx,
                )
            if layer.use_sandwich_norm:
                op_out = layer.post_operator_norm(op_out)
            u = op_out + residual

        def mlp_branch(x):
            out = layer.feed_forward(layer.ffn_norm(x))
            if layer.use_sandwich_norm:
                out = layer.post_ffn_norm(out)
            return x + out

        z = mlp_branch(u)
        if adapter.zero_branch:
            return z
        if not adapter.gated:
            return z + adapter(z)
        if adapter.router is not None and adapter.route_box is not None:
            if adapter.route_box.get("capture_z6"):
                adapter.route_box["z6"] = z.detach()
            if adapter.use_router:
                routed = adapter.router.predict_loops(z, adapter.router_max_loops)
                adapter.route_box["loops"] = routed
                if adapter.route_box.get("record_loops"):
                    adapter.route_box["recorded"].append(routed.detach().cpu())
        anchor = residual if adapter.loop_kind == "kvshare" else u
        state = z
        routed_k = adapter.route_box.get("loops") if (adapter.use_router and adapter.route_box is not None) else None
        if routed_k is not None:
            loops = int(routed_k.max().item())
            if loops == 0:
                return z
            min_k = int(routed_k.min().item())
        else:
            loops = max(0, int(adapter.active_loops))
            min_k = loops
        observe_base = getattr(adapter, "observe_base", None)
        if observe_base is not None:
            observe_base(state)
        observe_step = getattr(adapter, "observe_step", None)
        for step_idx in range(loops):
            alpha = adapter.gate_alpha(step_idx)
            delta, beta = adapter.compute_step(state, step_idx)
            if adapter.record_gates:
                val = beta.float().mean()
                adapter.last_step_betas.append(val if adapter.record_gates_grad else float(val.detach().item()))
            v = (1 - alpha) * anchor + alpha * state + delta
            if not adapter.second_pass:
                candidate = v
            elif adapter.loop_kind == "kvshare":
                u2 = _run_attention_pass2_kvshare(
                    layer, v, key_states, value_states, position_embeddings, attention_mask,
                    position_ids=position_ids, **kwargs,
                )
                candidate = mlp_branch(u2)
            else:
                candidate = mlp_branch(v)
            next_state = state + beta.to(state.dtype) * (candidate - state)
            state = next_state if min_k > step_idx else torch.where((step_idx < routed_k).unsqueeze(-1), next_state, state)
            if observe_step is not None:
                observe_step(step_idx, state)
        return state

    layer.forward = forward


def attach(model, cfg, variant):
    spec = variant_spec(variant)
    model.requires_grad_(False)
    if variant != "b0":
        route_box = {"loops": None, "capture_z6": False, "z6": None, "record_loops": False, "recorded": []}
        model._alrn_route_box = route_box
        for pos, index in enumerate(cfg["layers"]):
            layer = model.model.layers[index]
            if spec["loop_kind"] == "kvshare" and not layer.is_attention_layer:
                raise ValueError(f"ALRN-KVShare requires an attention layer, got non-attention layer {index}")
            layer.alrn_adapter = Adapter(layer, cfg, variant, attach_router=(pos == 0)).to(layer.ffn_norm.weight.device)
            layer.alrn_adapter.route_box = route_box
            wrap_layer(layer)
    return model


def detach(model, cfg=None):
    """Restore original layer forwards and remove attached ALRN adapters."""
    layers = [model.model.layers[i] for i in cfg["layers"]] if cfg else model.model.layers
    for layer in layers:
        if hasattr(layer, "alrn_adapter"):
            if hasattr(layer.forward, "__wrapped__"):
                layer.forward = layer.forward.__wrapped__
            del layer.alrn_adapter
    if hasattr(model, "_alrn_route_box"):
        del model._alrn_route_box


def set_knockout(model, cfg, mode):
    """Toggle second-pass / branch knockout mode on all attached adapters."""
    for index in cfg["layers"]:
        adapter = model.model.layers[index].alrn_adapter
        adapter.second_pass = mode != "identity" and variant_spec(adapter.variant)["second_pass"]
        adapter.zero_branch = mode == "zero"


def set_active_loops(model, cfg, loops):
    """Set the number of extra recurrence steps executed per forward pass."""
    for index in cfg["layers"]:
        layer = model.model.layers[index]
        if hasattr(layer, "alrn_adapter"):
            layer.alrn_adapter.active_loops = int(loops)


def set_use_router(model, cfg, enabled, *, max_loops=None):
    """Toggle autonomous hard-halting routing across all hooked layers."""
    if hasattr(model, "_alrn_route_box"):
        model._alrn_route_box["loops"] = None
    for index in cfg["layers"]:
        layer = model.model.layers[index]
        if hasattr(layer, "alrn_adapter"):
            adapter = layer.alrn_adapter
            adapter.use_router = bool(enabled)
            if max_loops is not None:
                adapter.router_max_loops = int(max_loops)


def get_router(model, cfg):
    """Return the LoopRouter module on the first hooked layer, or None."""
    for index in cfg["layers"]:
        layer = model.model.layers[index]
        if hasattr(layer, "alrn_adapter") and layer.alrn_adapter.router is not None:
            return layer.alrn_adapter.router
    return None


@contextmanager
def capture_router_features(model):
    """Capture detached first-hooked-layer z6 activations for router supervision."""
    box = getattr(model, "_alrn_route_box", None)
    if box is None:
        yield {}
        return
    prev = box.get("capture_z6", False)
    box["capture_z6"] = True
    box["z6"] = None
    try:
        yield box
    finally:
        box["capture_z6"] = prev
        box["z6"] = None


@contextmanager
def record_router_decisions(model):
    """Record predicted per-token integer loop counts across forward passes."""
    box = getattr(model, "_alrn_route_box", None)
    if box is None:
        yield []
        return
    prev = box.get("record_loops", False)
    box["record_loops"] = True
    box["recorded"] = []
    try:
        yield box["recorded"]
    finally:
        box["record_loops"] = prev
        box["recorded"] = []


@contextmanager
def bypass_adapters(model):
    """Temporarily bypass all attached adapters without mutating checkpoint weights."""
    adapters = [layer.alrn_adapter for layer in model.model.layers if hasattr(layer, "alrn_adapter")]
    previous = [adapter.enabled for adapter in adapters]
    try:
        for adapter in adapters:
            adapter.enabled = False
        yield
    finally:
        for adapter, flag in zip(adapters, previous):
            adapter.enabled = flag


@contextmanager
def collect_gate_traces(model, *, keep_grad=False):
    """Record per-step mean gate values across gated adapters; temporarily suspend checkpointing if keep_grad."""
    adapters = [
        layer.alrn_adapter for layer in model.model.layers
        if hasattr(layer, "alrn_adapter") and layer.alrn_adapter.gated
    ]
    suspended = []
    if keep_grad:
        for module in model.modules():
            if getattr(module, "gradient_checkpointing", False):
                module.gradient_checkpointing = False
                suspended.append(module)
    try:
        for adapter in adapters:
            adapter.record_gates = True
            adapter.record_gates_grad = keep_grad
            adapter.last_step_betas = []
        yield adapters
    finally:
        for adapter in adapters:
            adapter.record_gates = False
            adapter.record_gates_grad = False
            adapter.last_step_betas = []
        for module in suspended:
            module.gradient_checkpointing = True


@torch.no_grad()
def gate_stats(model, cfg):
    """Collect scalar gate values and adapter weight norms for logging."""
    stats = {}
    for index in cfg["layers"]:
        layer = model.model.layers[index]
        if not hasattr(layer, "alrn_adapter"):
            continue
        adapter = layer.alrn_adapter
        entry = {
            "up_norm": float(adapter.up.weight.norm().item()),
            "down_norm": float(adapter.down.weight.norm().item()),
        }
        if adapter.gated:
            if adapter.gate_mode == "state_gated":
                entry["beta"] = float(adapter.gate_beta(0).item())
                entry["gate_proj_norm"] = float(adapter.gate_proj.weight.norm().item())
                if adapter.max_extra_loops == 1:
                    entry["alpha"] = float(adapter.gate_alpha(0).item())
                else:
                    steps = adapter.max_extra_loops
                    entry["alpha"] = [float(adapter.gate_alpha(t).item()) for t in range(steps)]
                    entry["step_emb_norms"] = [float(adapter.step_embeddings[t].norm().item()) for t in range(steps)]
            elif adapter.max_extra_loops == 1:
                entry["beta"] = float(adapter.gate_beta(0).item())
                entry["alpha"] = float(adapter.gate_alpha(0).item())
            else:
                steps = adapter.max_extra_loops
                entry["beta"] = [float(adapter.gate_beta(t).item()) for t in range(steps)]
                entry["alpha"] = [float(adapter.gate_alpha(t).item()) for t in range(steps)]
                entry["step_emb_norms"] = [float(adapter.step_embeddings[t].norm().item()) for t in range(steps)]
        if adapter.router is not None:
            entry["router_norms"] = {
                "run": float(adapter.router.run_head.weight.norm().item()),
                "multi": float(adapter.router.multi_head.weight.norm().item()),
                "extra": float(adapter.router.extra_head.weight.norm().item()),
            }
        stats[str(index)] = entry
    return stats


def load_model(cfg, variant, device="cuda"):
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], revision=cfg["revision"], code_revision=cfg["revision"],
        trust_remote_code=True, attn_implementation="sdpa", dtype=torch.bfloat16,
        device_map={"": str(device)},
    )
    return attach(model, cfg, variant)


def adapter_identity(cfg, variant):
    info = {"variant": variant, "rank": cfg["rank"], "layers": cfg["layers"],
            "model": cfg["model"], "revision": cfg["revision"]}
    if "gate_type" in cfg:
        info["gate_type"] = cfg["gate_type"]
    if cfg.get("gate_mode", "scalar") != "scalar":
        info["gate_mode"] = cfg["gate_mode"]
    if cfg.get("router_mode", "none") != "none":
        info["router_mode"] = cfg["router_mode"]
    if int(cfg.get("max_extra_loops", 1)) > 1:
        info["max_extra_loops"] = int(cfg["max_extra_loops"])
    return info


def adapter_parameters(model):
    return {name: param for name, param in model.named_parameters() if ".alrn_adapter." in name}


def save_adapter(model, cfg, variant, path, metadata):
    path.mkdir(parents=True, exist_ok=True)
    weights = path / "adapter.safetensors"
    temp = path / ".adapter.safetensors.tmp"
    save_file({name: param.detach().cpu() for name, param in adapter_parameters(model).items()}, temp)
    temp.replace(weights)
    manifest = {**metadata, "adapter": adapter_identity(cfg, variant), "weights_sha256": file_hash(weights)}
    write_json(path / "manifest.json", manifest)
    return manifest


@torch.no_grad()
def load_adapter(model, cfg, variant, path):
    manifest = read_json(path / "manifest.json")
    if manifest["adapter"] != adapter_identity(cfg, variant):
        raise ValueError(f"Incompatible adapter at {path}")
    weights = path / "adapter.safetensors"
    if file_hash(weights) != manifest["weights_sha256"]:
        raise ValueError(f"Adapter checksum mismatch at {path}")
    state = load_file(weights)
    parameters = adapter_parameters(model)
    if state.keys() != parameters.keys() or any(
        state[name].shape != param.shape or state[name].dtype != param.dtype
        for name, param in parameters.items()
    ):
        raise ValueError(f"Incompatible adapter tensors at {path}")
    for name, param in parameters.items():
        param.copy_(state[name])
    return manifest
