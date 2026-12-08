"""Minimal inference CLI for loading a trained v8 Attention-Only KV-Memory checkpoint on LFM3-1.7B."""

import argparse
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from ..common import read_json
from ..data import render
from .v8_grpo import MODEL_ID, REVISION
from .v8_scratchpad import attach_v8, bypass_v8, clear_v8_cache, load_v8


def main():
    parser = argparse.ArgumentParser(description="Run inference with a trained v8 KV-Memory checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/v8-confirm-3seed/seed-123/v8-static/checkpoint"),
        help="Directory containing v8_scratchpad.safetensors and manifest.json",
    )
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--bypass", action="store_true", help="Disable v8 memory (run exact b0)")
    args = parser.parse_args()

    manifest = read_json(args.checkpoint / "manifest.json")
    v8_cfg = manifest["v8"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        code_revision=REVISION,
        trust_remote_code=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
    ).eval()

    attach_v8(
        model,
        layers=v8_cfg["layers"],
        num_slots=v8_cfg["num_slots"],
        num_loops=v8_cfg["num_loops"],
        rank=v8_cfg["rank"],
    )
    load_v8(model, args.checkpoint)

    rendered = render(tokenizer, args.prompt)
    inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(model.device)
    settings = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
        disable_compile=True,
    )

    clear_v8_cache(model)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        if args.bypass:
            with bypass_v8(model):
                out = model.generate(**inputs, generation_config=settings)
        else:
            out = model.generate(**inputs, generation_config=settings)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    gen_ids = out[0, inputs.input_ids.shape[1]:].tolist()
    text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    mode = "b0 (bypass)" if args.bypass else f"v8 (K={v8_cfg['num_slots']}, T={v8_cfg['num_loops']})"
    print(f"[{mode}] tokens={len(gen_ids)} time={elapsed:.2f}s\n")
    print(text)


if __name__ == "__main__":
    main()
