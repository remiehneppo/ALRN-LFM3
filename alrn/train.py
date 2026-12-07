import gc
import math
import time

from accelerate import Accelerator
from accelerate.utils import set_seed
import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorForTokenClassification, get_linear_schedule_with_warmup

from .common import digest, identity, read_json, write_json
from .data import load_split, tokenizer_for, training_example
from .model import (
    adapter_parameters, environment, load_adapter, load_model, require_gpu, save_adapter,
)


def dataset(tokenizer, rows, max_length):
    examples = []
    ids = []
    for row in rows:
        example = training_example(tokenizer, row["prompt"], row["answer"])
        if len(example["input_ids"]) <= max_length:
            examples.append(example)
            ids.append(row["id"])
    if not examples:
        raise ValueError(f"No examples fit the {max_length}-token ceiling")
    return examples, ids


def answer_loss(model, batch):
    # Project only the positions whose next token is supervised.
    labels = batch["labels"][0, 1:]
    indices = labels.ne(-100).nonzero(as_tuple=True)[0]
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                   use_cache=False, logits_to_keep=indices).logits[0]
    return torch.nn.functional.cross_entropy(logits.float(), labels[indices])


def optimizer_for(model, cfg):
    named = adapter_parameters(model)
    if {id(p) for p in model.parameters() if p.requires_grad} != {id(p) for p in named.values()}:
        raise ValueError("Unexpected trainable backbone parameters")
    gate_lr = float(cfg.get("gate_lr", cfg["learning_rate"]))
    gate_wd = float(cfg.get("gate_weight_decay", cfg["weight_decay"]))
    router_lr = float(cfg.get("router_lr", 1e-3))
    router_wd = float(cfg.get("router_weight_decay", 0.05))
    # Scalar biases (.alpha, .beta) use gate_lr; .router.* has its own LR/WD; .gate_proj stays at body lr.
    router_params = [param for name, param in named.items() if ".router." in name]
    gate_params = [param for name, param in named.items() if ".router." not in name and name.endswith((".alpha", ".beta"))]
    body_params = [param for name, param in named.items() if ".router." not in name and not name.endswith((".alpha", ".beta"))]
    groups = []
    if body_params:
        groups.append({"params": body_params, "lr": cfg["learning_rate"], "weight_decay": cfg["weight_decay"]})
    if gate_params:
        groups.append({"params": gate_params, "lr": gate_lr, "weight_decay": gate_wd})
    if router_params:
        groups.append({"params": router_params, "lr": router_lr, "weight_decay": router_wd})
    return torch.optim.AdamW(groups)


def setup_training(cfg, variant, seed):
    set_seed(seed)
    model = load_model(cfg, variant)
    model.config.use_cache = False
    model.activation_checkpointing_enable({"use_reentrant": False})
    model.train()
    return model, optimizer_for(model, cfg)


def smoke_one(cfg, variant, row, max_length):
    acc = Accelerator(mixed_precision="bf16")
    torch.cuda.reset_peak_memory_stats()
    free_before, _ = torch.cuda.mem_get_info()
    model, optimizer = setup_training(cfg, variant, cfg["seeds"][0])
    optimizer = acc.prepare(optimizer)
    batch = {key: torch.tensor([value], device=acc.device) for key, value in row.items()}
    torch.cuda.synchronize()
    start = time.perf_counter()
    with acc.autocast():
        loss = answer_loss(model, batch)
    acc.backward(loss)
    parameters = adapter_parameters(model)
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters.values()):
        raise RuntimeError(f"Invalid adapter gradients for {variant}")
    if not any(torch.count_nonzero(p.grad).item() for key, p in parameters.items() if ".up." in key):
        raise RuntimeError(f"No up-projection gradient for {variant}")
    acc.clip_grad_norm_(parameters.values(), cfg["clip"])
    optimizer.step()
    optimizer.zero_grad()
    torch.cuda.synchronize()
    return {"variant": variant, "max_length": max_length, "tokens": len(row["input_ids"]),
            "loss": loss.item(), "step_seconds": time.perf_counter() - start,
            "free_before_bytes": free_before, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def smoke(cfg):
    require_gpu()
    tokenizer = tokenizer_for(cfg)
    rows = load_split(cfg, "train")
    results = []
    path = cfg["work_dir"] / "smoke.json"
    if path.exists():
        previous = read_json(path)
        if (previous["config"] == identity(cfg) and previous["environment"] == environment()
                and previous["approved_max_length"] is not None):
            print(f"Smoke already passed at length {previous['approved_max_length']}", flush=True)
            return
    for limit in cfg["max_lengths"]:
        examples, _ = dataset(tokenizer, rows, limit)
        sample = max(examples, key=lambda row: len(row["input_ids"]))
        padding = limit - len(sample["input_ids"])
        sample = {
            "input_ids": sample["input_ids"] + [tokenizer.pad_token_id] * padding,
            "labels": sample["labels"] + [-100] * padding,
            "attention_mask": sample["attention_mask"] + [0] * padding,
        }
        passed = True
        for variant in ("b3", "alrn"):
            try:
                result = smoke_one(cfg, variant, sample, limit)
            except torch.OutOfMemoryError:
                result = {"variant": variant, "max_length": limit, "error": "CUDA out of memory"}
                passed = False
            results.append(result)
            print(result, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        write_json(path, {"config": identity(cfg), "environment": environment(),
                          "approved_max_length": limit if passed else None, "attempts": results})
        if passed:
            return
    raise RuntimeError("Both adapters must pass at a shared token limit before training")


def run_root(cfg, round_two=False):
    return cfg["work_dir"] / ("round-two" if round_two else "round-one")


def train(cfg, variant, seed, *, round_two=False):
    require_gpu()
    root = run_root(cfg, round_two)
    path = root / "train" / variant / str(seed)
    if (path / "selection.json").exists():
        print(f"Training already complete for {variant} seed {seed}", flush=True)
        return
    smoke_result = read_json(cfg["work_dir"] / "smoke.json")
    if (smoke_result["config"] != identity(cfg) or smoke_result["environment"] != environment()
            or smoke_result["approved_max_length"] not in cfg["max_lengths"]):
        raise ValueError("Run train --smoke on the current CUDA environment first")
    limit = smoke_result["approved_max_length"]
    tokenizer = tokenizer_for(cfg)
    train_rows = load_split(cfg, "train", round_two=round_two)
    valid_rows = load_split(cfg, "validation", round_two=round_two)
    train_set, train_ids = dataset(tokenizer, train_rows, limit)
    # Validation uses the full locked split and needs no backward activations.
    valid_set, valid_ids = dataset(tokenizer, valid_rows, float("inf"))
    batch_size = cfg["batch_size"]
    accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=batch_size)
    if accelerator.num_processes != 1:
        raise RuntimeError("The pilot uses one GPU")
    model, optimizer = setup_training(cfg, variant, seed)
    steps = math.ceil(len(train_set) / batch_size) * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(steps * cfg["warmup"]), steps)
    optimizer, scheduler = accelerator.prepare(optimizer, scheduler)
    collator = DataCollatorForTokenClassification(tokenizer)
    valid_loader = accelerator.prepare(DataLoader(valid_set, batch_size=1, collate_fn=collator))
    metadata = dict(config=identity(cfg), environment=environment(), seed=seed, max_length=limit,
                    train_count=len(train_set), validation_count=len(valid_set),
                    train_ids_sha256=digest(train_ids), validation_ids_sha256=digest(valid_ids),
                    train_split_sha256=digest(train_rows), validation_split_sha256=digest(valid_rows))
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_path = path / f"epoch-{epoch}"
        if not (epoch_path / "complete.json").exists():
            break
        manifest = load_adapter(model, cfg, variant, epoch_path)
        if any(manifest[key] != value for key, value in metadata.items()):
            raise ValueError(f"Resume settings changed at {epoch_path}")
        accelerator.load_state(str(epoch_path / "resume"))
        history.append(manifest)
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        model.train()
        generator = torch.Generator().manual_seed(seed + epoch - 1)
        order = torch.randperm(len(train_set), generator=generator).tolist()
        loader = accelerator.prepare(DataLoader(
            [train_set[i] for i in order], batch_size=1, collate_fn=collator,
        ))
        for index, batch in enumerate(loader):
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    loss = answer_loss(model, batch)
                group_size = min(batch_size, len(train_set) - index // batch_size * batch_size)
                accelerator.backward(loss * (batch_size / group_size))
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(adapter_parameters(model).values(), cfg["clip"])
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    step = index // batch_size + 1
                    if step == 1 or step % 10 == 0:
                        print(f"{variant} seed {seed} epoch {epoch} step {step}: loss {loss.item():.4f}", flush=True)
        model.eval()
        with torch.no_grad(), accelerator.autocast():
            nll = sum(answer_loss(model, batch).item() for batch in valid_loader) / len(valid_set)
        if not math.isfinite(nll):
            raise RuntimeError(f"Non-finite validation NLL for {variant} seed {seed} epoch {epoch}")
        epoch_path = path / f"epoch-{epoch}"
        manifest = save_adapter(model, cfg, variant, epoch_path, {**metadata, "epoch": epoch, "answer_nll": nll})
        accelerator.save_state(str(epoch_path / "resume"))
        write_json(epoch_path / "complete.json", {"epoch": epoch})
        history.append(manifest)
        print(f"{variant} seed {seed} epoch {epoch}: validation NLL {nll:.6f}", flush=True)
    best = min(history, key=lambda item: (item["answer_nll"], item["epoch"]))
    write_json(path / "selection.json", best)
