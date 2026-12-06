from collections import defaultdict
from itertools import islice, product
import operator
import random
import re
import string

from .common import digest, file_hash, identity, read_json, read_rows, write_json, write_rows

OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}
NODES = ["".join(pair) for pair in product(string.ascii_uppercase, repeat=2)]
SPLITS = ("train", "validation", "test", "extrapolation")
TESTS = ("test", "extrapolation", "transfer")
TEMPLATES = {
    "pointer": (
        "Links: {items}. Start at {start}. Follow exactly {depth} links. Give only the destination label.",
        "From node {start}, take {depth} hops. Directed edges: {items}. Return just the final node.",
        "Edge list: {items}. Which label is reached after {depth} moves from {start}? Output the label alone.",
        "Begin at {start}. Traverse {depth} directed edges using {items}. Write only the last node.",
        "Given {items}, walk {depth} steps from {start}. Respond with the resulting node label only.",
    ),
    "state": (
        "Start at {start}. Apply the first {depth} operations from {items}, left to right, modulo 97. Give only two digits.",
        "With initial state {start}, use exactly the first {depth} updates in {items}. Reduce modulo 97 each time. Return two digits.",
        "Updates: {items}. What is the two-digit state after the first {depth} updates from {start}, reducing modulo 97 each time?",
        "Begin with {start}. Execute {depth} operations in order from {items}, keeping residues modulo 97. Write only two digits.",
        "Compute the first {depth} updates of {items} on {start}, taking modulo 97 after every step. Output the state as two digits.",
    ),
}


def tokenizer_for(cfg):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])


def render(tokenizer, prompt, answer=None):
    messages = [{"role": "user", "content": prompt}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, enable_thinking=True, add_generation_prompt=answer is None,
    )


def training_example(tokenizer, prompt, answer):
    prefix = render(tokenizer, prompt) + "</think>"
    text = render(tokenizer, prompt, answer)
    end = len(prefix) + len(answer) + len(tokenizer.eos_token)
    if not text.startswith(prefix + answer + tokenizer.eos_token):
        raise ValueError("Pinned template did not render an empty thinking block and answer")
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoding["input_ids"]
    labels = [-100] * len(ids)
    for index, (start, stop) in enumerate(encoding["offset_mapping"]):
        if len(prefix) <= start < stop <= end:
            labels[index] = ids[index]
        elif stop > len(prefix) and start < end:
            raise ValueError("Token crosses a supervised answer boundary")
    target = [label for label in labels if label != -100]
    if not target or target[-1] != tokenizer.eos_token_id:
        raise ValueError("Turn terminator was not supervised")
    if tokenizer.decode(target[:-1], skip_special_tokens=False) != answer:
        raise ValueError("Answer was not fully supervised")
    return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}


def pointer_states(edges, start, depth):
    links = dict(edges)
    if len(links) != len(edges):
        raise ValueError("Ambiguous pointer graph")
    states = [start]
    for _ in range(depth):
        states.append(links[states[-1]])
    return states


def state_states(operations, start, depth, modulus=97):
    states = [start]
    for symbol, value in operations[:depth]:
        states.append(OPS[symbol](states[-1], value) % modulus)
    return states


def synthetic(cfg, split, seen, confirmation=False):
    seed = cfg["data_seed"] + SPLITS.index(split) + 100 * confirmation
    rng = random.Random(seed)
    template = 4 if confirmation else SPLITS.index(split)
    depths = (8,) if split == "extrapolation" else (2, 4, 6)
    counts = {"train": 333, "validation": 40, "test": 100, "extrapolation": 100}
    # Split each executed operator prefix before drawing operands or suffixes.
    pools = {}
    for depth in depths:
        sequences = list(product(OPS, repeat=depth))
        random.Random(cfg["data_seed"] + depth).shuffle(sequences)
        test_end = max(4, len(sequences) // 4)
        valid_end = test_end + max(1, len(sequences) // 8)
        pool = (sequences[valid_end:] if split == "train" else sequences[test_end:valid_end] if split == "validation"
                else sequences[:test_end] if split == "test" else sequences)
        pools[depth] = pool
    for family in TEMPLATES:
        for depth in depths:
            count = counts[split] + (split == "train" and depth == 2)
            bucket = "confirmation" if confirmation else split
            for index in range(count):
                while True:
                    example_seed = rng.getrandbits(64)
                    sample = random.Random(example_seed)
                    if family == "pointer":
                        nodes = sample.sample(NODES, 12)
                        edges = list(zip(nodes[:9], nodes[1:9] + nodes[:1]))
                        edges += list(zip(nodes[9:], nodes[10:] + nodes[9:10]))
                        start = nodes[0]
                        states = pointer_states(edges, start, depth)
                        key = digest([family, start, depth, sorted(edges)])
                        sample.shuffle(edges)
                        items = ", ".join(f"{src}->{dst}" for src, dst in edges)
                        answer = states[-1]
                        problem = edges
                    else:
                        sequence = sample.choice(pools[depth]) + tuple(sample.choices(list(OPS), k=8-depth))
                        problem = [(symbol, sample.randint(10, 96)) for symbol in sequence]
                        initial = sample.randrange(97)
                        start = f"{initial:02}"
                        states = state_states(problem, initial, depth)
                        key = digest([family, initial, depth, problem[:depth]])
                        items = ", ".join(f"{symbol}{value}" for symbol, value in problem)
                        answer = f"{states[-1]:02}"
                    prompt = TEMPLATES[family][template].format(items=items, start=start, depth=depth)
                    prompt_hash = digest(prompt)
                    if key not in seen and prompt_hash not in seen:
                        seen.update((key, prompt_hash))
                        break
                yield dict(id=f"{bucket}-{family}-{depth}-{index:03}", seed=example_seed,
                           family=family, depth=depth, template=f"{family}-{template}",
                           answer=answer, states=states, problem=problem, start=start,
                           prompt=prompt, hash=key, prompt_hash=prompt_hash)


def gsm(cfg, source, count=None):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as parquet

    path = hf_hub_download(
        "openai/gsm8k", f"main/{source}-00000-of-00001.parquet",
        repo_type="dataset", revision=cfg["gsm_revision"],
    )
    rows = parquet.read_table(path, columns=["question", "answer"]).to_pylist()
    seed = cfg["data_seed"] + (10 if source == "test" else 11)
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    for index in islice(indices, count):
        prompt = rows[index]["question"]
        answer = rows[index]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        if not re.fullmatch(r"-?\d+", answer):
            raise ValueError(f"Unexpected GSM8K target at row {index}")
        key = digest(prompt)
        yield dict(id=f"gsm8k-{source}-{index}", seed=seed, family="gsm8k", depth=None,
                   template="gsm8k-main", answer=answer, states=None, prompt=prompt,
                   hash=key, prompt_hash=key)


def prepare(cfg, *, round_two=False, confirmation=False):
    tokenizer = tokenizer_for(cfg)
    root = cfg["work_dir"] / "data"
    target = root / ("round-two" if round_two else "confirmation") if round_two or confirmation else root
    if (target / "manifest.json").exists():
        raise FileExistsError(f"Split already locked at {target}; use a new work directory to regenerate")
    seen = set()
    if round_two:
        candidates = gsm(cfg, "train")
        limit = min(cfg["max_lengths"])
        eligible = (
            row for row in candidates
            if len(training_example(tokenizer, row["prompt"], row["answer"])["input_ids"]) <= limit
        )
        transfer_train = list(islice(eligible, 1000))
        transfer_validation = list(islice(candidates, 200))
        if len(transfer_train) != 1000 or len(transfer_validation) != 200:
            raise ValueError("The pinned GSM8K training split cannot supply the round-two datasets")
        splits = {
            "train": load_split(cfg, "train") + transfer_train,
            "validation": load_split(cfg, "validation") + transfer_validation,
        }
        held_out = {row["prompt_hash"] for row in load_split(cfg, "transfer")}
        prompts = [row["prompt_hash"] for rows in splits.values() for row in rows]
        if len(set(prompts)) != len(prompts) or held_out.intersection(prompts):
            raise ValueError("Round-two splits overlap")
    elif confirmation:
        for name in (*SPLITS, "transfer"):
            for row in load_split(cfg, name):
                seen.update((row["hash"], row["prompt_hash"]))
        splits = {"confirmation": list(synthetic(cfg, "test", seen, confirmation=True))}
    else:
        splits = {name: list(synthetic(cfg, name, seen)) for name in SPLITS}
        splits["transfer"] = list(gsm(cfg, "test", 200))
        for row in splits["transfer"]:
            if row["hash"] in seen:
                raise ValueError("Duplicate transfer prompt")
            seen.add(row["hash"])
    manifest = {"config": identity(cfg), "template_sha256": digest(tokenizer.chat_template), "splits": {}}
    for name, rows in splits.items():
        by_stratum = defaultdict(list)
        for row in rows:
            rendered = render(tokenizer, row["prompt"])
            row["prompt_tokens"] = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
            if name in ("train", "validation"):
                example = training_example(tokenizer, row["prompt"], row["answer"])
                row["train_tokens"] = len(example["input_ids"])
            by_stratum[(row["family"], row["depth"])].append(row["prompt_tokens"])
        path = target / f"{name}.jsonl"
        write_rows(path, rows)
        manifest["splits"][name] = {
            "count": len(rows), "sha256": file_hash(path),
            "prompt_tokens": [
                {"family": family, "depth": depth, "min": min(lengths), "max": max(lengths),
                 "mean": sum(lengths) / len(lengths)}
                for (family, depth), lengths in by_stratum.items()
            ],
        }
        print(f"{name}: {len(rows)} rows", flush=True)
    write_json(target / "manifest.json", manifest)


def load_split(cfg, name, *, round_two=False):
    root = cfg["work_dir"] / "data"
    if round_two and name in ("train", "validation"):
        root /= "round-two"
    if name == "confirmation":
        root /= "confirmation"
    manifest = read_json(root / "manifest.json")
    path = root / f"{name}.jsonl"
    if manifest["config"] != identity(cfg) or manifest["splits"][name]["sha256"] != file_hash(path):
        raise ValueError(f"Split identity or content changed: {path}")
    return read_rows(path)
