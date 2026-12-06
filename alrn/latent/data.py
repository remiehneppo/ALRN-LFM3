from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import ast
import json
import operator
import random
import re
import string
import unicodedata
from urllib.request import urlopen

from ..common import digest, file_hash, identity, read_json, read_rows, write_json, write_rows
from ..data import OPS, pointer_states, state_states, tokenizer_for

SIZES = {"train": 4096, "validation": 240, "test": 300, "ood": 600}
CYCLES = {"train": (7, 5), "validation": (8, 4), "test": (9, 3), "ood": (10, 2)}
LAYOUT = {
    "train": "Given {items}, start at {start}.",
    "validation": "Initial value: {start}. Instructions: {items}.",
    "test": "Use this instruction list: {items}. The starting value is {start}.",
    "ood": "The initial value is {start}. Process the supplied instructions: {items}.",
}
TRAIN_LAYOUTS = (
    "Given {items}, start at {start}.",
    "Start at {start} and apply {items}.",
    "Instructions: {items}. Starting value: {start}.",
    "From {start}, follow {items}.",
)
EVAL_LAYOUTS = {
    "validation": (
        "Initial value: {start}. Instructions: {items}.",
        "Process {items} starting from {start}.",
    ),
    "test": (
        "Use this instruction list: {items}. The starting value is {start}.",
        "Begin at {start}. Execute these steps: {items}.",
    ),
    "ood": (
        "The initial value is {start}. Process the supplied instructions: {items}.",
        "Apply the sequence {items} from initial state {start}.",
    ),
}
BBH_TASKS = ("boolean_expressions", "date_understanding", "disambiguation_qa", "dyck_languages",
             "formal_fallacies", "logical_deduction_three_objects", "multistep_arithmetic_two",
             "object_counting", "temporal_sequences", "word_sorting")


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def operator_pool(data_seed, split, depth):
    sequences = list(product(OPS, repeat=depth))
    random.Random(f"{data_seed}:operators:{depth}").shuffle(sequences)
    if split == "ood":
        return sequences
    return {"train": sequences[4:], "validation": sequences[2:4], "test": sequences[:2]}[split]


def split_size(cfg, split):
    return int(cfg.get("train_samples", SIZES["train"])) if split == "train" else SIZES[split]


def _pick_layout(cfg, split, rng):
    if not cfg.get("multi_template_train", False):
        return split, LAYOUT[split]
    pool = TRAIN_LAYOUTS if split == "train" else EVAL_LAYOUTS[split]
    idx = rng.randrange(len(pool))
    return f"{split}:{idx}", pool[idx]


def synthetic(cfg, split, seed, index, retry=0):
    depths = (5, 6) if split == "ood" else (2, 3, 4)
    family = ("pointer", "state")[index % 2]
    depth = depths[index // 2 % len(depths)]
    modulus = int(cfg.get("state_modulus", 97))
    rng = random.Random(f"{cfg['data_seed']}:{seed}:{split}:{index}:{retry}")
    case_id = f"{split}-{seed}-{index:04}"
    hidden = rng.randrange(1, depth)
    if family == "pointer":
        nodes = rng.sample(string.ascii_uppercase, 12)
        first, _ = CYCLES[split]
        cycles = (nodes[:first], nodes[first:])
        problem = [(a, b) for cycle in cycles for a, b in zip(cycle, cycle[1:] + cycle[:1])]
        rng.shuffle(problem)
        start = nodes[0]
        states = pointer_states(problem, start, depth)
        instructions = ", ".join(f"{a}->{b}" for a, b in problem)
        rule = "Follow directed links. Return one uppercase node label."
        labels = sorted(nodes)
        structure = CYCLES[split]
    else:
        structure = rng.choice(operator_pool(cfg["data_seed"], split, depth))
        low = 1 if modulus < 97 else 0
        problem = [(op, rng.randrange(low, modulus)) for op in structure]
        start = rng.randrange(modulus)
        states = [f"{s:02}" for s in state_states(problem, start, depth, modulus)]
        instructions = ", ".join(f"{op}{n}" for op, n in problem)
        rule = f"Apply updates left to right, reducing modulo {modulus} each time. Return exactly two digits."
        labels = [f"{n:02}" for n in range(modulus)]
    template_id, layout = _pick_layout(cfg, split, rng)
    unassisted = layout.format(items=instructions, start=start) + " " + rule
    prefix = unassisted
    if hidden > 1:
        prefix += f" The verified state after {hidden - 1} steps is {states[hidden - 1]}."
    if len(states) != depth + 1 or any(state not in labels for state in states):
        raise ValueError(f"Invalid solver state: {case_id}")
    return dict(id=case_id, family=family, depth=depth, template=template_id, structure=structure,
                problem=problem, start=start, hidden=hidden, before=states[hidden - 1],
                state=states[hidden], answer=states[-1], labels=labels, prompt=prefix,
                state_prompt=f"{prefix} What is the state after exactly {hidden} steps?",
                final_prompt=f"{prefix} What is the state after exactly {depth} steps?",
                multi_prompt=f"{unassisted} What is the state after exactly {depth} steps?")


def stream(cfg, split, seed, forbidden=()):
    seen = set(forbidden)
    for index in range(split_size(cfg, split)):
        for retry in range(100):
            row = synthetic(cfg, split, seed, index, retry)
            keys = {normalized(row[key]) for key in ("state_prompt", "final_prompt", "multi_prompt")}
            # Ignore edge listing order when checking duplicate pointer problems.
            keys.add(digest([row["family"], row["start"], row["depth"],
                             sorted(row["problem"]) if row["family"] == "pointer" else row["problem"]]))
            if seen.isdisjoint(keys):
                seen.update(keys)
                yield row
                break
        else:
            raise ValueError(f"Cannot generate unique case {row['id']}")


_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def arithmetic(expression):
    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * evaluate(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
            return _ARITHMETIC[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError("Unsupported arithmetic")
    if len(expression) > 160:
        raise ValueError("Oversized arithmetic")
    return evaluate(ast.parse(expression.replace(",", "").strip(), mode="eval").body)


def step_pair(row):
    solution = row["solution"].split("####", 1)[0]
    annotations = list(re.finditer(r"<<([^<>]+)=([^<>]+)>>", solution))
    if len(annotations) < 2:
        return None
    try:
        values = []
        for match in annotations:
            expression, result = match.groups()
            value = arithmetic(expression)
            if value != arithmetic(result):
                return None
            values.append(value)
        if values[-1] != Fraction(row["answer"]):
            return None
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return None
    # Keep the prefix before the hidden sentence and the next verified equation as target.
    hidden = annotations[-2]
    boundary = max(solution.rfind("\n", 0, hidden.start()),
                   *(match.end() - 1 for match in re.finditer(r"[.!?]\s+", solution[:hidden.start()])), -1) + 1
    if any(match.start() >= boundary for match in annotations[:-2]):
        return None
    step = solution[boundary:hidden.end()].strip()
    prefix = solution[:boundary].strip()
    prompt = f"{row['prompt']}\nVerified solution prefix:\n{prefix}\nSolve the original problem. Return the final number only."
    teacher_prompt = (f"{row['prompt']}\nVerified solution prefix:\n{prefix}\n{step}\n"
                      f"Solve the original problem. Return the final number only.")
    return {**row, "prompt": prompt, "teacher_prompt": teacher_prompt,
            "answer": str(values[-1]), "hidden_step": step, "original_prompt": row["prompt"]}


def parquet_rows(repo, filename, revision):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=2048):
            yield from batch.to_pylist()


def gsm(cfg, split):
    rows = []
    for index, row in enumerate(parquet_rows("openai/gsm8k", f"main/{split}-00000-of-00001.parquet",
                                            cfg["gsm_revision"])):
        case_id = f"gsm8k-{split}-{index}"
        try:
            answer = str(Fraction(row["answer"].rsplit("####", 1)[1].strip().replace(",", "")))
            prompt = row["question"]
        except (ValueError, IndexError, KeyError) as error:
            raise ValueError(f"Invalid source row {case_id}") from error
        rows.append(dict(id=case_id, family="gsm8k", prompt=prompt, answer=answer, solution=row["answer"]))
    random.Random(f"{cfg['data_seed']}:gsm:{split}").shuffle(rows)
    return rows


def anchor_rows(cfg, tokenizer, seen):
    repo = "Salesforce/wikitext"
    filename = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
    documents = []
    title, paragraphs = None, []
    for row in parquet_rows(repo, filename, cfg["anchor_revision"]):
        text = row["text"].strip()
        if re.fullmatch(r"= [^=]+ =", text):
            if title and paragraphs:
                documents.append((title, "\n".join(paragraphs)))
                if len(documents) >= 1600:
                    break
            title, paragraphs = text, []
        elif title and text and not text.startswith("="):
            paragraphs.append(text)
    random.Random(f"{cfg['data_seed']}:anchor").shuffle(documents)
    for title, text in documents:
        doc = digest(normalized(title))
        ids = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=256)
        content = normalized(tokenizer.decode(ids))
        if len(ids) > 1 and doc not in seen and content not in seen:
            seen.update((doc, content))
            yield {"id": f"wikitext-{doc}", "family": "anchor", "tokens": ids}


def take_unique(rows, count, seen):
    selected = []
    for row in rows:
        key = normalized(row["prompt"])
        if row["id"] in seen or key in seen:
            continue
        seen.update((key, row["id"]))
        selected.append(row)
        if len(selected) == count:
            return selected
    raise ValueError(f"Source exhausted at {len(selected)} of {count} rows")


def bbh_rows(cfg):
    for task in BBH_TASKS:
        url = f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/{cfg['bbh_revision']}/bbh/{task}.json"
        with urlopen(url, timeout=60) as response:
            rows = json.load(response)["examples"]
        order = list(enumerate(rows))
        random.Random(f"{cfg['data_seed']}:{task}").shuffle(order)
        yield task, [dict(id=f"bbh-{task}-{i}", family="bbh", task=task, prompt=row["input"],
                          answer=row["target"]) for i, row in order]


def forbidden_prompts(splits):
    return {normalized(row[key]) for rows in splits.values() for row in rows
            for key in ("state_prompt", "final_prompt", "multi_prompt")}


def prepare(cfg):
    root = cfg["work_dir"] / "data"
    if (root / "manifest.json").exists():
        verify(cfg)
        return
    tokenizer = tokenizer_for(cfg)
    splits = {split: list(stream(cfg, split, cfg["data_seed"])) for split in ("validation", "test", "ood")}
    forbidden = forbidden_prompts(splits)
    structures = {(r["family"], r["depth"], tuple(r["structure"])) for rows in splits.values() for r in rows}
    online = {}
    for seed in cfg["seeds"]:
        rows = list(stream(cfg, "train", seed, forbidden))
        if any((r["family"], r["depth"], tuple(r["structure"])) in structures for r in rows):
            raise ValueError(f"Online structure leaks held-out data at seed {seed}")
        online[str(seed)] = summary(rows)
    seen = set(forbidden)
    train = iter(gsm(cfg, "train"))
    for name, count in (("grpo_train", 512), ("grpo_validation", 128), ("grpo_probe", 32)):
        splits[name] = take_unique(train, count, seen)
    splits["gsm_test"] = take_unique(gsm(cfg, "test"), 200, seen)
    candidates = []
    examined = 0
    for row in train:
        examined += 1
        pair = step_pair(row)
        keys = {row["id"], normalized(row["prompt"])}
        if pair is not None:
            keys.update(normalized(pair[key]) for key in ("prompt", "teacher_prompt"))
        if pair is not None and seen.isdisjoint(keys):
            candidates.append(pair)
            seen.update(keys)
    splits["distill_candidates"] = candidates
    anchors = list(anchor_rows(cfg, tokenizer, seen))[:1224]
    if len(anchors) != 1224:
        raise ValueError(f"Only {len(anchors)} eligible anchor documents")
    splits["anchor_train"], splits["anchor_validation"] = anchors[:1024], anchors[1024:]
    splits["svamp"] = take_unique((
        dict(id=f"svamp-{row['ID']}", family="svamp", prompt=f"{row['Body']} {row['Question']}",
             answer=str(Fraction(str(row["Answer"]))))
        for row in parquet_rows("ChilleD/SVAMP", "data/test-00000-of-00001.parquet", cfg["svamp_revision"])
    ), 200, seen)
    splits["bbh"] = [row for _, rows in bbh_rows(cfg) for row in take_unique(rows, 20, seen)]
    manifest = dict(config=identity(cfg), generator_sha256=file_hash(Path(__file__)),
                    source={"gsm8k": ["openai/gsm8k", cfg["gsm_revision"]],
                            "svamp": ["ChilleD/SVAMP", cfg["svamp_revision"]],
                            "bbh": ["suzgunmirac/BIG-Bench-Hard", cfg["bbh_revision"]],
                            "anchor": ["Salesforce/wikitext", cfg["anchor_revision"]]},
                    tokenizer_sha256=digest(tokenizer.chat_template), splits={}, online=online,
                    filtering={"gsm8k_examined": examined, "arithmetic_passed": len(candidates),
                               "teacher_passed": None})
    review = [r for i, r in enumerate(stream(cfg, "train", cfg["seeds"][0], forbidden)) if i < 40]
    write_rows(root / "review-40.jsonl", review)
    for name, rows in splits.items():
        path = root / f"{name}.jsonl"
        write_rows(path, rows)
        manifest["splits"][name] = {**summary(rows), "sha256": file_hash(path)}
    write_json(root / "manifest.json", manifest)
    return manifest


def summary(rows):
    return {"count": len(rows), "content_sha256": digest(rows),
            "strata": dict(Counter(f"{r['family']}:{r.get('task', r.get('depth', '-'))}" for r in rows))}


def verify(cfg):
    path = cfg["work_dir"] / "data" / "manifest.json"
    manifest = read_json(path)
    if manifest["config"] != identity(cfg) or manifest["generator_sha256"] != file_hash(Path(__file__)):
        raise ValueError("Locked data configuration or generator changed")
    for name, split in manifest["splits"].items():
        if file_hash(path.with_name(f"{name}.jsonl")) != split["sha256"]:
            raise ValueError(f"Locked split checksum mismatch: {name}")
    return manifest


def split_rows(cfg, name):
    return read_rows(cfg["work_dir"] / "data" / f"{name}.jsonl")
