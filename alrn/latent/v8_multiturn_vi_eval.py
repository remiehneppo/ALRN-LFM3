"""Multi-turn (20 x 3 turns) and Vietnamese reasoning (30 problems) paired stress evaluation."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from ..__main__ import exclusive
from ..common import digest, file_hash, read_rows, write_json, write_rows
from ..data import render
from .scoring import number, rollout, verify_completion
from .v8_bench_analysis import _bootstrap_metric_stats, paired_contingency, summarize_branch
from .v8_infer import DEFAULT_CHECKPOINT, MODEL_ID, REVISION, load_for_inference
from .v8_pilot import WARMUP_ROW, PilotJournal, collect_provenance
from .v8_scratchpad import bypass_v8, clear_v8_cache, detach_v8

EN_SUFFIX = "\nAfter thinking, give only the final answer."
VI_SUFFIX = "\nSau khi suy luận, chỉ ghi đáp án số cuối cùng."


def build_multiturn_math20() -> list[dict]:
    """Build 20 deterministic, unambiguous 3-turn English math dialogues (60 turns total)."""
    specs = [
        ("mt-01", "apples",
         "Maya picks 14 apples in the morning and 9 more in the afternoon. How many apples does she have?",
         23,
         "She gives 6 apples to her neighbor and buys 12 more at the market. How many apples does she have now?",
         29,
         "If she packs all her apples plus 11 oranges into baskets of 8 fruits each, how many full baskets does she fill?",
         5),
        ("mt-02", "books",
         "A library shelf holds 48 novels and 35 history books. How many books are on the shelf?",
         83,
         "Students borrow 19 books in the morning and return 7 books at noon. How many books are on the shelf now?",
         71,
         "If 25 new science books are added, how many more books are on the shelf now than at the very start?",
         13),
        ("mt-03", "bakery",
         "A baker makes 6 trays of croissants with 12 croissants per tray. How many croissants did she bake?",
         72,
         "She sells 45 croissants in the first hour and bakes 18 more. How many croissants remain?",
         45,
         "Each croissant sells for $3. If she sells all remaining croissants too, how many dollars will she earn from all croissants sold today?",
         270),
        ("mt-04", "train",
         "A train leaves Station A with 120 passengers. At Station B, 35 get off and 50 get on. How many passengers are on the train?",
         135,
         "At Station C, one-third of the passengers get off and 15 new passengers board. How many passengers are on the train now?",
         105,
         "If each passenger currently on the train has 2 pieces of luggage, how many pieces of luggage are on the train in total?",
         210),
        ("mt-05", "savings",
         "Liam saves $18 per week for 5 weeks. How much money has he saved?",
         90,
         "He spends $34 on a backpack and then receives $24 for mowing a lawn. How much money does he have now?",
         80,
         "How many more dollars does he need to buy a $125 bicycle?",
         45),
        ("mt-06", "garden",
         "A gardener plants 7 rows of tomato plants with 15 plants in each row. How many tomato plants did he plant?",
         105,
         "Frost damages 17 plants, so he removes them and plants 22 new plants. How many healthy tomato plants does he have?",
         110,
         "If each healthy plant produces 4 tomatoes, how many tomatoes will he harvest in total?",
         440),
        ("mt-07", "cinema",
         "Adult cinema tickets cost $12 and child tickets cost $8. A group buys 4 adult tickets and 5 child tickets. What is the total ticket cost in dollars?",
         88,
         "The group also buys 3 tubs of popcorn at $6 each and uses a $10 discount coupon on the entire order. What is the final bill in dollars?",
         96,
         "If 4 adults split the final bill equally, how many dollars does each adult pay?",
         24),
        ("mt-08", "tank",
         "A water tank starts with 240 liters. A pipe pumps in 35 liters per minute for 4 minutes. How many liters are in the tank?",
         380,
         "Then a drain removes 25 liters per minute for 6 minutes. How many liters remain in the tank?",
         230,
         "How many fewer liters are in the tank now than at the start?",
         10),
        ("mt-09", "warehouse",
         "A warehouse has 18 crates, each containing 24 bottles of juice. How many bottles are there in total?",
         432,
         "Workers ship out 7 full crates and then receive a delivery of 60 loose bottles. How many bottles are in the warehouse now?",
         324,
         "If bottles are repacked into boxes of 12, how many boxes are needed for all bottles currently in the warehouse?",
         27),
        ("mt-10", "bike",
         "Noah cycles 16 kilometers per hour for 3 hours on Saturday. How many kilometers did he ride?",
         48,
         "On Sunday he rides 20 kilometers per hour for 2 hours. What is his total distance in kilometers over the two days?",
         88,
         "If his goal for the whole week is 120 kilometers, how many kilometers does he still need to ride?",
         32),
        ("mt-11", "cafe",
         "A cafe sells 64 coffees on Monday and 25% more coffees on Tuesday. How many coffees did it sell on Tuesday?",
         80,
         "On Wednesday it sells half as many coffees as Monday and Tuesday combined. How many coffees did it sell on Wednesday?",
         72,
         "What is the total number of coffees sold across Monday, Tuesday, and Wednesday?",
         216),
        ("mt-12", "classroom",
         "A school has 4 classes with 28 students in each class. How many students are there in total?",
         112,
         "On Friday, 9 students are absent and 5 new transfer students join the school. How many students are present on Friday?",
         108,
         "If the students present on Friday are divided into 9 equal teams, how many students are on each team?",
         12),
        ("mt-13", "printing",
         "A printer prints 32 pages per minute. How many pages does it print in 15 minutes?",
         480,
         "Another slower printer prints 18 pages per minute for 10 minutes. Together, how many total pages have both printers printed?",
         660,
         "If all those pages are stapled into booklets of 20 pages each, how many booklets are made?",
         33),
        ("mt-14", "basketball",
         "In game one, a team scores 19 two-point shots and 8 three-point shots, plus 11 free throws worth 1 point each. What was their total score?",
         73,
         "In game two, they score 15 points more than in game one. What was their score in game two?",
         88,
         "How many total points did the team score across both games?",
         161),
        ("mt-15", "concert",
         "A hall has 15 rows with 22 seats per row. How many seats are in the hall?",
         330,
         "For tonight's concert, 285 seats are sold and 15 seats are reserved for staff. How many empty seats remain?",
         30,
         "If general tickets cost $20 each, how many dollars were collected from the 285 sold seats?",
         5700),
        ("mt-16", "candies",
         "Two jars hold candies: Jar A has 54 candies and Jar B has twice as many as Jar A. How many candies are in both jars combined?",
         162,
         "Emma moves 18 candies from Jar B into Jar A, then eats 6 candies from Jar A. How many candies are now in Jar A?",
         66,
         "After those changes, how many more candies are in Jar B than in Jar A?",
         24),
        ("mt-17", "flowers",
         "A florist has 96 roses and uses 8 roses per bouquet. How many bouquets can she make?",
         12,
         "She sells 9 bouquets at $15 each. How many dollars does she earn from selling them?",
         135,
         "She then buys 40 more roses and combines them with her leftover roses. How many roses does she have now?",
         64),
        ("mt-18", "parking",
         "A parking lot has 3 floors with 45 cars on each floor. How many cars are parked in the lot?",
         135,
         "During lunch, 28 cars leave and 19 cars enter. How many cars are in the parking lot now?",
         126,
         "If the lot has 180 total spaces, how many spaces are currently empty?",
         54),
        ("mt-19", "reading",
         "Olivia reads 27 pages on Monday and 33 pages on Tuesday. How many pages has she read?",
         60,
         "Her book has 210 pages. After reading 45 more pages on Wednesday, how many pages are left to finish the book?",
         105,
         "If she wants to finish the remaining pages evenly over 5 days, how many pages must she read per day?",
         21),
        ("mt-20", "eggs",
         "A farm collects 150 eggs on Monday and 180 eggs on Tuesday. How many eggs were collected over the two days?",
         330,
         "Thirty eggs cracked and were discarded, and the rest were packed into cartons of 12 eggs. How many full cartons were packed?",
         25,
         "If each full carton sells for $4, how many dollars does the farm make from selling all full cartons?",
         100),
    ]
    dialogues = []
    for did, topic, p1, a1, p2, a2, p3, a3 in specs:
        turns = [
            {"turn_index": 1, "prompt": p1 + EN_SUFFIX, "answer": str(a1)},
            {"turn_index": 2, "prompt": p2 + EN_SUFFIX, "answer": str(a2)},
            {"turn_index": 3, "prompt": p3 + EN_SUFFIX, "answer": str(a3)},
        ]
        for t in turns:
            if number(t["answer"]) is None:
                raise ValueError(f"Invalid target in {did} turn {t['turn_index']}")
        dialogues.append({"id": did, "family": "multiturn_math", "topic": topic, "turns": turns})
    return dialogues


def build_vi_reasoning30() -> list[dict]:
    """Build 30 unambiguous Vietnamese math & logic word problems with exact verified answers."""
    specs = [
        ("vi-01", "arithmetic", "Lan có 45 quyển vở. Lan cho em 12 quyển và mua thêm 18 quyển nữa. Hỏi Lan có tất cả bao nhiêu quyển vở?", "51"),
        ("vi-02", "arithmetic", "Một cửa hàng buổi sáng bán được 125 kg gạo, buổi chiều bán được nhiều hơn buổi sáng 35 kg. Hỏi cả ngày cửa hàng bán được bao nhiêu kg gạo?", "285"),
        ("vi-03", "ratio", "Tổng số tuổi của hai anh em là 28 tuổi. Anh hơn em 6 tuổi. Hỏi anh bao nhiêu tuổi?", "17"),
        ("vi-04", "speed", "Một ô tô đi từ A đến B với vận tốc 54 km/giờ trong 3 giờ 30 phút. Hỏi quãng đường AB dài bao nhiêu km?", "189"),
        ("vi-05", "percent", "Một chiếc áo giá niêm yết 300000 đồng được giảm giá 20%. Hỏi giá bán sau khi giảm là bao nhiêu đồng?", "240000"),
        ("vi-06", "division", "Có 156 học sinh xếp đều thành các hàng, mỗi hàng có 12 học sinh. Hỏi xếp được bao nhiêu hàng?", "13"),
        ("vi-07", "geometry", "Một hình chữ nhật có chiều dài 18 cm và chiều rộng bằng một nửa chiều dài. Tính diện tích hình chữ nhật đó theo cm2.", "162"),
        ("vi-08", "system", "Mua 3 quyển sách và 2 cái bút hết 95000 đồng. Biết 1 cái bút giá 10000 đồng. Hỏi 1 quyển sách giá bao nhiêu đồng?", "25000"),
        ("vi-09", "rate", "Một vòi nước chảy vào bể mỗi phút được 15 lít. Sau 24 phút thì đầy bể. Hỏi bể chứa được bao nhiêu lít nước?", "360"),
        ("vi-10", "fraction", "Một tấm vải dài 48 m. Người ta cắt lấy 3/8 tấm vải để may áo. Hỏi phần vải còn lại dài bao nhiêu mét?", "30"),
        ("vi-11", "profit", "Một người nhập 50 kg cam với giá 20000 đồng/kg và bán hết với giá 26000 đồng/kg. Hỏi người đó lãi bao nhiêu đồng?", "300000"),
        ("vi-12", "average", "Điểm 4 bài kiểm tra của Minh lần lượt là 7, 8, 9, 8. Hỏi điểm trung bình cộng của Minh là bao nhiêu?", "8"),
        ("vi-13", "work", "Đội A trồng được 120 cây trong 4 ngày, đội B trồng được 180 cây trong 5 ngày. Hỏi mỗi ngày cả hai đội trồng được tổng cộng bao nhiêu cây?", "66"),
        ("vi-14", "logic_age", "Hiện nay mẹ 36 tuổi, con 9 tuổi. Hỏi sau mấy năm nữa thì tuổi mẹ gấp 3 lần tuổi con? (Ví dụ: nếu hiện tại 36 và 9, sau x năm là 36+x = 3*(9+x))", None),
    ]
    # Replace vi-14 with crisp integer solution and complete all 30 items cleanly.
    specs[13] = ("vi-14", "age", "Hiện nay bố 38 tuổi và con 10 tuổi. Hỏi sau mấy năm nữa thì tuổi bố gấp 3 lần tuổi con?", "4")
    specs.extend([
        ("vi-15", "cycle", "Hôm nay là thứ Hai. Hỏi 45 ngày nữa là thứ mấy (ghi 2 cho thứ Hai, 3 cho thứ Ba, ..., 7 cho thứ Bảy, 8 cho Chủ nhật)?", "5"),
        ("vi-16", "percent", "Một lớp có 40 học sinh, trong đó 65% là học sinh giỏi. Hỏi lớp đó có bao nhiêu học sinh giỏi?", "26"),
        ("vi-17", "speed", "Hai xe đi ngược chiều nhau từ hai tỉnh cách nhau 210 km, khởi hành cùng lúc. Vận tốc xe thứ nhất là 40 km/giờ, xe thứ hai là 30 km/giờ. Hỏi sau mấy giờ hai xe gặp nhau?", "3"),
        ("vi-18", "arithmetic", "Một xưởng may ngày đầu may được 240 chiếc áo, ngày thứ hai may được bằng 3/4 ngày đầu. Hỏi cả hai ngày xưởng may được bao nhiêu chiếc áo?", "420"),
        ("vi-19", "geometry", "Chu vi một khu vườn hình vuông là 64 m. Tính diện tích khu vườn đó theo m2.", "256"),
        ("vi-20", "coins", "An có 12 tờ tiền gồm loại 5000 đồng và 10000 đồng, tổng số tiền là 85000 đồng. Hỏi An có bao nhiêu tờ 10000 đồng?", "5"),
        ("vi-21", "ratio", "Tỉ số giữa số bi của Nam và Hùng là 2/5. Biết Hùng nhiều hơn Nam 18 viên bi. Hỏi Nam có bao nhiêu viên bi?", "12"),
        ("vi-22", "mixture", "Trộn 3 kg đường với 12 kg nước để được nước đường. Hỏi tỉ lệ phần trăm đường trong hỗn hợp là bao nhiêu (chỉ ghi số phần trăm)?", "20"),
        ("vi-23", "combinatorics", "Từ 4 chữ số 1, 2, 3, 4 có thể lập được bao nhiêu số tự nhiên có 2 chữ số khác nhau?", "12"),
        ("vi-24", "discount", "Một mặt hàng tăng giá 10% từ mức 200000 đồng, sau đó lại giảm 10% trên giá mới. Hỏi giá cuối cùng là bao nhiêu đồng?", "198000"),
        ("vi-25", "sequence", "Tính tổng các số tự nhiên chẵn từ 2 đến 20 (gồm cả 2 và 20).", "110"),
        ("vi-26", "logic", "Trong một phòng có 6 người, mỗi người bắt tay với tất cả những người khác đúng 1 lần. Hỏi có tất cả bao nhiêu cái bắt tay?", "15"),
        ("vi-27", "work", "Một công việc nếu làm một mình thì A xong trong 6 giờ, B xong trong 3 giờ. Hỏi nếu cả hai cùng làm thì sau mấy giờ xong công việc?", "2"),
        ("vi-28", "inventory", "Một kho chứa 450 tấn gạo. Tuần đầu xuất 1/3 số gạo, tuần hai xuất tiếp 120 tấn. Hỏi trong kho còn lại bao nhiêu tấn gạo?", "180"),
        ("vi-29", "decimals", "Một thanh sắt dài 12,5 m được cắt thành các đoạn bằng nhau, mỗi đoạn dài 2,5 m. Hỏi cắt được bao nhiêu đoạn?", "5"),
        ("vi-30", "system", "Một trang trại có tất cả 36 con vừa gà vừa thỏ. Đếm tổng số chân được 100 chân. Hỏi trang trại có bao nhiêu con thỏ?", "14"),
    ])
    rows = []
    for qid, cat, prompt, ans in specs:
        if number(ans) is None:
            raise ValueError(f"Invalid Vietnamese gold on {qid}: {ans}")
        rows.append({
            "id": qid,
            "family": "gsm1k",  # numeric grading
            "vi_category": cat,
            "prompt": prompt + VI_SUFFIX,
            "answer": ans,
        })
    return rows


def extract_assistant_reply(completion_text: str, eos_token: str) -> str:
    """Extract visible assistant content after </think> for multi-turn chat history."""
    text = completion_text
    if eos_token:
        text = text.replace(eos_token, "")
    if "</think>" in text:
        after = text.split("</think>", 1)[1].strip()
        if after:
            return after
    return text.strip()


def summarize_multiturn(static_rows: list[dict], b0_rows: list[dict], *, draws: int = 10000, seed: int = 42) -> dict:
    """Summarize per-turn and dialogue-level multi-turn results with dialogue-cluster bootstrap CIs."""
    s_by_d = defaultdict(dict)
    b_by_d = defaultdict(dict)
    for r in static_rows:
        s_by_d[r["dialogue_id"]][int(r["turn_index"])] = r
    for r in b0_rows:
        b_by_d[r["dialogue_id"]][int(r["turn_index"])] = r
    dids = sorted(s_by_d.keys())

    s_cor = np.array([np.mean([int(bool(s_by_d[d][t]["correct"])) for t in (1, 2, 3)]) for d in dids], dtype=np.float64)
    b_cor = np.array([np.mean([int(bool(b_by_d[d][t]["correct"])) for t in (1, 2, 3)]) for d in dids], dtype=np.float64)
    s_tok = np.array([np.mean([float(s_by_d[d][t]["total_completion_tokens"]) for t in (1, 2, 3)]) for d in dids], dtype=np.float64)
    b_tok = np.array([np.mean([float(b_by_d[d][t]["total_completion_tokens"]) for t in (1, 2, 3)]) for d in dids], dtype=np.float64)
    s_sec = np.array([np.mean([float(s_by_d[d][t]["seconds"]) for t in (1, 2, 3)]) for d in dids], dtype=np.float64)
    b_sec = np.array([np.mean([float(b_by_d[d][t]["seconds"]) for t in (1, 2, 3)]) for d in dids], dtype=np.float64)

    s_all3 = np.array([float(all(s_by_d[d][t]["correct"] for t in (1, 2, 3))) for d in dids], dtype=np.float64)
    b_all3 = np.array([float(all(b_by_d[d][t]["correct"] for t in (1, 2, 3))) for d in dids], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(len(dids), size=(draws, len(dids)))
    boot = _bootstrap_metric_stats(s_cor, b_cor, s_tok, b_tok, s_sec, b_sec, idx)
    all3_deltas = (s_all3[idx] - b_all3[idx]).mean(axis=1)
    boot["all_3_turns_correct_delta"] = {
        "static": float(s_all3.mean()),
        "b0": float(b_all3.mean()),
        "point": float(s_all3.mean() - b_all3.mean()),
        "ci95": [float(x) for x in np.quantile(all3_deltas, [0.025, 0.975])],
    }
    boot["unit"] = "dialogue_cluster"
    boot["dialogues"] = len(dids)
    boot["draws"] = draws
    boot["seed"] = seed

    by_turn = {}
    for t in (1, 2, 3):
        st = [s_by_d[d][t] for d in dids]
        bt = [b_by_d[d][t] for d in dids]
        by_turn[f"turn_{t}"] = {
            "b0": summarize_branch(bt),
            "static": summarize_branch(st),
            "paired_cells": paired_contingency(st, bt),
        }

    return {
        "n_dialogues": len(dids),
        "n_turns": len(static_rows),
        "b0": {**summarize_branch(b0_rows), "all_3_turns_correct": int(b_all3.sum())},
        "static": {**summarize_branch(static_rows), "all_3_turns_correct": int(s_all3.sum())},
        "paired_cells_all_turns": paired_contingency(static_rows, b0_rows),
        "by_turn": by_turn,
        "bootstrap": boot,
    }


def run_multiturn_eval(
    *,
    dialogues: list[dict],
    provenance: dict,
    run_fp: str,
    run_turn_fn,
    warmup_fn,
    out_dir: Path,
    eos_token: str = "<|im_end|>",
    block_size: int = 5,
):
    """Run paired 3-turn chat evaluations with SQLite journaling and block alternation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    journal = PilotJournal(out_dir / "progress.sqlite", run_fp, provenance)
    try:
        done = {b: journal.load_done(b) for b in ("b0", "static")}
        done_comps = {b: journal.load_completions(b) for b in ("b0", "static")}
        total_needed = 2 * sum(len(d["turns"]) for d in dialogues)
        if sum(len(done[b]) for b in ("b0", "static")) < total_needed and warmup_fn is not None:
            for b in ("b0", "static"):
                warmup_fn(b)

        for block_idx, start in enumerate(range(0, len(dialogues), block_size)):
            block = dialogues[start:start + block_size]
            order = ("b0", "static") if block_idx % 2 == 0 else ("static", "b0")
            for b in order:
                for dlg in block:
                    did = dlg["id"]
                    messages = []
                    for turn in dlg["turns"]:
                        tid = f"{did}-t{turn['turn_index']}"
                        messages.append({"role": "user", "content": turn["prompt"]})
                        if tid in done[b]:
                            comp_text = done_comps[b][tid]
                        else:
                            rec, comp_text = run_turn_fn(b, dlg, turn, list(messages))
                            rec = {
                                **rec,
                                "id": tid,
                                "dialogue_id": did,
                                "turn_index": int(turn["turn_index"]),
                                "topic": dlg["topic"],
                                "run_fingerprint": run_fp,
                                "branch": b,
                            }
                            journal.record(b, rec, comp_text)
                            done[b][tid] = rec
                            done_comps[b][tid] = comp_text
                        messages.append({"role": "assistant", "content": extract_assistant_reply(comp_text, eos_token)})
                print(f"  [multiturn {b:7s} block {block_idx+1}] done_turns={len(done[b])}/60", flush=True)

        ordered = {}
        for b in ("b0", "static"):
            ordered[b] = [
                done[b][f"{d['id']}-t{t['turn_index']}"]
                for d in dialogues
                for t in d["turns"]
            ]
            write_rows(out_dir / f"transfer-{b}.jsonl", ordered[b])
            write_rows(
                out_dir / f"completions-{b}.jsonl",
                [
                    {"id": f"{d['id']}-t{t['turn_index']}", "branch": b, "completion": done_comps[b][f"{d['id']}-t{t['turn_index']}"]}
                    for d in dialogues
                    for t in d["turns"]
                ],
            )
        summary = summarize_multiturn(ordered["static"], ordered["b0"])
        write_json(out_dir / "analysis.json", summary)
        return summary
    finally:
        journal.close()


def run_vietnamese_eval(
    *,
    rows: list[dict],
    provenance: dict,
    run_fp: str,
    run_one_fn,
    warmup_fn,
    out_dir: Path,
    block_size: int = 15,
):
    """Run paired Vietnamese reasoning evaluation with SQLite journaling and bootstrap CIs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    journal = PilotJournal(out_dir / "progress.sqlite", run_fp, provenance)
    try:
        done = {b: journal.load_done(b) for b in ("b0", "static")}
        done_comps = {b: journal.load_completions(b) for b in ("b0", "static")}
        if sum(len(done[b]) for b in ("b0", "static")) < 2 * len(rows) and warmup_fn is not None:
            for b in ("b0", "static"):
                warmup_fn(b)

        for block_idx, start in enumerate(range(0, len(rows), block_size)):
            block = rows[start:start + block_size]
            order = ("b0", "static") if block_idx % 2 == 0 else ("static", "b0")
            for b in order:
                for row in block:
                    qid = row["id"]
                    if qid in done[b]:
                        continue
                    rec, comp_text = run_one_fn(b, row)
                    rec = {
                        **rec,
                        "vi_category": row["vi_category"],
                        "run_fingerprint": run_fp,
                        "branch": b,
                    }
                    journal.record(b, rec, comp_text)
                    done[b][qid] = rec
                    done_comps[b][qid] = comp_text
                print(f"  [vi {b:7s} block {block_idx+1}] done={len(done[b])}/{len(rows)}", flush=True)

        ordered = {}
        for b in ("b0", "static"):
            ordered[b] = [done[b][r["id"]] for r in rows]
            write_rows(out_dir / f"transfer-{b}.jsonl", ordered[b])
            write_rows(
                out_dir / f"completions-{b}.jsonl",
                [{"id": r["id"], "branch": b, "completion": done_comps[b][r["id"]]} for r in rows],
            )

        s_cor = np.array([int(bool(r["correct"])) for r in ordered["static"]], dtype=np.float64)
        b_cor = np.array([int(bool(r["correct"])) for r in ordered["b0"]], dtype=np.float64)
        s_tok = np.array([float(r["total_completion_tokens"]) for r in ordered["static"]], dtype=np.float64)
        b_tok = np.array([float(r["total_completion_tokens"]) for r in ordered["b0"]], dtype=np.float64)
        s_sec = np.array([float(r["seconds"]) for r in ordered["static"]], dtype=np.float64)
        b_sec = np.array([float(r["seconds"]) for r in ordered["b0"]], dtype=np.float64)
        rng = np.random.default_rng(42)
        idx = rng.integers(len(rows), size=(10000, len(rows)))
        boot = _bootstrap_metric_stats(s_cor, b_cor, s_tok, b_tok, s_sec, b_sec, idx)
        boot["unit"] = "question"
        boot["draws"] = 10000
        boot["seed"] = 42

        summary = {
            "n": len(rows),
            "b0": summarize_branch(ordered["b0"]),
            "static": summarize_branch(ordered["static"]),
            "paired_cells": paired_contingency(ordered["static"], ordered["b0"]),
            "bootstrap": boot,
        }
        write_json(out_dir / "analysis.json", summary)
        return summary
    finally:
        journal.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--cap", type=int, default=1024)
    parser.add_argument("--gate-scale", type=float, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=Path("runs/v8-eval-datasets"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.dataset_dir.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    dialogues = build_multiturn_math20()
    vi_rows = build_vi_reasoning30()
    mt_path = args.dataset_dir / "multiturn_math20.jsonl"
    vi_path = args.dataset_dir / "vi_reasoning30.jsonl"
    write_rows(mt_path, dialogues)
    write_rows(vi_path, vi_rows)
    write_json(args.dataset_dir / "multiturn_math20-manifest.json", {
        "dataset": "multiturn_math20", "dialogues": len(dialogues), "turns": 60,
        "questions_sha256": digest(dialogues), "file_sha256": file_hash(mt_path),
    })
    write_json(args.dataset_dir / "vi_reasoning30-manifest.json", {
        "dataset": "vi_reasoning30", "row_count": len(vi_rows),
        "questions_sha256": digest(vi_rows), "file_sha256": file_hash(vi_path),
    })

    with exclusive(args.output / ".mt_vi.lock"):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
        gpu_name = torch.cuda.get_device_name()
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=REVISION, code_revision=REVISION, trust_remote_code=True,
            attn_implementation="sdpa", dtype=torch.bfloat16, device_map={"": "cuda"},
        ).eval()
        detach_v8(model)
        load_for_inference(model, args.checkpoint, args.gate_scale)

        settings = GenerationConfig(
            max_new_tokens=args.cap, do_sample=False,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            use_cache=True, disable_compile=True,
        )

        def _warmup(branch: str):
            clear_v8_cache(model)
            if branch == "b0":
                with bypass_v8(model):
                    rollout(model, tokenizer, WARMUP_ROW, min(32, args.cap), sampling=None, copies=1)
            else:
                rollout(model, tokenizer, WARMUP_ROW, min(32, args.cap), sampling=None, copies=1)

        @torch.inference_mode()
        def _run_turn(branch: str, dlg: dict, turn: dict, messages: list[dict]):
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, enable_thinking=True, add_generation_prompt=True,
            )
            inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(model.device)
            clear_v8_cache(model)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if branch == "b0":
                    with bypass_v8(model):
                        out = model.generate(**inputs, generation_config=settings)
                else:
                    out = model.generate(**inputs, generation_config=settings)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            gen_ids = out[0, inputs.input_ids.shape[1]:].tolist()
            if tokenizer.eos_token_id in gen_ids:
                gen_ids = gen_ids[:gen_ids.index(tokenizer.eos_token_id) + 1]
            row_proxy = {"id": f"{dlg['id']}-t{turn['turn_index']}", "family": "gsm1k", "answer": turn["answer"]}
            ver = verify_completion(tokenizer, gen_ids, row_proxy, args.cap)
            rec = {
                "id": row_proxy["id"],
                "family": "multiturn_math",
                "correct": bool(ver["correct"]),
                "answer": ver["answer"],
                "expected": turn["answer"],
                "thinking_tokens": int(ver["thinking_tokens"]),
                "total_completion_tokens": int(ver["output_tokens"]),
                "format_status": ver["format_status"],
                "stop_reason": ver["stop_reason"],
                "seconds": float(elapsed),
            }
            return rec, tokenizer.decode(gen_ids, skip_special_tokens=False)

        def _run_vi(branch: str, row: dict):
            # Use raw Vietnamese prompt (already contains Vietnamese final-answer suffix).
            rendered = render(tokenizer, row["prompt"])
            clear_v8_cache(model)
            if branch == "b0":
                with bypass_v8(model):
                    res = rollout(model, tokenizer, row, args.cap, sampling=None, copies=1, prompt=rendered)[0]
            else:
                res = rollout(model, tokenizer, row, args.cap, sampling=None, copies=1, prompt=rendered)[0]
            rec = {
                "id": row["id"],
                "family": "vi_math",
                "correct": bool(res["correct"]),
                "answer": res["answer"],
                "expected": row["answer"],
                "thinking_tokens": int(res["thinking_tokens"]),
                "total_completion_tokens": int(res["output_tokens"]),
                "format_status": res["format_status"],
                "stop_reason": res["stop_reason"],
                "seconds": float(res["seconds"]),
            }
            return rec, tokenizer.decode(res["completion_ids"], skip_special_tokens=False)

        mt_prov = collect_provenance(
            tokenizer=tokenizer, gpu_name=gpu_name, cap=args.cap, block_size=5,
            questions_sha256=digest(dialogues), questions_source=str(mt_path),
            checkpoint=args.checkpoint, gate_scale=args.gate_scale,
        )
        vi_prov = collect_provenance(
            tokenizer=tokenizer, gpu_name=gpu_name, cap=args.cap, block_size=15,
            questions_sha256=digest(vi_rows), questions_source=str(vi_path),
            checkpoint=args.checkpoint, gate_scale=args.gate_scale,
        )

        mt_summary = run_multiturn_eval(
            dialogues=dialogues, provenance=mt_prov, run_fp=digest(mt_prov),
            run_turn_fn=_run_turn, warmup_fn=_warmup, out_dir=args.output / "multiturn",
            eos_token=tokenizer.eos_token,
        )
        vi_summary = run_vietnamese_eval(
            rows=vi_rows, provenance=vi_prov, run_fp=digest(vi_prov),
            run_one_fn=_run_vi, warmup_fn=_warmup, out_dir=args.output / "vietnamese",
        )
        write_json(args.output / "report.json", {"multiturn": mt_summary, "vietnamese": vi_summary})
        print(
            f"[multiturn] b0={mt_summary['b0']['correct']}/60 (all3={mt_summary['b0']['all_3_turns_correct']}/20) | "
            f"static={mt_summary['static']['correct']}/60 (all3={mt_summary['static']['all_3_turns_correct']}/20)",
            flush=True,
        )
        print(
            f"[vietnamese] b0={vi_summary['b0']['correct']}/30 ({vi_summary['b0']['accuracy']*100:.1f}%) | "
            f"static={vi_summary['static']['correct']}/30 ({vi_summary['static']['accuracy']*100:.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
