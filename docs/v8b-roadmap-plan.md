# Kế hoạch Triển khai Phase `v8b`: Tối ưu Độ chính xác cho `v8-static` trên `LiquidAI/LFM3-1.7B`

Tài liệu này phân tích sâu kiến trúc và dữ liệu hiện tại của nhánh **`v8-static` (`K=8, T=0`)** sau xác nhận 3 seeds và đánh giá cap dài (`1024 / 2048 / 4096`) tại [results-v8.md](results-v8.md), đồng thời khóa kế hoạch triển khai 4 giai đoạn cho **Phase `v8b`** (`v8b-0` → `v8b-1` → `v8b-2` → `v8b-3`).

---

## 1. Phân tích sâu Kiến trúc & Dữ liệu hiện tại (Chẩn đoán gốc rễ)

### 1.1 Tổng hợp hiện trạng `v8-static` sau xác nhận 3 seeds & đánh giá cap dài
* **Kiến trúc hiện tại (`alrn/latent/v8_scratchpad.py`):**
  * Gắn `K = 8` learnable memory slots (`T = 0`, `rank = 32`, **`598,080` tham số** = `0.035%` backbone) vào đúng 4 tầng Global Attention `[6, 10, 14, 18]` của `LiquidAI/LFM3-1.7B` (đóng băng hoàn toàn).
  * Cơ chế đọc bộ nhớ: `out = out_b0 + tanh(readout_gate) * CrossAttn(q_tok, K_mem, V_mem)` áp dụng từ vị trí prompt cuối `P - 1` trở đi. Bảo toàn `100%` `short-conv` state, `1×` KV cache, overhead decode chỉ `~2.2%`, và `0 / 1.500` lỗi `invalid_thinking` qua cả 3 seeds.
* **Đường Pareto thực tế trên `Math 400` (`200` GSM8K + `200` SVAMP, 3 seeds):**
  * Ở `cap = 1.024`: `v8-static` đạt **`86.83%`** vs `b0 = 82.50%` (**`+4.33%`**, CI `[+1.25%, +7.50%]`), rẻ token **`3.0×`** (`175.7` vs `524.5` tok/bài đúng), `p95` nhanh **`2.4×`** (`5.97s` vs `14.41s`).
  * Ở `cap = 2.048 / 4.096`: `b0` hồi phục `36/61` (`91.50%`) và `44/61` (`93.50%`) bài chạm trần; `v8-static` giữ **`86.83%`** (`0/1.200` chạm cap) → khoảng trống trần accuracy là **`-4.67%` (ở 2048)** đến **`-6.67%` (ở 4096)**.

### 1.2 Phân tích lỗi 3 seeds (`v8-static` vs `b0@4096`)
Kiểm toán trực tiếp toàn bộ `374` bài mà `b0@4096` giải đúng cho thấy:
* **`309 / 374` (`82.6%`):** Cả 3 seeds `v8-static` đều giải đúng.
* **`43 / 374`:** Chỉ `1/3` seed sai (nhiễu biên độ dừng sớm).
* **`12 / 374`:** `2/3` seeds sai.
* **`10 / 374`:** Cả `3/3` seeds sai (`7` GSM8K, `3` SVAMP). Trên 10 bài này, **`b0@4096` cần trung vị `1.349,5` thinking tokens**, trong khi `v8-static` đóng `</think>` sớm ở **`346,5` tokens** và trả lời sai (`100%` kết thúc bằng `<eos>`, không bị chạm cap).
* Trên `42` bài mà `b0` cần `>1.024` tokens, `v8-static` vẫn giải đúng **`68.3%`** chỉ trong `<400` tokens — chứng minh mô hình **đủ năng lực giải bài khó**, nhưng bị ép đóng `</think>` quá sớm.

### 1.3 Kiểm toán dữ liệu sẵn có trên máy (`runs/latent-pilot-v6/data/`)
Đã xác minh giao bằng `0` (`normalized(prompt)`) giữa các split:
* `grpo_train.jsonl`: **`512` bài GSM8K train** (`0` trùng lặp với `gsm_test.jsonl` và `grpo_validation.jsonl`).
* `grpo_validation.jsonl`: **`128` bài GSM8K dev** (chọn siêu tham số & dừng sớm).
* `gsm_test.jsonl` (`200`), `svamp.jsonl` (`200`, giữ **strict zero-shot OOD**), `bbh.jsonl` (`200`), `anchor_train.jsonl` (`1.024`), `anchor_validation.jsonl` (`200` WikiText-103).

### 1.4 Ba nguyên nhân gốc rễ tạo ra khoảng trống `-4.67%` đến `-6.67%`
1. **Lệch miền & độ khó tập train:** `v8-static` hiện chỉ train trên `128` bài synthetic (`pointer`/`mod 11`) + 4 tác vụ BBH ngắn (`~150` tok), **chưa từng thấy bài toán lời văn phức tạp** cần `400–700` tokens.
2. **Phạt độ dài đồng loạt trên cả bài khó:** Công thức `1 - 0.35 * tok / cap` trong `v8_grpo.py` trừ điểm lời giải đúng dài ngay cả trên **mixed groups** (bài khó), tạo động lực "đóng sớm cầu may".
3. **Cổng đọc tĩnh không phân biệt bài dễ/khó:** `readout_gate` của `v8-static` là hằng số cố định cho mọi prompt nên lực nén áp dụng như nhau cho bài `1` phép tính lẫn bài `6` bước suy luận.

---

## 2. Mục tiêu & Cổng Kiểm định (Go / No-Go) đã khóa

* **Phạm vi dữ liệu:** Chỉ dùng `grpo_train.jsonl` (GSM8K train, `0` trùng test) để bổ sung miền toán lời văn vào GRPO, dùng `grpo_validation.jsonl` (128 bài) làm dev chọn cấu hình, và giữ `svamp` (200 bài) + `holdout_100` (OOD + BBH) làm tập Zero-Shot/OOD hoàn toàn độc lập.
* **Ngưỡng Go/No-Go trên `Math 400` (3 seeds `42, 123, 2026`):**
  * Ở `cap = 1.024`: Accuracy **`≥ 90.0%`** (hiện `86.83%`, `b0 = 82.50%`), `0` `invalid_thinking`.
  * Ở `cap = 2.048`: Accuracy **`≥ 90.0%`** (thu hẹp chênh lệch với `b0@2048 = 91.50%` về biên `≥ -1.5%`) trong khi vẫn giữ **`tokens/correct` thấp hơn `b0` ít nhất `2.5×`** và **`p95` thấp hơn ít nhất `2.5×`**.
  * Bảo toàn ngôn ngữ: `WT_NLL ratio ≤ 1.05` (hoặc giữ cơ chế toggle `bypass_v8` cho non-thinking) và audit đúng/sai từng phương trình trong lời giải thích.

---

## 3. Lộ trình Triển khai 4 Giai đoạn (`v8b-0` → `v8b-3`)

```mermaid
flowchart LR
    P0["v8b-0: Zero-Train Gate Sweep (alpha = 0.5..1.0, ~15m)"] --> P1["v8b-1: Group-Conditional GRPO + Hard GSM8K Mix (~40m/seed)"]
    P1 --> P2["v8b-2: Prompt-Conditioned Adaptive Gate (+32K/layer, ~40m/seed)"]
    P2 --> P3["v8b-3: 3-Seed Confirmation (cap 1024/2048/4096) + Step-Level Audit"]
```

### Giai đoạn `v8b-0` — Zero-Train Pareto Sweep (`gate_scale` $\alpha$)
*Mục tiêu: Đo trần cải thiện tức thời không cần train lại (~15 phút GPU).*

* **`[MODIFY]` `alrn/latent/v8_scratchpad.py`:** Thêm `gate_scale: float = 1.0` vào `model._v8_state` và helper `set_v8_gate_scale(model, scale)`:
  ```python
  gate_scale = float(state_box.get("gate_scale", 1.0)) * torch.tanh(scratchpad.readout_gate).to(out.dtype)
  ```
* **`[NEW]` `alrn/latent/v8b_alpha_sweep.py`:** Chấm checkpoint `v8-static` (`seed 123`) với $\alpha \in \{0.50, 0.70, 0.85, 1.00\}$ trên `grpo_validation.jsonl` (128 bài dev) ở `cap = 1024` và `2048` để vẽ đường cong `Accuracy – Tokens – p95` không tốn train.

### Giai đoạn `v8b-1` — Group-Conditional Length Penalty + Hard Word-Math Mix
*Mục tiêu: Chữa tận gốc lỗi đóng sớm trên bài khó mà không làm mất khả năng nén trên bài dễ.*

* **`[NEW]` `alrn/latent/v8b_grpo.py`:**
  1. **Group-Conditional Length Penalty:**
     ```python
     all_correct = all(r["correct"] for r in results)
     # Bài khó (mixed group): ưu tiên 100% accuracy, KHÔNG phạt độ dài.
     # Bài dễ (all-correct group): bật phạt độ dài để nén mạnh & tận dụng 100% nhóm 4/4.
     active_penalty = length_penalty if (all_correct and step > penalty_start) else 0.0
     ```
     Với nhóm `all-correct`, `std(rewards) > 0` tự nhiên nhờ khác biệt độ dài giữa `4` rollout đúng → loại bỏ lãng phí nhóm `4/4` mà tuyệt đối không bao giờ trừng phạt bài khó cần nghĩ sâu.
  2. **Mở rộng tập train GRPO (`224` groups = `128` cũ + `96` GSM8K khó từ `grpo_train.jsonl`):**
     * Lọc `96` bài từ `grpo_train.jsonl` (`0` trùng `gsm_test.jsonl`) nơi `b0` tốn `> 300` tokens hoặc có `mixed groups`, trộn đều với tập synthetic+BBH cũ.
     * Tăng `cap` khi train lên `1536` (VRAM vẫn `< 8 GiB` nhờ micro-batch từng rollout) để bài khó có đủ không gian hoàn thành đúng lời giải.
  3. **WikiText Anchor KL nhẹ (`--wiki-anchor-weight 0.05`):**
     * Cứ mỗi `4` bước update GRPO, cộng 1 bước KL anchor nhỏ trên 1 đoạn từ `anchor_train.jsonl` để giữ `WT_NLL ratio ≤ 1.05` ngay cả khi bật `v8` mặc định.

### Giai đoạn `v8b-2` — Prompt-Conditioned Adaptive Gate (`v8b-adaptive`)
*Chỉ mở nếu `v8b-1` chưa đạt đồng thời `≥ 90%` ở `cap=2048` và `2.5×–3×` rẻ token.*

* **`[MODIFY]` `alrn/latent/v8_scratchpad.py`:**
  * Bổ sung tùy chọn `adaptive_gate=True` vào `LayerScratchpad`: thêm 1 lớp tuyến tính `prompt_gate_proj = nn.Linear(width, num_heads, bias=True)` (khởi tạo `weight = 0`, `bias = 0` → `2 * sigmoid(0) = 1.0`, bảo toàn **100% step-0 parity** với `b0`).
  * Tại pha prefill (tính 1 lần duy nhất trên mean-pooled `hidden_states` hợp lệ của prompt, lưu vào `state_box["cache"]` cùng `(K_mem, V_mem)`):
    $$\alpha_l(x) = 2 \cdot \sigma\big(W_{\text{pg}}^{(l)} \bar{h}_{\text{prompt}}^{(l)} + b_{\text{pg}}^{(l)}\big) \in (0, 2), \qquad \text{gate\_scale}(x) = \alpha_l(x) \cdot \tanh(\text{readout\_gate}_l)$$
  * Chi phí thêm: **`+32,784` tham số/tầng** (`+131K` tổng, tổng `~729K` = `0.042%` backbone), **0 overhead trong pha decode**.

### Giai đoạn `v8b-3` — Xác nhận 3 Seeds & Kiểm toán Bước giải thích (Step-Level Audit)
* **`[MODIFY]` `alrn/latent/v8_safety_eval.py`:**
  * Mở rộng lên `50` bài GSM8K chưa gặp (`[100:150]`).
  * Bổ sung **bộ kiểm tra tính đúng của từng phương trình số học** (`a op b = c`) xuất hiện trong phần lời giải hiển thị (tái sử dụng `arithmetic()` trong `alrn/latent/data.py`), báo riêng tỷ lệ bài có mọi phương trình hiển thị đúng số học và đáp án cuối khớp.
* Chạy xác nhận **3 seeds (`42, 123, 2026`)** cho cấu hình thắng trên `dev` (`v8b-1` hoặc `v8b-2`) trên trọn bộ `Holdout 100` + `Math 400` (`gsm_test` 200 + `svamp` 200 zero-shot) ở cả 3 mức **`cap = 1024 / 2048 / 4096`**.

### (Nhánh phụ độc lập — Nghiên cứu) Sửa lỗi `short_suffix` cho `T=2` SFT
* Nếu muốn kiểm chứng lại giả thuyết recurrence trong một thử nghiệm riêng biệt (không chặn nhánh chính): sửa `_format_trace_steps` trong `alrn/latent/v8_data.py` để ẩn `states[1]` khỏi `short_suffix` rồi chạy lại đúng 40 cặp tráo slot 3 đáp án.

---

## 4. Kế hoạch Kiểm thử & Xác nhận (Verification Plan)

1. **Automated Unit Tests (CPU + CUDA):**
   * Mở rộng `tests/test_v8_scratchpad.py` kiểm chứng `gate_scale` và `adaptive_gate=True` (step-0 parity, prefill+decode == full-sequence cả left/right pad, anti-future-leakage, gradient flow vào `prompt_gate_proj`).
   * Thêm unit test CPU cho `Group-Conditional Length Penalty` và bộ kiểm tra phương trình hiển thị trong `v8_safety_eval.py`.
   ```bash
   ALRN_TEST_CUDA=1 HF_HUB_OFFLINE=1 .venv/bin/python -m unittest tests/test_v8_data.py tests/test_v8_scratchpad.py -v
   ```
2. **Thứ tự chạy thực nghiệm:**
   * `v8b-0` (~15 phút GPU) trên `grpo_validation.jsonl` (128 bài).
   * `v8b-1` vs `v8b-2` (1 seed 42, ~1.5 giờ GPU) trên `grpo_validation.jsonl`, khóa duy nhất 1 ứng viên thắng.
   * `v8b-3` (3 seeds `42, 123, 2026`, `Holdout 100` + `Math 400` ở `cap 1024/2048/4096` + Safety/Step-Audit).

---

## 5. Trạng thái Triển khai (Đã hoàn tất)

* **Unit tests (CPU + CUDA):** `22/22` pass (`tests/test_v8_data.py`, `tests/test_v8_scratchpad.py`, `tests/test_v8b.py`).
* **`v8b-0` (`runs/v8b-0-alpha-sweep`):** `v8-static @ alpha=0.70` thắng trên `grpo_validation.jsonl` (`92.97% @1024`, **`93.75% @2048`** vs `b0 = 92.19%`, rẻ token `2.55×`, `p95` nhanh `2.50×`).
* **`v8b-1` (`runs/v8b-1-static-seed42`) & `v8b-2` (`runs/v8b-2-adaptive-seed42`):** WikiText Anchor KL đạt `WT_NLL ratio = 1.0103` (`v8b-1`) và `1.0038` (`v8b-2`); `v8b-1 @ alpha=0.50` đạt `92.19%` @1024/2048 (`0` cap hits, `2.82×` rẻ token, `3.41×` nhanh `p95`).
* **`v8b-3` (`runs/v8b-3-confirm-a070` & `runs/v8b-3-safety-a070`):** Xác nhận 3 seeds (`42, 123, 2026`) cho `v8-static @ alpha=0.70` đạt **`90.17%` trên Math 400 (`cap=2048/4096`)**, chênh `-1.33%` vs `b0@2048` (CI `[-3.08%, +0.42%]`), rẻ token **`2.59×–2.78×`**, `p95` nhanh **`3.36×`**, `0 / 1.500` `invalid_thinking`, và `WT_NLL ratio = 1.0391 ≤ 1.05`. Báo cáo đầy đủ xem tại [results-v8.md](results-v8.md#10-kết-quả-phase-v8b-v8b-0--v8b-3--tối-ưu-độ-chính-xác--kiểm-định-cổng-gono-go).
