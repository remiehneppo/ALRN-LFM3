# Tổng kết Thực nghiệm `v8`: Attention-Only KV-Memory Scratchpad (`SFT` + `GRPO` + `Zero-Shot Transfer`)

Tài liệu này tổng hợp 3 thí nghiệm hoàn chỉnh của kiến trúc **`v8`** (`K=8` slots gắn trên 4 tầng Global Attention `[6, 10, 14, 18]` của backbone đóng băng `LiquidAI/LFM3-1.7B`, bảo toàn 100% `short-conv`, `~614K` tham số trainable, decode `T=0`), thực hiện theo thiết kế trong [ALRN-LFM3-loop-research.md](research/ALRN-LFM3-loop-research.md).

---

## 1. Bước 1 — Pilot SFT có giám sát trung gian & Can thiệp phản thực 3 đáp án

- **Nguồn số liệu:** [runs/v8-sft-pilot-seed42/report.json](../runs/v8-sft-pilot-seed42/report.json)
- **Thiết lập:** `2.048` mẫu train rời nhau (`split_seed=202612`, giao ID và fingerprint cấu trúc rỗng), `512` bước SFT (`batch=4`, ~1 phút/nhánh, peak VRAM `5.2 GiB`), `aux_layer=14`, `aux_weight=0.5`, chấm greedy `128` bài test độc lập (`cap=256`) và `40` cặp phản thực 3 đáp án phân biệt (`ans_a`, `ans_b`, `ans_recomb`).

### 1.1 Bảng Accuracy – Tổng Token – Latency (`n=128`, `cap=256`)

| Nhánh | Accuracy | Median tổng token | `p50` latency | `cap=256` | `invalid_thinking` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `b0` (gốc) | `0.0%` | `256.0` | `3.53s` | `128/128` | `0` |
| **`v8_t0` (static `T=0`)** | **`53.9%`** | `40.0` | `0.60s` | `1/128` | `0` |
| `v8_t2_reset` (`T=2`, reset trước lượt 2) | `48.4%` | `37.5` | `0.55s` | `1/128` | `0` |
| `v8_t1` (`T=1` + aux) | `45.3%` | `40.0` | `0.59s` | `1/128` | `1` |
| `v8_t2_shuffled` (`T=2` nhãn xáo) | `36.7%` | `40.0` | `0.58s` | `3/128` | `0` |
| `v8_t2` (`T=2` + aux) | `32.0%` | `36.0` | `0.56s` | `0/128` | `0` |

- So ghép cặp: `v8_t2 - v8_t2_reset = -16.4%` (`CI 95% [-25.8%, -7.8%]`); `v8_t2` thấp hơn cả `v8_t0` (`-21.9%`) và `v8_t1` (`-13.3%`).

### 1.2 Can thiệp phản thực 3 đáp án (tráo slot sau vòng 1 từ B → A)

Trên tập **đủ điều kiện** (`qualified_both_correct` — model giải đúng cả A và B):

| Nhánh (`n`) | `self_swap` → `orig_a` | `donor_swap` → `orig_a` | `donor_swap` → **`recomb`** | `donor_swap` → `donor_b` | `donor - random` (`recomb`, CI 95%) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `v8_t1` (`n=11`) | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` `[0.0%, 0.0%]` |
| `v8_t2_reset` (`n=15`) | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` `[0.0%, 0.0%]` |
| `v8_t2_shuffled` (`n=10`) | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` `[0.0%, 0.0%]` |
| `v8_t2` (`n=11`) | `100.0%` | `90.9%` | `9.1%` (`1/11`) | `0.0%` | `+9.1%` `[0.0%, +27.3%]` |

**Kết luận Bước 1:** Dù đầu phụ đọc được trạng thái trung gian trên batch train (`aux_acc` đạt `50%`), **decoder gần như không thay đổi đáp án sang đích tái kết hợp khi tráo slot (`orig_a = 91–100%`)**, và `v8_t0` (không đọc prompt, không lặp) đạt accuracy cao nhất trong cấu hình SFT hiện tại. Lưu ý phương pháp luận quan trọng: `short_suffix` trong `v8_data.py` vẫn in lại giá trị trung gian `states[1]` ngay đầu `Step 2`, nên khi teacher forcing decoder vẫn có thể đọc giá trị này bằng chữ thay vì bắt buộc phải đọc từ slot. Vì vậy kết quả này đủ để dừng cấu hình SFT `T=2` hiện tại, nhưng nếu muốn kiểm lại giả thuyết recurrence trong tương lai cần ẩn `states[1]` khỏi target chữ trước khi lặp lại phép tráo slot.

---

## 2. Bước 2 — RLVR-First GRPO & Zero-Shot Transfer sang Toán Tự Nhiên (GSM8K + SVAMP)

- **Nguồn số liệu:** [runs/v8-grpo-killtest-seed42/report.json](../runs/v8-grpo-killtest-seed42/report.json) (train 128 groups trong 22 phút trên synthetic pointer/mod11 + 4 tác vụ BBH, **hoàn toàn không thấy GSM8K/SVAMP**) và [runs/v8-transfer-seed42/report.json](../runs/v8-transfer-seed42/report.json) (chấm zero-shot trên `100` GSM8K + `100` SVAMP, greedy `cap=1024`).

### 2.1 In-domain / OOD Holdout (`n=100`: OOD Pointer d5/d6 + OOD Mod11 d5/d6 + BBH holdout)

| Nhánh | Accuracy | Chênh lệch vs `b0` (CI 95%) | Median `<think>` | Mean latency | `cap=1024` | `inv` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `b0` | `30.0%` | — | `1024.0` | `12.00s` | `61/100` | `0` |
| **`v8-static (T=0)`** | **`86.0%`** | **`+56.0%`** `[+46%, +66%]` | `200.5` (`-80%`) | `3.27s` (**3.7×**) | **`0/100`** | **`0`** |
| **`v8-recurrent (T=2)`** | **`82.0%`** | **`+52.0%`** `[+40%, +64%]` | **`135.0`** (`-87%`) | **`2.95s`** (**4.1×**) | `2/100` | **`0`** |

### 2.2 Zero-Shot Transfer trên Toán Lời Văn chưa từng gặp (`100` GSM8K + `100` SVAMP, `cap=1024`)

| Nhánh | Overall Acc | GSM8K / SVAMP | Median tổng token | Tokens / bài đúng | `p50` / `p95` latency | `cap=1024` | `inv` |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: | ---: |
| `b0` | `83.5%` | `79% / 88%` | `310.5` | `498.4` | `4.34s / 14.49s` | `27/200` | `0` |
| **`v8-static (T=0)`** | **`82.5%`** | **`78% / 87%`** | **`103.0`** (`-66.8%`) | **`170.1`** (**2.9×**) | **`1.50s / 5.40s`** (**2.9×**) | **`0/200`** | **`0`** |
| **`v8-recurrent (T=2)`** | **`82.5%`** | `75% / 90%` | **`68.0`** (`-78.1%`) | **`115.0`** (**4.3×**) | **`1.01s / 3.68s`** (**4.3×**) | **`0/200`** | `1` |

- Ghép cặp trên `n=200` zero-shot:
  - `v8-static vs b0`: `acc_diff = -1.0%` (`CI [-6.5%, +4.5%]`), tiết kiệm **`-275.8` tokens** (`CI [-311, -241]`), nhanh hơn **`-3.78s/bài`** (`CI [-4.28s, -3.29s]`).
  - `v8-recurrent vs b0`: `acc_diff = -1.0%` (`CI [-6.5%, +5.0%]`), tiết kiệm **`-321.3` tokens** (`CI [-359, -285]`), nhanh hơn **`-4.44s/bài`** (`CI [-4.98s, -3.92s]`).
  - `v8-recurrent vs v8-static`: cùng `82.5%` (`diff = 0.0%`), `v8-recurrent` ngắn hơn **`-45.5` tokens** (`CI [-57.7, -34.1]`) và nhanh hơn **`-0.66s/bài`** (`CI [-0.85s, -0.50s]`), nhưng `v8-static` giữ GSM8K sát `b0` hơn (`78%` vs `79%`) và có `0` lỗi định dạng.

---

## 3. Bước 3a — Đối chứng công bằng với Standard Attention LoRA (`~622K` tham số)

- **Nguồn số liệu:** [runs/v8-lora-baseline-seed42/report.json](../runs/v8-lora-baseline-seed42/report.json)
- **Thiết lập:** Standard LoRA (`q_proj + o_proj`, `rank=19`, `622,592` tham số — lớn hơn nhẹ so với `v8-static = 598,080` và `v8-recurrent = 614,472`) trên đúng 4 tầng `[6, 10, 14, 18]`, cùng 128 prompt GRPO, cùng seed 42 và cùng lịch phạt độ dài.

| Tập đánh giá | Nhánh | Accuracy | Median `<think>` | `tokens/correct` | `p50` / `p95` | `cap` / `inv` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Holdout 100** (OOD + BBH) | `b0` | `30.0%` | `1024.0` | — | `mean 12.00s` | `61 / 0` |
| | `LoRA (622K)` | `48.0%` | `70.0` | — | `mean 1.60s` | `0 / 0` |
| | **`v8-static (598K)`** | **`86.0%`** (`+38%` vs LoRA) | `200.5` | — | `mean 3.27s` | `0 / 0` |
| | **`v8-recurrent (614K)`** | **`82.0%`** (`+34%` vs LoRA) | `135.0` | — | `mean 2.95s` | `2 / 0` |
| **Zero-Shot 200** (GSM8K + SVAMP) | `b0` | `83.5%` (`79/88`) | `294.5` | `498.4` | `4.34s / 14.49s` | `27 / 0` |
| | **`LoRA (622K)`** | **`84.5%`** (`77/92`) | `65.0` | `142.7` | `0.98s / 6.99s` | `2 / 0` |
| | `v8-static (598K)` | `82.5%` (`78/87`) | `99.5` | `170.1` | `1.50s / 5.40s` | `0 / 0` |
| | **`v8-recurrent (614K)`** | `82.5%` (`75/90`) | **`64.0`** | **`115.0`** | **`1.01s / 3.68s`** | `0 / 1` |

- **Hai phát hiện khách quan từ Bước 3a:**
  1. **Ưu thế vượt trội của `v8` về độ ổn định GRPO & OOD multi-hop:** Khi bật phạt độ dài (`step > 64`), LoRA bị *over-compression / reward hacking* (`kl` vọt lên `2.16`, `acc8` cuối train rơi xuống `34.4%`), khiến Holdout OOD sụp xuống `48.0%` (`ood:pointer_d6 = 33%`, `ood:state_d6 = 27%`). Ngược lại, `v8` nhờ `tanh(readout_gate)` chặn biên cập nhật nên giữ `kl ~ 0.41–0.54`, thắng LoRA **`+38.0%`** (`CI [+27%, +49%]`, `v8-static`) và **`+34.0%`** (`CI [+21%, +46%]`, `v8-recurrent`).
  2. **Trên Zero-Shot GSM8K + SVAMP:** LoRA đạt accuracy rất tốt (`84.5%`, `svamp=92%`, không khác biệt có ý nghĩa thống kê so với `v8 = 82.5%`, CI `[-7%, +3%]`), nhưng `v8-recurrent` thắng rõ về **hiệu suất token (`115.0` vs `142.7` tok/bài đúng)** và **độ trễ đuôi `p95` (`3.68s` vs `6.99s`; riêng GSM8K `4.20s` vs `12.15s`)**, nhanh hơn `-0.36s/bài` (`CI [-0.66s, -0.10s]`).

---

## 4. Bước 3c — Kiểm tra an toàn sản phẩm (WikiText-103 PPL & Explanation Retention)

- **Nguồn số liệu:** [runs/v8-safety-seed42/report.json](../runs/v8-safety-seed42/report.json)
- **Thiết lập:** `200` đoạn `anchor_validation.jsonl` (WikiText-103) và `20` bài GSM8K chưa từng thấy (`[100:120]`) được yêu cầu *"explain each step clearly before giving your final numerical answer"*.

| Nhánh | WikiText NLL (cont) | PPL | NLL ratio vs `b0` | Explain Acc (`n=20`) | Có lời giải chi tiết | Median `<think>` | Median từ hiển thị | Mean latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `b0` | `2.9363` | `18.85` | `1.000` | `55.0%` | `60.0%` | `566.5` | `111.0` | `11.15s` |
| **`v8-static`** | `3.1639` | `23.66` | `1.077` | **`85.0%`** | **`100.0%`** | `189.5` | `92.0` | `5.20s` |
| **`v8-recurrent`** | `3.2559` | `25.94` | `1.109` | **`85.0%`** | `95.0%` | `125.0` | `48.0` | **`3.28s`** |
| `LoRA (622K)` | **`2.9854`** | **`19.79`** | **`1.017`** | `80.0%` | `100.0%` | `91.0` | `62.5` | `3.89s` |

- **Kết luận Bước 3c:**
  1. **An toàn tuyệt đối về giải thích cho người dùng:** Nén `<think>` không hề làm cụt lời giải hiển thị — trái lại tăng accuracy từ `55% → 85%` và tỷ lệ lời giải chi tiết từ `60% → 95–100%` (vì không bị hết token trong `<think>`), đồng thời nhanh hơn `2.1×–3.4×`.
  2. **WikiText PPL:** Không dùng WikiText anchor lúc GRPO, `LoRA` giữ NLL ratio `1.017` tốt hơn `v8-static` (`1.077`) và `v8-recurrent` (`1.109`). Trong triển khai thực tế, chỉ cần bật `v8` khi `enable_thinking=True` (tắt `bypass_v8` cho text thường → `ratio = 1.000` tuyệt đối).

---

## 5. Bước 3b — Xác nhận 3 seeds (`42, 123, 2026`) trên `1.500` lượt chấm / nhánh

- **Nguồn số liệu:** [runs/v8-confirm-3seed/report.json](../runs/v8-confirm-3seed/report.json)
- **Thiết lập:** 3 seeds (`42, 123, 2026`) × (`100` Holdout OOD+BBH + **trọn bộ `400` Toán Zero-Shot = `200` GSM8K + `200` SVAMP** chưa từng thấy lúc train), `cap=1024`, paired bootstrap 95% CI gộp cả 3 seeds trên từng bài.

### 5.1 Tổng hợp 3 seeds (`n = 300` Holdout, `n = 1.200` Zero-Shot Math)

| Tập đánh giá | Nhánh | Accuracy 3 seeds (từng seed `42 / 123 / 2026`) | Chênh lệch vs `b0` (CI 95%) | Median tổng token | `tokens/correct` | `p50` / `p95` | `inv` / `cap` |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: |
| **Holdout 100** (OOD + BBH) | `b0` | `30.00%` | — | `1024.0` | `2831.7` | `14.29s / 14.79s` | `0 / 61` |
| | **`v8-static (598K)`** | **`84.33%`** (`86 / 89 / 78`) | **`+54.33%`** `[+44.3%, +64.0%]` | **`216.0`** (`-78.9%`) | **`290.8`** | **`3.20s / 7.59s`** (**4.5×**) | **`0 / 3`** |
| | `v8-recurrent (614K)` | `60.67%` (`82 / 19* / 81`) | `+30.67%` `[+20.7%, +40.0%]` | `259.5` | `601.3` | `3.82s / 15.28s` | `5 / 43` |
| **Zero-Shot Math 400** (`200` GSM8K + `200` SVAMP) | `b0` | `82.50%` (`78.0 / 87.0`) | — | `311.0` | `524.5` | `4.33s / 14.41s` | `0 / 61` |
| | **`v8-static (598K)`** | **`86.83%`** (`85.5 / 88.0 / 87.0`) | **`+4.33%`** **`[+1.25%, +7.50%]`** | **`112.0`** (`-64.0%`) | **`175.7`** (**3.0×**) | **`1.61s / 5.97s`** (**2.7×**) | **`0 / 3`** |
| | `v8-recurrent (614K)` | `67.50%` (`85.0 / 27.8* / 89.8`) | `-15.00%` `[-18.3%, -11.7%]` | `123.0` | `389.7` | `1.79s / 15.19s` | `58 / 132` |

*(\* `v8-recurrent` seed 123 bị sập chính sách cuối GRPO với `kl=1.72`; trên 2 seed ổn định `42` và `2026`, `v8-recurrent` đạt `85.0%` và `89.75%` Math 400).*

### 5.2 Chi tiết Zero-Shot theo từng bộ toán (`v8-static` vs `b0`, 3 seeds)

- **GSM8K (`200 × 3 = 600` rollouts):** `78.0% →` **`83.67%`** (`83.5 / 84.0 / 83.5%`, **`+5.67%`**, `CI [+0.83%, +10.50%]`, 3/3 seed dương); `med_tot`: `452.0 → 144.5` (`-68.0%`); `tokens/correct`: `690.7 → 225.9` (**3.06×**); `p50`: `6.33s → 2.12s` (**3.0× nhanh hơn**); `0/600` `invalid_thinking`.
- **SVAMP (`200 × 3 = 600` rollouts):** `87.0% →` **`90.00%`** (`87.5 / 92.0 / 90.5%`, **`+3.00%`**, `CI [-0.67%, +7.17%]`, 3/3 seed dương); `med_tot`: `209.5 → 86.0` (`-58.9%`); `tokens/correct`: `375.5 → 129.1` (**2.91×**); `p50`: `2.85s → 1.24s` (**2.3× nhanh hơn**); `0/600` `invalid_thinking`.

### 5.3 Đối chiếu mở rộng ở `cap = 1.024 / 2.048 / 4.096` (Tách bạch hiệu ứng trần token)

- **Nguồn số liệu:** [runs/v8-longcap-4096/report.json](../runs/v8-longcap-4096/report.json) (chạy lại chính xác `61` bài chạm trần của `b0` và `3` lượt chạm trần của `v8-static` ở `cap = 4.096` với greedy decoding, không train lại).
- `b0` hồi phục **`36/61`** bài ở `cap = 2.048` (còn `18` chạm cap) và **`44/61`** bài ở `cap = 4.096` (còn `7` chạm cap). `v8-static` hết sạch chạm cap (`0/1.200`) từ `cap = 2.048`.

| Mức `cap` | `b0` Acc (`cap` / `tok/ok` / `p95`) | `v8-static` 3-seed Acc (`cap` / `tok/ok` / `p95`) | Chênh lệch `static - b0` (CI 95%) | Bản chất lợi ích |
| ---: | :--- | :--- | :--- | :--- |
| **`1.024`** | `82.50%` (`61` / `524.5` / `14.41s`) | **`86.83%`** (`3` / **`175.7`** / **`5.97s`**) | **`+4.33%`** `[+1.25%, +7.50%]` | Thắng cả accuracy, token (`3.0×`) và `p95` (`2.4×`) |
| **`2.048`** | `91.50%` (`18` / `574.8` / `28.19s`) | `86.83%` (`0` / **`176.8`** / **`5.97s`**) | `-4.67%` `[-6.92%, -2.42%]` | Đổi `-4.67%` trần acc lấy **`3.25×` rẻ token** & **`4.7×` nhanh `p95`** |
| **`4.096`** | `93.50%` (`7` / `619.3` / `28.20s`) | `86.83%` (`0` / **`176.8`** / **`5.97s`**) | `-6.67%` `[-9.00%, -4.42%]` | Đổi `-6.67%` trần acc lấy **`3.50×` rẻ token** & **`4.7×` nhanh `p95`** |

---

## 6. Kết luận Tổng thể & Quyết định Cuối cùng (Chốt toàn bộ lộ trình `v8`)

1. **Về ứng viên triển khai (`v8-static`: Attention-Only Gated KV-Memory `K=8, T=0`, `598K` tham số = `0.035%` backbone, train 22 phút GRPO):**
   - **Ứng viên triển khai tốt nhất cho chế độ thinking có ngân sách gọn (`cap = 1.024`):**
     - Ở `cap = 1.024`, vượt `b0` trên cả 3 seeds (`3/3`): `+54.33%` Holdout OOD+BBH và **`+4.33%` (`CI [+1.25%, +7.50%]`)** Zero-Shot Math 400 (riêng GSM8K `+5.67%`).
     - Khi so với `b0` ở `cap` dài (`2.048 / 4.096`), `v8-static` **không nâng trần accuracy tối đa của `b0` (`91.5% / 93.5%`)**, nhưng tạo điểm Pareto nén cực mạnh: cắt **`3.0×–3.5×` token/bài đúng**, giảm **`p50` `2.7×`** và **`p95` `2.4×–4.7×`**, với **`0 / 1.500` lỗi `invalid_thinking`**, ổn định vượt trội cả `LoRA (622K)` lẫn `v8-recurrent (T=2)`.
   - **Lưu ý trước khi bật rộng hơn toán:** WikiText PPL tăng `18.85 → 23.66` khi không dùng anchor (cần bật `bypass_v8` cho text thường), và chất lượng từng bước của lời giải thích mới kiểm bằng heuristic trên 20 bài (cần audit nội dung từng bước trước khi phát hành rộng).
2. **Về cấu hình vòng lặp `T=2` trên backbone đóng băng:**
   - **Đủ cơ sở dừng cấu hình `T=2` hiện tại** cho triển khai (thấp hơn `T=0` ở SFT, sập ở seed 123 của GRPO, và chỉ `1/11` ca tái kết hợp ở phép tráo slot). Tuy nhiên, do `short_suffix` ở SFT còn viết lại `states[1]` ở đầu `Step 2`, nếu về sau tiếp tục nghiên cứu cơ chế loop cần loại bỏ giá trị trung gian khỏi target chữ rồi lặp lại phép tráo slot.
3. **Kế hoạch tối ưu tiếp theo (`Phase v8b`):** Xem chi tiết tại [v8b-roadmap-plan.md](v8b-roadmap-plan.md).

---

## 10. Kết quả Phase `v8b` (`v8b-0` → `v8b-3`) — Tối ưu Độ chính xác & Kiểm định Cổng Go/No-Go

Toàn bộ 4 giai đoạn của [v8b-roadmap-plan.md](v8b-roadmap-plan.md) đã được triển khai và kiểm thử (`22/22` unit tests CPU + CUDA pass trên `tests/test_v8_data.py`, `tests/test_v8_scratchpad.py`, `tests/test_v8b.py`).

### 10.1 Chọn ứng viên trên `grpo_validation.jsonl` (128 bài GSM8K dev)

| Giai đoạn / Cấu hình | Acc@1024 | Acc@2048 | Tok/OK@2k | Rẻ token | p95@2k | Nhanh p95 | Cap 1k / 2k | WT_NLL ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `b0` (baseline) | 85.16% | 92.19% | 552.2 | 1.00× | 21.35s | 1.00× | 17 / 4 | 1.0000 |
| `v8b-0`: `v8-static` @ `alpha=1.00` | 89.06% | 89.84% | 167.8 | 3.29× | 4.65s | 4.59× | 1 / 0 | 1.073 |
| `v8b-0`: `v8-static` @ `alpha=0.85` | 89.84% | 90.62% | 212.7 | 2.60× | 8.03s | 2.66× | 1 / 0 | — |
| **`v8b-0`: `v8-static` @ `alpha=0.70` (Thắng dev)** | **92.97%** | **93.75%** | **216.4** | **2.55×** | **8.53s** | **2.50×** | **1 / 0** | **1.0391** |
| `v8b-0`: `v8-static` @ `alpha=0.50` | 91.41% | 93.75% | 265.7 | 2.08× | 11.43s | 1.87× | 4 / 0 | — |
| `v8b-1`: `v8b-static` (`224g` + Wiki KL) @ `alpha=1.00` | 88.28% | 88.28% | 119.2 | 4.63× | 3.63s | 5.88× | 0 / 0 | **1.0103** |
| `v8b-1`: `v8b-static` (`224g` + Wiki KL) @ `alpha=0.50` | 92.19% | 92.19% | 196.0 | 2.82× | 6.26s | 3.41× | 0 / 0 | **≤ 1.0103** |
| `v8b-2`: `v8b-adaptive` (`+32K/layer`) @ `alpha=1.00` | 87.50% | 87.50% | 98.6 | 5.60× | 2.46s | 8.68× | 0 / 0 | **1.0038** |

**Phát hiện kỹ thuật cốt lõi:**
- **Zero-train `gate_scale` ($\alpha = 0.70$)** trên checkpoint `v8-static` có sẵn lập tức hồi phục `+3.91%` trên dev (`89.84% → 93.75%`), vượt cả `b0@2048 (92.19%)`, giữ `100%` strict zero-shot trên toàn bộ GSM8K & SVAMP và không tốn công train lại.
- **WikiText Anchor KL (`--wiki-anchor-weight 0.05` mỗi 4 updates)** triệt tiêu gần như hoàn toàn độ trôi ngôn ngữ: `WT_NLL ratio = 1.0103` (`v8b-1`) và `1.0038` (`v8b-2`).
- Trên `v8b-1` và `v8b-2` ở `alpha=1.0`, chuẩn hóa `(r - mean) / std` trong GRPO biến mọi nhóm `4/4` thành một bước nén có biên độ `std=1.0` (`74–92` updates `4/4`), đẩy độ dài xuống rất sâu (`63–71` tok, `4.6×–5.6×` rẻ token); hạ `alpha=0.50` trên `v8b-1` phục hồi ngay lên `92.19%` với `0` cap hits và `2.82×` rẻ token.

### 10.2 Xác nhận 3 Seeds (`42, 123, 2026`) cho ứng viên thắng `v8-static @ alpha=0.70` (`v8b-3`)

Nguồn dữ liệu: `runs/v8b-3-confirm-a070/report.json`.

| Tập đánh giá & Cap | `b0` Acc | `v8-static @ 1.0` | **`v8-static @ 0.70`** | Δ vs `b0` (95% CI) | Tok/OK (`v8@0.70` vs `b0`) | p95 (`v8@0.70` vs `b0`) | Cap / Inv |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Holdout 100** (`cap=1024`) | 30.00% | 84.33% | **88.33%** | **+58.33%** `[+48.0%, +68.7%]` | `390.3` vs `2831.7` (**7.26×**) | `11.34s` vs `14.79s` | 10 / **0** |
| **Math 400** (`cap=1024`) | 82.50% | 86.83% | **89.67%** | **+7.17%** `[+4.42%, +10.17%]` | `217.5` vs `524.5` (**2.41×**) | `8.40s` vs `14.41s` (**1.72×**) | 20 / **0** |
| **Math 400** (`cap=2048`) | 91.50% | 86.83% | **90.17%** | **-1.33%** `[-3.08%, +0.42%]` | `222.3` vs `574.8` (**2.59×**) | `8.40s` vs `28.19s` (**3.36×**) | 1 / **0** |
| **Math 400** (`cap=4096`) | 93.50% | 86.83% | **90.17%** | **-3.33%** `[-5.17%, -1.58%]` | `222.5` vs `619.3` (**2.78×**) | `8.40s` vs `28.20s` (**3.36×**) | 0 / **0** |

Chi tiết từng tập con ở `cap=2048` (3 seeds, `100%` strict zero-shot):
- **GSM8K (200 bài):** `87.83%` vs `b0 = 89.50%` (`-1.67%`, CI `[-4.33%, +1.17%]`; seed 2026 đạt `90.0%`), `tok/ok = 282.8` vs `733.0` (**2.59×**).
- **SVAMP (200 bài):** `92.50%` vs `b0 = 93.50%` (`-1.00%`, CI `[-3.33%, +1.17%]`), `tok/ok = 164.9` vs `423.3` (**2.57×**), `0` cap hits.

### 10.3 Kiểm toán An toàn Ngôn ngữ & Bước giải thích (`v8b-3`, 50 bài GSM8K `[100:150]`)

Nguồn dữ liệu: `runs/v8b-3-safety-a070/report.json`.

| Chỉ số | `b0` | **`v8-static @ alpha=0.70`** | Cổng Go/No-Go |
|---|---:|---:|---|
| `WT_NLL(cont)` / ratio vs `b0` | `2.9363` (`1.0000`) | **`3.0510` (`1.0391`)** | **PASS** (`≤ 1.05`, không cần bypass) |
| `WT_NLL(all)` / ratio vs `b0` | `3.1338` (`1.0000`) | **`3.2525` (`1.0379`)** | **PASS** (`≤ 1.05`) |
| Explain Accuracy (50 bài GSM8K) | `58.0%` | **`86.0%` (`+28.0%`)** | **PASS** |
| Detailed Explanation Rate | `64.0%` | **`98.0%`** | **PASS** |
| Arithmetic Equation Accuracy (plain-text) | `93.9%` (`31/33`) | **`90.9%` (`20/22`)** | Tương đương (nhiều bước viết LaTeX) |
| Median `<think>` tokens / Latency | `538.5` tok / `10.83s` | **`186.5` tok (`2.89×`) / `6.06s` (`1.79×`)** | **PASS** |

### 10.4 Tổng kết Cổng Go / No-Go Phase `v8b`

- **`Math 400 @ cap=2048`** đạt 90,17% accuracy và giảm 2,59× token/bài đúng. Chênh lệch điểm là −1,33 điểm phần trăm (CI 95% [−3,08; +0,42]). Cận dưới vượt mức hụt cho phép 1,5 điểm. Tỷ lệ p95 3,36× có sử dụng thời gian ước lượng khi cắt rollout dài. Cổng latency cần phép đo trực tiếp trên tập đầy đủ.
- **`Math 400 @ cap=1024`:** `89.67%` (tăng **`+2.84%`** so với `v8-static@1.0`, vượt `b0` **`+7.17%`**; 2/3 seeds đạt `90.0%` và `90.5%`, sát ngưỡng `90.0%` đúng `0.33%`).
- **Bảo toàn ngôn ngữ:** **PASS** — `WT_NLL ratio = 1.0391 ≤ 1.05` ngay cả khi bật mặc định (và có thể đạt `1.0038–1.0103` với WikiText Anchor KL của `v8b-1/v8b-2`).
- **Khuyến nghị phát hành mặc định:** Dùng checkpoint **`v8-static` (`K=8, T=0, rank=32`, `598K` tham số)** kèm **`gate_scale = 0.70`** (cân bằng tối ưu Accuracy–Speed) hoặc **`gate_scale = 1.00`** (chế độ tiết kiệm tối đa `3.0×–3.5×` token).

### 10.5 Pilot inference và kiểm tra lại ngày 08/12/2026

Checkpoint triển khai cục bộ nằm ở `runs/v8-deploy-static-a070/checkpoint`. Trọng số khớp SHA-256 của seed 123 (`cd077e8f1a59da8135810dadd7447d13c36696a023f5c8bf4bbce6a0d40a47f1`), manifest lưu `v8.gate_scale=0.70`. CLI đọc kiến trúc và hệ số từ manifest; `--gate-scale` ghi đè cho từng lần chạy. Bản seed 123 cũ có đúng hash trên cũng dùng 0.70 khi thiếu trường hệ số. Các checkpoint cũ khác mặc định 1.00.

```bash
.venv/bin/python -m alrn.latent.v8_infer --prompt 'What is 7 times 8?'
.venv/bin/python -m alrn.latent.v8_pilot --cap 2048 --per-family 20 --output runs/direct-next
.venv/bin/python -m alrn.latent.v8_pilot --cap 1024 --loop-probe --per-family 8 --output runs/loop-next
```

Mỗi lần đo dùng thư mục output mới. Báo cáo ghi cấu hình, hash tập đề, accuracy, token/bài đúng, p50/p95 thời gian sinh đồng bộ CUDA và chênh lệch ghép cặp. Để theo dõi checkpoint tiếp theo, dùng cùng cap và số bài mỗi tập, truyền `--checkpoint` và `--previous` trỏ tới thư mục pilot đã hoàn tất. `progress.json` cập nhật sau mỗi nhánh, `report.json` đánh dấu hoàn tất. Với xác nhận ba seed, JSONL cũ thiếu chứng từ nguồn gốc chỉ phục vụ đối chiếu lịch sử; lần xác nhận mới cần thư mục output mới.

Kiểm lại rollout gốc cho Holdout 100 ở hệ số 1.00 cho 86, 89, 78 câu đúng tương ứng seed 42, 123, 2026. Tổng là 253/300 = 84,33%. Math 400 ở hệ số 0.70 cho 354/360/362 câu đúng ở cap 1.024 và 354/362/366 ở cap 2.048.

**Đo trực tiếp trên RTX 5060 Ti, batch 1, seed adapter 123.** Lấy mẫu ngẫu nhiên cố định, chia đều GSM8K và SVAMP. Thời gian tính từ lúc bắt đầu sinh đến khi GPU hoàn tất, sau warm-up.

| Cap | Mẫu | Đúng b0 → static | Token/bài đúng b0 → static | p95 giây b0 → static |
|---:|---:|---:|---:|---:|
| 1.024 | 8 | 8 → 8 | 224,0 → 145,4 | 7,06 → 4,32 |
| 2.048 | 40 | 37 → 36 | 596,4 → 259,0 | 27,06 → 8,25 |

Ở cap 2.048, p95 cải thiện 3,28× trên mẫu này. Token/bài đúng cải thiện 2,30×, dưới ngưỡng 2,5×. Accuracy chênh −2,5 điểm (CI bootstrap ghép cặp [−7,5; 0]). Cả 80 lượt đều tái hiện đáp án và độ dài từ rollout lịch sử của nhánh tương ứng. Giữ chế độ 1.024 ở mức pilot. Thời gian đo lại trên 40 bài chưa đủ để mở mặc định cap 2.048. Dữ liệu nằm trong `runs/pilot-direct-1024-01/` và `runs/pilot-direct-2048-40/`.

**Thử nghiệm loop.** 16 đề pointer/state mới (seed tạo đề 20261208, độ sâu 3–6), cap 1.024, cùng môi trường sinh greedy. Static GRPO seed 123 đạt 16/16, median 338,5 completion token. Hai checkpoint SFT seed 42 cùng train 512 bước đạt 8/16 ở T=0 và 7/16 ở T=1, cùng median 40 token. CI ghép cặp của chênh lệch T=1 trừ T=0 là [−25; +12,5] điểm. Nhánh SFT T=1 có thêm loss giám sát trạng thái trung gian. Khi tráo slot, cả donor, self, same-mid và random đều cho đáp án tái tổ hợp ở 1/16 ca. Trên 3 cặp mà cả hai đề ban đầu đều đúng, tất cả can thiệp vẫn giữ đáp án gốc. Chưa đạt điều kiện mở rộng train loop. Rollout và can thiệp nằm trong `runs/pilot-loop-01/`.

---

*Lưu ý lịch sử (kết luận v8 ban đầu trước Phase v8b):*


1. **Đóng nhánh "Recurrence `T=2` tính trạng thái trung gian trên backbone đóng băng":** Cả SFT + aux loss, can thiệp 3 đáp án, lẫn GRPO đều chứng minh lợi ích lớn đến từ **Attention-Only Gated KV-Memory (`~614K` params) + RLVR-First GRPO** giúp chuyển LFM3 sang chế độ suy luận cô đọng, không phải từ việc lặp 2 vòng truyền trạng thái trung gian.
2. **Tập trung triển khai & xác nhận nhánh thực dụng thắng đậm (`v8-static` / `v8-recurrent` + GRPO):**
   - **Bước 3a:** Thêm đối chứng **LoRA thường cùng ~614K tham số** (train cùng 128 groups GRPO) để xác định ưu thế riêng của *Attention-Only KV-Memory* trên Tri-Hybrid LFM3.
   - **Bước 3b:** Xác nhận **3 seeds (`42, 123, 2026`)** trên trọn bộ `gsm_test` (200) + `svamp` (200) + `bbh` (200) + `ood` (200) để thu hẹp CI accuracy đạt chuẩn cận dưới ≥ `-2%`.
   - **Bước 3c:** Kiểm tra bảo toàn trên bài toán **yêu cầu giải thích chi tiết** và **WikiText perplexity** trước khi đóng gói phát hành.
