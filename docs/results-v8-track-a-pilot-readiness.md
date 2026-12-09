# Báo cáo Hướng A — Sẵn sàng Pilot & Đóng gói Triển khai `v8-static @ 0.70`

Tài liệu này tổng kết toàn bộ 4 pha của **Hướng A (`A0 → A1 → A2 → A3`)** nhằm mở rộng phạm vi vận hành cho checkpoint **`v8-static` seed 123 (`gate_scale=0.70`, `K=8`, `T=0`, SHA-256 `cd077e8f1a59da8135810dadd7447d13c36696a023f5c8bf4bbce6a0d40a47f1`)** trên `LiquidAI/LFM3-1.7B` (`1da06bec6a819da10b54c67e5c90972b46d81871`), tiếp nối báo cáo `cap=1.024` tại [results-v8-static-a070-generalization.md](results-v8-static-a070-generalization.md).

---

## 1. Tổng hợp Cổng Quyết định & Chính sách Phát hành Đã Khóa

| Pha & Bài kiểm tra | Tiêu chí Cổng (Gate) | Kết quả đo được | Trạng thái | Tác động lên `DeploymentPolicy` |
|---|---|---|---|---|
| **A0. Khóa mốc repo** | Tách commit sạch & gắn tag xác nhận `cap=1.024` | Commit `20d4252`, `fc7b83e`, tag `v8-static-a070-cap1024-verified` | **ĐẠT** | Khóa baseline sạch trước Track A |
| **A1. GSM1k @ `cap = 2.048`** (`n = 1.203`, greedy) | `acc_delta CI95[0] ≥ -1.0%`, `tpc_ratio ≤ 0.50`, `p95_ratio ≤ 0.667`, `invalid_thinking = 0` | `acc_delta = +3.41%` (`[+1.50%, +5.40%]`), `tpc_ratio = 0.385`, `p95_ratio = 0.490`, `inv = 0` | **ĐẠT 4/4** | Mở **`max_cap_for_v8 = 2048`** |
| **A2a. BBH-Unseen6** (`n = 120`, 6 tác vụ ngoài GRPO, `cap = 1.024`, greedy) | Kiểm tra sụp ngoài miền, `invalid_thinking = 0`, lập danh sách miền cho phép/loại trừ | Strict: `5.83% → 31.67%` (`+25.83%`); Semantic: `33.3% → 67.5%` (thắng `5/6`, hòa `0/20` ở `dyck_languages`); `inv = 0` | **ĐẠT** | Cho phép 5 tác vụ logic/số học/thời gian; đưa **`dyck_languages`** vào `blocked_domains` |
| **A2b. MMLU-Pro Reasoning 200** (`n = 200`, 5 miền STEM & Luật, `cap = 1.024`, greedy) | Không sụp accuracy ở các miền suy luận ngoài toán lời văn, `invalid_thinking = 0` | `20.00% → 50.50%` (`+30.50%`, `[+24.00%, +37.00%]`), `tpc_ratio = 0.266`, **thắng cả 5/5 miền** (`1` loss duy nhất), `inv = 0` | **ĐẠT** | Mở khóa **`physics`, `chemistry`, `computer_science`, `engineering`, `law`, `stem`, `logic`** |
| **A2c. GSM1k Sampling `100×3`** (`temp=0.6, top_p=0.95`, `cap = 1.024`) | `mean@3 CI95[0] ≥ -2.0%`, `invalid_thinking ≤ 0.5%`, `tpc_ratio ≤ 0.50` | `mean@3 = 89.33% vs 73.67%` (`+15.67%`, `[+9.67%, +22.00%]`), `pass@3 = 95% vs 81%`, `tpc_ratio = 0.420`, `inv = 0/300` | **ĐẠT 3/3** | Mở **`allow_sampling = True`** |
| **A3. Runtime & Telemetry** | Khóa SHA-256 checkpoint, auto-bypass khi `enable_thinking=False` hoặc ngoài policy, JSONL telemetry | Implemented trong [v8_runtime.py](../alrn/latent/v8_runtime.py) & [v8_infer.py](../alrn/latent/v8_infer.py), CPU + GPU smoke pass | **ĐẠT** | Sẵn sàng tích hợp phục vụ pilot |

---

## 2. Pha A1 — Đánh giá chính xác `GSM1k @ cap = 2.048` (`n = 1.203`)

- **Phương pháp:** Tái sử dụng tính tất định tiền tố của greedy decoding từ [runs/v8-static-a070-gsm1k-cap1024-r1](../runs/v8-static-a070-gsm1k-cap1024-r1), kiểm chứng trước trên **`10` câu đã `eos` ở cả hai nhánh (`20/20` khớp tuyệt đối mọi trường ở `cap = 2.048`)**, sau đó chạy mới chính xác **`297` ca `b0` chạm trần + `50` ca `static` chạm trần** ở đúng `cap = 2.048` với thời gian CUDA đo trực tiếp (không nội suy).
- **Nguồn số liệu:** [v8_cap_extend.py](../alrn/latent/v8_cap_extend.py) · [report.json](../runs/v8-static-a070-gsm1k-cap2048-r1/report.json) · [analysis.json](../runs/v8-static-a070-gsm1k-cap2048-r1/analysis.json)

| Ngưỡng `cap` | Nhánh | Đúng (`n=1.203`) | Accuracy | 4 ô ghép cặp (`Cả 2 / Static / b0 / Sai 2`) | Chạm trần (`cap`) | `invalid_thinking` | Tổng token | Token / bài đúng | `p50` / `p95` (s) |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| `1.024` | `b0` | `881` | `73.23%` | `852 / 192 / 29 / 130` | `297` | `0` | `689.663` | `782.8` | `6.47s / 13.36s` |
| | **`static`** | **`1.044`** | **`86.78%`** | | **`50`** | **`0`** | **`338.797`** | **`324.5`** | **`2.57s / 13.12s`** |
| `2.048` | `b0` | `1.021` | `84.87%` | `971 / 91 / 50 / 91` | `141` | `0` | `904.628` | `886.0` | `6.47s / 26.81s` |
| | **`static`** | **`1.062`** | **`88.28%`** | | **`10`** | **`0`** | **`361.825`** | **`340.7`** | **`2.57s / 13.12s`** |

- **Hồi phục từ nhóm chạm trần `1.024 → 2.048`:** `b0` hồi phục **`140/297` (`47.1%`)** nhưng vẫn còn **`141/1.203` (`11.7%`)** chạm trần `2.048`; `static` hồi phục **`18/50` (`36.0%`)**, chỉ còn **`10/1.203` (`0.83%`)** chạm trần `2.048`.
- **Bootstrap ghép cặp `10.000` lần (`seed=42`) tại `cap = 2.048`:**
  - `accuracy_static − accuracy_b0`: **`+3.41%`** (`CI 95%: [+1.50%, +5.40%]`) — `v8-static @ 0.70` vẫn thắng có ý nghĩa thống kê ngay cả khi nới trần gấp đôi!
  - Tỷ lệ `tokens/bài đúng`: **`0.385`** (`CI 95%: [0.365, 0.405]`, giảm **`2.60×`**).
  - Tỷ lệ tổng token: **`0.400`** (`CI 95%: [0.383, 0.418]`, giảm **`2.50×`**).
  - Tỷ lệ `p95` latency đo trực tiếp: **`0.490`** (`CI 95%: [0.429, 0.530]`, **`2.04×` nhanh hơn** — loại bỏ hoàn toàn hiệu ứng cắt đuôi giả ở `1.024`).
- **Cơ chế tại `cap = 2.048`:** Trong `141` ca `b0` vẫn chạm trần `2.048`, `static` cứu **`77` (`54.6%`)**; trên `1.021` ca `b0` kết thúc đúng, `static` giữ `971` và làm mất `50` (`4.9%`); trên `41` ca `b0` kết thúc sai, `static` cứu `14`.

---

## 3. Pha A2 — Ngoài miền Toán Lời Văn & Độ ổn định Sampling

### 3.1 A2a — 6 tác vụ BBH chưa từng thấy trong GRPO (`n = 120`, `cap = 1.024`, greedy)

- **Nguồn số liệu:** [bbh_unseen120.jsonl](../runs/v8-eval-datasets/bbh_unseen120.jsonl) (`questions_sha256 = 3c45a898e4cf72abb74997e37f9a91bf1684dfe7a7f09ad8af871aff5e372c4d`) · [report.json](../runs/v8-static-a070-bbh-unseen120-cap1024-r1/report.json) · [analysis.json](../runs/v8-static-a070-bbh-unseen120-cap1024-r1/analysis.json)
- **Tổng hợp (theo grader `bbh` gốc của repo):**
  - `b0`: **`7/120` (`5.83%`)**, `75` chạm trần, `0` `invalid_thinking`, `107.580` token, `15.368.6` tok/đúng, `p50/p95 = 13.92s / 16.72s`.
  - **`static`:** **`38/120` (`31.67%`)**, `14` chạm trần, `0` `invalid_thinking`, `62.094` token, `1.634.1` tok/đúng, `p50/p95 = 6.60s / 14.65s`.
  - Ghép cặp `6 / 32 / 1 / 81`; bootstrap phân tầng theo tác vụ: **`+25.83%`** (`CI 95%: [+19.98%, +31.67%]`), tỷ lệ `tokens/bài đúng = 0.106` `[0.042, 0.186]`.
- Vì grader `bbh` gốc yêu cầu khớp chuỗi nguyên văn (ví dụ `(B)` thay vì `(B) Told the salesperson...` hay `12/17/1937`), bảng dưới đây báo cáo **cả grader gốc lẫn đối chiếu trích xuất ngữ nghĩa** (chỉ đọc completion):

| Tác vụ (`n = 20` mỗi tác vụ) | `b0` (`strict` / `semantic` / `cap` / `med_think`) | **`static`** (`strict` / `semantic` / `cap` / `med_think`) | Ghi chú định tuyến |
|---|---|---|---|
| `formal_fallacies` | `5` / `5` / `15` / `1.024.0` | **`18` / `18` / `1` / `539.0`** | Mở (`allowed_domains`) |
| `multistep_arithmetic_two` | `2` / `15` / `5` / `779.0` | **`16` / `20` / `0` / `378.5`** | Mở (`allowed_domains`) |
| `temporal_sequences` | `0` / `2` / `18` / `1.024.0` | **`2` / `18` / `2` / `521.0`** | Mở (`b0` chạm trần `18/20`, `static` suy luận đúng `18/20`) |
| `disambiguation_qa` | `0` / `8` / `10` / `954.0` | **`2` / `12` / `0` / `320.5`** | Mở (`allowed_domains`) |
| `date_understanding` | `0` / `10` / `9` / `887.5` | **`0` / `13` / `4` / `534.5`** | Mở (`allowed_domains`) |
| `dyck_languages` | `0` / `0` / `18` / `1.024.0` | `0` / `0` / `7` / `561.5` | Đưa vào **`blocked_domains`** (cả 2 đều xuất toàn bộ chuỗi ngoặc thay vì phần đóng) |
| **Tổng (`n = 120`)** | `7` (`5.83%`) / `40` (`33.3%`) / `75` | **`38` (`31.67%`) / `81` (`67.5%`) / `14`** | **`0` `invalid_thinking`** |

### 3.2 A2b — MMLU-Pro Reasoning 200 (5 miền STEM & Luật, `cap = 1.024`, greedy)

- **Nguồn số liệu:** `TIGER-Lab/MMLU-Pro` @ `b189ec765aa7ed75c8acfea42df31fdae71f97be` (SHA-256 parquet `0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8`) · [mmlu_pro_reasoning200.jsonl](../runs/v8-eval-datasets/mmlu_pro_reasoning200.jsonl) (`questions_sha256 = 3c1b7c48de418b675d170471b420a14b6badd94ce23ea6596470452bf316478c`) · [report.json](../runs/v8-static-a070-mmlupro200-cap1024-r1/report.json) · [analysis.json](../runs/v8-static-a070-mmlupro200-cap1024-r1/analysis.json)
- **Tổng hợp (`n = 200`):**
  - `b0`: **`40/200` (`20.00%`)**, `156` chạm trần (`78%`), `0` `invalid_thinking`, `185.956` token, `4.648.9` tok/đúng, `p50/p95 = 14.12s / 14.61s`.
  - **`static`:** **`101/200` (`50.50%`)**, `53` chạm trần (`26.5%`), `0` `invalid_thinking`, `0` `invalid_answer`, `124.774` token, `1.235.4` tok/đúng, `p50/p95 = 9.01s / 14.99s`.
  - Ghép cặp `39 / 62 / 1 / 98`; bootstrap phân tầng theo miền (`10.000` draws): **`+30.50%`** (`CI 95%: [+24.00%, +37.00%]`), tỷ lệ `tokens/bài đúng = 0.266` `[0.203, 0.333]`, tổng token giảm `0.671×` `[0.634, 0.708]`.

| Miền (`n = 40` mỗi miền) | `b0` Đúng (`cap` / `med_think`) | **`static` Đúng (`cap` / `med_think`)** | 4 ô ghép cặp (`Cả 2 / Static / b0 / Sai 2`) |
|---|---|---|---|
| `physics` | `13/40` (`26` / `1.024.0`) | **`27/40`** (`9` / `333.0`) | `13 / 14 / 0 / 13` |
| `chemistry` | `11/40` (`28` / `1.024.0`) | **`26/40`** (`7` / `576.0`) | `11 / 15 / 0 / 14` |
| `computer science` | `12/40` (`26` / `1.024.0`) | **`23/40`** (`7` / `488.5`) | `11 / 12 / 1 / 16` |
| `engineering` | `3/40` (`37` / `1.024.0`) | **`13/40`** (`24` / `1.024.0`) | `3 / 10 / 0 / 27` |
| `law` | `1/40` (`39` / `1.024.0`) | **`12/40`** (`6` / `672.0`) | `1 / 11 / 0 / 28` |

### 3.3 A2c — Độ ổn định Sampling trên GSM1k (`100` câu × `3` seeds = `300` rollout/nhánh, `temp=0.6, top_p=0.95`, `cap=1.024`)

- **Nguồn số liệu:** [gsm1k_sample100.jsonl](../runs/v8-eval-datasets/gsm1k_sample100.jsonl) (`25` ca `b0` chạm trần + `75` ca `b0` kết thúc, `questions_sha256 = b31f5ba235a44766f500cf33e1019cff67fe2426c1ad0cb524d6eebc77246251`) · [report.json](../runs/v8-static-a070-gsm1k-sampling100x3-cap1024-r1/report.json) · [analysis.json](../runs/v8-static-a070-gsm1k-sampling100x3-cap1024-r1/analysis.json)

| Chỉ số (`seeds = 101, 202, 303`) | `b0` | **`v8-static @ 0.70`** | Chênh lệch / Tỷ lệ (CI 95% cụm câu hỏi, 10k draws) |
|---|---:|---:|---|
| **`mean@3`** (`correct / 300`) | `73.67%` (`221/300`) | **`89.33%` (`268/300`)** | **`+15.67%`** `[+9.67%, +22.00%]` |
| **`pass@3`** (`ít nhất 1/3 đúng`) | `81.0%` | **`95.0%`** | **`+14.00%`** `[+7.00%, +21.00%]` |
| Nhất quán (`đúng 3/3` / `lẫn 1–2/3` / `sai 3/3`) | `62 / 19 / 19` | **`83 / 12 / 5`** | — |
| `invalid_thinking` / `cap_hits` | `0` / `77` | **`0`** / **`9`** | `0.0%` lỗi định dạng thinking |
| Tổng token / `tokens/bài đúng` | `178.092` / `805.8` | **`90.684` / `338.4`** | `tpc_ratio = 0.420` `[0.373, 0.471]` (**`2.38×`** rẻ hơn) |
| Latency `p50` / `p95` (s) | `7.61s` / `14.82s` | **`3.15s` / `12.18s`** | `p95` cụm trung bình `0.729` `[0.639, 0.810]` |

---

## 4. Pha A3 — Đóng gói Runtime, Policy Routing & Telemetry

- **Module triển khai:** [v8_runtime.py](../alrn/latent/v8_runtime.py) (`DeploymentPolicy`, `V8DeploymentRuntime`, `verify_checkpoint`, `append_telemetry`) và CLI cập nhật tại [v8_infer.py](../alrn/latent/v8_infer.py).
- **`DeploymentPolicy` mặc định đã khóa từ kết quả A1–A2:**
  - `checkpoint = "runs/v8-deploy-static-a070/checkpoint"`, kiểm tra bắt buộc `weights_sha256 == cd077e8f1a59da8135810dadd7447d13c36696a023f5c8bf4bbce6a0d40a47f1"` trước khi nạp GPU.
  - `gate_scale = 0.70`, `max_cap_for_v8 = 2048`, `allow_sampling = True`, `require_thinking = True`.
  - `allowed_domains`: `math`, `logic`, `stem`, `physics`, `chemistry`, `computer_science`, `engineering`, `law`, `bbh_reasoning`, `formal_fallacies`, `multistep_arithmetic_two`, `temporal_sequences`, `disambiguation_qa`, `date_understanding`.
  - `blocked_domains`: `general_text`, `creative_writing`, `dyck_languages` (cộng mọi miền chưa kiểm chứng đều tự động định tuyến sang `b0_bypass`).
- **Smoke test trên GPU (`runs/v8-runtime-smoke/telemetry.jsonl`):**
  - `smoke-1` (`domain="math"`, `enable_thinking=True`, `max_new_tokens=1024`) → `route=v8_static` (`gate_scale=0.7`), `34` thinking tokens, `format_status=ok`.
  - `smoke-2` (`domain="general_text"`, `enable_thinking=False`, `max_new_tokens=256`) → `route=b0_bypass` (`thinking_disabled`), `gate_scale=0.0`, `0` thinking tokens, `format_status=ok`.
  - `smoke-3` (`domain="math"`, `enable_thinking=True`, `max_new_tokens=4096`) → `route=b0_bypass` (`cap_exceeds_max:4096>2048`), `gate_scale=0.0`, `format_status=ok`.

### Cách sử dụng nhanh

```bash
# Suy luận qua runtime có định tuyến chính sách & ghi telemetry JSONL
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v8_infer \
  --prompt "A shop sells 3 notebooks at $4 each and 2 pens at $1.50 each. Total cost?" \
  --domain math --max-new-tokens 2048 \
  --telemetry-log runs/pilot-telemetry.jsonl

# Yêu cầu chat/text thường (tự động đi qua b0_bypass)
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v8_infer \
  --prompt "Summarize why daylight saving time exists in 2 sentences." \
  --no-thinking --domain general_text \
  --telemetry-log runs/pilot-telemetry.jsonl
```
