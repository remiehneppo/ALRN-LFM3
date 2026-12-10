# Hoàn thiện Triển khai Pilot `v8-static @ 0.70` (`MMLU-Pro @ 2.048`, `Multi-Turn`, `Tiếng Việt`, `HTTP Serving` & `Telemetry`)

Tài liệu này tổng kết chặng **Hướng 1** đưa checkpoint **`v8-static` seed 123 (`gate_scale=0.70`, `K=8`, `T=0`, SHA-256 `cd077e8f1a59da8135810dadd7447d13c36696a023f5c8bf4bbce6a0d40a47f1`)** từ trạng thái sẵn sàng thí nghiệm ([results-v8-track-a-pilot-readiness.md](results-v8-track-a-pilot-readiness.md)) sang dịch vụ pilot chạy thực tế có chính sách định tuyến khóa chặt và giám sát telemetry.

---

## 1. MMLU-Pro Reasoning 200 ở `cap = 2.048` (STEM & Luật)

- **Phương pháp:** Mở rộng trực tiếp từ [runs/v8-static-a070-mmlupro200-cap1024-r1](../runs/v8-static-a070-mmlupro200-cap1024-r1) bằng [v8_cap_extend.py](../alrn/latent/v8_cap_extend.py): kiểm tra tiền tố tất định trên `10` câu `eos` ở cả hai nhánh (**`20/20` khớp tuyệt đối mọi trường** tại `cap = 2.048`), sau đó chạy mới `156` ca `b0` chạm trần + `53` ca `static` chạm trần với thời gian CUDA đo trực tiếp.
- **Nguồn số liệu:** [report.json](../runs/v8-static-a070-mmlupro200-cap2048-r1/report.json) · [analysis.json](../runs/v8-static-a070-mmlupro200-cap2048-r1/analysis.json)

| Ngưỡng `cap` | Nhánh | Đúng (`n=200`) | Accuracy | 4 ô ghép cặp (`Cả 2 / Static / b0 / Sai 2`) | Chạm trần (`cap`) | `invalid_thinking` | Tổng token | Token / bài đúng | `p50` / `p95` (s) |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| `1.024` | `b0` | `40` | `20.00%` | `39 / 62 / 1 / 98` | `156` | `0` | `185.956` | `4.648.9` | `14.12s / 14.61s` |
| | **`static`** | **`101`** | **`50.50%`** | | **`53`** | **`0`** | **`124.774`** | **`1.235.4`** | **`9.01s / 14.99s`** |
| `2.048` | `b0` | `65` | `32.50%` | `62 / 51 / 3 / 84` | `124` | `0` | `325.914` | `5.014.1` | `28.43s / 35.31s` |
| | **`static`** | **`113`** | **`56.50%`** | | **`21`** | **`0`** | **`159.657`** | **`1.412.9`** | **`9.01s / 29.67s`** |

- **Bootstrap phân tầng theo miền (`10.000` draws, `seed=42`) tại `cap = 2.048`:**
  - `accuracy_static − accuracy_b0`: **`+24.00%`** (`CI 95%: [+18.00%, +30.00%]`) — đạt vượt xa cổng `CI95[0] ≥ -1.0%`.
  - Tỷ lệ `tokens/bài đúng`: **`0.282`** (`CI 95%: [0.233, 0.336]`, giảm **`3.55×`**).
  - Tỷ lệ tổng token: **`0.490`** (`CI 95%: [0.452, 0.529]`).
  - Tỷ lệ `p95` latency: **`0.840`** (`CI 95%: [0.791, 0.861]`; `p50` nhanh hơn **`3.15×`**: `9.01s` vs `28.43s`).
- **Chi tiết 5 miền ở `cap = 2.048` (`n = 40` mỗi miền, `b0 → static`):**
  - `chemistry`: `19/40 → 30/40` (`cap: 20 → 1`, ghép cặp `18 / 12 / 1 / 9`)
  - `computer science`: `18/40 → 25/40` (`cap: 17 → 2`, ghép cặp `17 / 8 / 1 / 14`)
  - `engineering`: `4/40 → 18/40` (`cap: 36 → 12`, ghép cặp `4 / 14 / 0 / 22`)
  - `law`: `1/40 → 13/40` (`cap: 37 → 1`, ghép cặp `1 / 12 / 0 / 27`)
  - `physics`: `23/40 → 27/40` (`cap: 14 → 5`, ghép cặp `22 / 5 / 1 / 12`)
- **Kết luận cổng MMLU-2048:** **ĐẠT** trên cả 5 miền → giữ **`max_cap_for_v8 = 2048`** đồng nhất cho cả toán và STEM/Luật.

---

## 2. Stress Test Hội thoại Nhiều Lượt (`20 × 3` lượt) & Toán/Logic Tiếng Việt (`30` bài)

- **Nguồn số liệu:** [v8_multiturn_vi_eval.py](../alrn/latent/v8_multiturn_vi_eval.py) · [multiturn_math20.jsonl](../runs/v8-eval-datasets/multiturn_math20.jsonl) · [vi_reasoning30.jsonl](../runs/v8-eval-datasets/vi_reasoning30.jsonl) · [report.json](../runs/v8-static-a070-multiturn-vi-cap1024-r1/report.json)

### 2.1 Hội thoại nhiều lượt (`20` hội thoại × `3` lượt = `60` lượt, `cap = 1.024`, greedy)

| Chỉ số | `b0` | **`v8-static @ 0.70`** | Chênh lệch / Tỷ lệ (CI 95% cụm hội thoại, 10k draws) |
|---|---:|---:|---|
| **Tổng lượt đúng (`n = 60`)** | `57/60` (`95.00%`) | **`58/60` (`96.67%`)** | **`+1.67%`** `[0.00%, +5.00%]` (`0` ca mất `b0_only`) |
| **Đúng cả 3 lượt (`n = 20`)** | `17/20` (`85.0%`) | **`18/20` (`90.0%`)** | **`+5.00%`** `[0.00%, +15.00%]` |
| Theo từng lượt (`Lượt 1 / 2 / 3`) | `19/20` · `20/20` · `18/20` | **`20/20` · `20/20` · `18/20`** | `static` không làm rớt bất kỳ lượt nào mà `b0` đúng |
| `cap_hits` / `invalid_thinking` | `2` / `0` | **`0`** / **`0`** | — |
| `tokens/bài đúng` (`tok/đúng`) | `264.9` (`15.102` tok) | **`123.3` (`7.151` tok)** | **`0.465`** `[0.405, 0.533]` (**`2.15×`** rẻ hơn) |
| Latency `p50` / `p95` (s) | `2.92s / 10.81s` | **`1.44s / 4.18s`** | Cụm `p95` ratio **`0.426`** `[0.330, 0.585]` |

- Hai ca sai ở lượt 3 (`mt-03-t3`, `mt-17-t3`) đều sai ở cả `b0` (chạm trần `1.024`) lẫn `static` (`135` vs `270`, `40` vs `64`). Kết quả mở khóa **`max_turns_for_v8 = 6`**.

### 2.2 Toán & Logic Tiếng Việt (`n = 30`, `cap = 1.024`, greedy)

| Chỉ số | `b0` | **`v8-static @ 0.70`** | Chênh lệch / Tỷ lệ (CI 95%, 10k draws) |
|---|---:|---:|---|
| **Đúng (`n = 30`)** | `29/30` (`96.67%`) | **`30/30` (`100.00%`)** | **`+3.33%`** `[0.00%, +10.00%]` (ghép cặp `29 / 1 / 0 / 0`) |
| `cap_hits` / `invalid_thinking` | `1` (`vi-23`) / `0` | **`0`** / **`0`** | — |
| `tokens/bài đúng` (`tok/đúng`) | `272.0` (`7.889` tok) | **`158.1` (`4.743` tok)** | **`0.581`** `[0.425, 0.717]` (**`1.72×`** rẻ hơn) |
| Latency `p50` / `p95` (s) | `2.88s / 10.73s` | **`2.05s / 4.14s`** | `p95` ratio **`0.386`** `[0.195, 0.892]` (**`2.59×`** nhanh hơn) |

- Kết quả mở khóa các miền tiếng Việt (`vi_math`, `vietnamese_math`, `vi_reasoning`) trong `DeploymentPolicy`.

---

## 3. Chính sách Triển khai Cuối & Vận hành HTTP API / Telemetry

### 3.1 `DeploymentPolicy` đã khóa trong [v8_runtime.py](../alrn/latent/v8_runtime.py)

- `checkpoint`: `runs/v8-deploy-static-a070/checkpoint` (kiểm tra SHA-256 bắt buộc: `cd077e8f1a59da8135810dadd7447d13c36696a023f5c8bf4bbce6a0d40a47f1`)
- `gate_scale`: `0.70` · `max_cap_for_v8`: `2048` · `max_turns_for_v8`: `6` · `allow_sampling`: `True` · `require_thinking`: `True`
- `allowed_domains`: `math`, `logic`, `stem`, `physics`, `chemistry`, `computer_science`, `engineering`, `law`, `bbh_reasoning`, `formal_fallacies`, `multistep_arithmetic_two`, `temporal_sequences`, `disambiguation_qa`, `date_understanding`, `vi_math`, `vietnamese_math`, `vi_reasoning`
- `blocked_domains`: `general_text`, `creative_writing`, `dyck_languages` (cộng mọi domain ngoài danh sách hoặc `enable_thinking=False` hoặc `max_tokens > 2048` hoặc `user_turns > 6` đều tự động định tuyến về `b0_bypass`).

### 3.2 Khởi động HTTP Server & Theo dõi Telemetry

- **Server OpenAI-compatible + SSE streaming:** [v8_server.py](../alrn/latent/v8_server.py)
  - Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (`stream=False` và `stream=True`), `GET /v1/telemetry/summary`.
- **Telemetry CLI:** [v8_telemetry.py](../alrn/latent/v8_telemetry.py)

```bash
# 1. Khởi chạy HTTP server (1 GPU worker thread-safe)
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v8_server \
  --host 127.0.0.1 --port 8080 --telemetry-log runs/pilot-telemetry.jsonl

# 2. Gọi thử non-streaming & streaming SSE
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 14 + 29?\nAfter thinking, give only the final answer."}],"domain":"math","max_tokens":1024}'

# 3. Xem tổng hợp telemetry & cảnh báo (invalid_thinking / cap_hit_rate > 10%)
.venv/bin/python -m alrn.latent.v8_telemetry --log runs/pilot-telemetry.jsonl
```

- **Kiểm thử thực tế trên GPU (`runs/v8-server-smoke/`):** Đã chạy live HTTP server qua `httpx` với 3 request thật (`live-1` non-stream math → `v8_static`, `live-2` `enable_thinking=False` → `b0_bypass`, `live-3` SSE streaming 2 lượt → `v8_static`, `50` chunks kết thúc bằng `data: [DONE]`), `0` `invalid_thinking`, tổng hợp khớp [telemetry.jsonl](../runs/v8-server-smoke/telemetry.jsonl) và [summary.json](../runs/v8-server-smoke/summary.json).
