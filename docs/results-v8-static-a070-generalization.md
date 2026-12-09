# Xác nhận `v8-static @ 0.70` ở cap 1.024 và Kiểm tra Khả năng Tổng quát hóa (`Math 400` → `GSM1k` → `GSM-Symbolic`)

Tài liệu này tổng kết chương trình kiểm chứng triển khai cho checkpoint **`v8-static` seed 123 (`gate_scale=0.70`, `K=8`, `T=0`)** trên bài toán lời văn tiếng Anh ở ngưỡng `max_new_tokens=1024`, so ghép cặp trực tiếp với backbone gốc **`b0`** (`LiquidAI/LFM3-1.7B`) trên cùng phần cứng, cùng prompt template và cùng grader.

---

## 1. Quyết định Triển khai & Phạm vi Kết luận

- **Quyết định theo tiêu chí đã khóa:** **MỞ RỘNG PILOT TOÁN TIẾNG ANH Ở CAP 1.024.**
  1. **Bước A (Math 400) đạt:** `v8-static` đạt **`360/400` (`90.00%`)**, `0` `invalid_thinking`, `tokens/bài đúng = 238.6` (so với `b0 = 524.5`), và **khớp 400/400 ID trên mọi trường dữ liệu** (`correct`, `answer`, `thinking_tokens`, `total_completion_tokens`, `stop_reason`, `format_status`) với rollout lịch sử của cả hai nhánh.
  2. **Bước B (GSM1k, phép thử chính, `n=1.203`) đạt:** `v8-static` đạt **`1.044/1.203` (`86.78%`)** so với `b0` đạt **`881/1.203` (`73.23%`)**, chênh lệch ghép cặp **`+13.55%`** với **cận dưới CI 95% = `+11.22% > 0`** (`[+11.22%, +15.88%]`, 10.000 bootstrap draws, seed 42), đồng thời giảm `tokens/bài đúng` từ **`782.8` → `324.5`** (tỷ lệ **`0.415`**, CI 95% `[0.395, 0.435]`).
  3. **Bước C (GSM-Symbolic `main`, `100` template × instance `0, 1`) củng cố:** `v8-static` đạt **`164/200` (`82.00%`)** so với `b0` **`134/200` (`67.00%`)**, chênh lệch ghép cặp **`+15.00%`** (`CI 95% [+8.00%, +22.50%]`), tỷ lệ template đúng **cả hai biến thể** tăng từ **`59/100` → `76/100`** (`+17.0%`, `CI 95% [+7.0%, +27.0%]`), `tokens/bài đúng` giảm từ **`900.8` → `374.4`** (tỷ lệ **`0.416`**, CI 95% `[0.355, 0.483]`).
- **Phạm vi và giới hạn kết luận:** Kết luận áp dụng cho năng lực tổng quát hóa của adapter `v8-static @ 0.70` trên **toán lời văn tiếng Anh ở `cap=1024`** ngoài các tập dự án đã dùng (adapter train hoàn toàn trên dữ liệu không chứa GSM1k/GSM-Symbolic/SVAMP). Mức độ backbone `LFM3-1.7B` từng tiếp xúc các tập công khai trong pretraining vẫn chưa xác định. Ở các ca vốn `b0` kết thúc đúng nhưng `static` làm sai (`6` ở Math 400, `29` ở GSM1k, `7` ở GSM-Symbolic), nguyên nhân chủ yếu là rút ngắn lập luận dẫn đến chọn sai tiền đề/thiết lập bài toán, cộng thêm `2` ca lỗi định dạng `$...$` trên GSM1k và `1` ca sai số học hiển thị rõ ràng trên GSM-Symbolic. Mốc `cap=2048` và việc huấn luyện thêm `T=1` tiếp tục được đánh giá riêng.

---

## 2. Khóa Phép đo & Truy nguyên Dữ liệu (Provenance)

### 2.1 Cấu hình mô hình, môi trường và grader

| Thành phần | Giá trị đã khóa |
|---|---|
| Checkpoint triển khai | [runs/v8-deploy-static-a070/checkpoint/manifest.json](../runs/v8-deploy-static-a070/checkpoint/manifest.json) |
| `v8_scratchpad.safetensors` SHA-256 | `cd077e8f1a59da8135810dadd7447d13c36696a023f5c8bf4bbce6a0d40a47f1` |
| Manifest checkpoint SHA-256 | `faa83741777badc047d306b35247a6b8dc3e140045ad29c5d0d4b3270c5ba082` |
| Tham số `v8` | `K=8`, `T=0`, `layers=[6, 10, 14, 18]`, `rank=32`, `gate_scale=0.70` |
| Backbone & Tokenizer | `LiquidAI/LFM3-1.7B` @ `1da06bec6a819da10b54c67e5c90972b46d81871` |
| Tokenizer SHA-256 | `ff10bf19b00bb706d4b3273ca52baf9687254ce06e9b3f8b8c82420fc690f9c6` |
| Prompt template SHA-256 | `ab602ef56b287b0c68fbc37a76687b07b1b8b4308d675b66b96e370dbc86cd91` (`enable_thinking=True` + `\nAfter thinking, give only the final answer.`) |
| Grader | `v8-numeric-v1` ([scoring.py](../alrn/latent/scoring.py), SHA-256 `4883ea287732945cd0927f5bee211996ececf6cb46093621a6be46fdcd695a3b`) |
| GPU & Phần mềm | `NVIDIA GeForce RTX 5060 Ti`, `torch 2.11.0+cu128`, `CUDA 12.8`, `transformers 5.23.0` |
| Chế độ sinh | Tuần tự, `batch_size=1`, `BF16`, `sdpa`, greedy (`do_sample=False`), `cap=1024`, luân phiên block `50` câu |
| Git commit gốc | `2a0473bb3a913e00ca6c97096ea2906b11499389` (cộng hash 15 file worktree lưu trong từng `report.json`) |

### 2.2 Chuẩn bị dữ liệu, lọc trùng và hash tập đề

| Tập dữ liệu | Nguồn & Revision đã pin | SHA-256 tệp gốc | Lọc trùng & Đặc tả | `questions_sha256` | `run_fingerprint` |
|---|---|---|---|---|---|
| **A. Math 400** | `gsm_test.jsonl` (200) + `svamp.jsonl` (200) | — | Cố định seed 42 theo `--per-family 200` | `8e875b0d80dc9aa90b11e1b94a2573054c406e44ba0194c0b4c20bdb20749be7` | `7cd5feeb5de1ae25eb1163e6312b0ea67446f3608e47ba4549ef18c886f757f1` |
| **B. GSM1k** | `ScaleAI/gsm1k` @ `bc09569d09a614b9b530edc7f076fb214ac10493` (`data/test/data-00000-of-00001.arrow`) | `bf7b848f2badbdcb138d6fbc1f246a1902337ce4c00cc079e4f35baf8ed10764` | Thô `1.205` → loại **`2`** câu trùng chính xác với `grpo_train` (`gsm1k-test-0388` ↔ `gsm8k-train-130`, `gsm1k-test-1050` ↔ `gsm8k-train-131`) → còn **`1.203`** câu; `0` ca nghi gần trùng (`near_duplicate_count=0`) | `8fa4d04564abacdf4c6e09a28f27e22c99f681ed3e91482848205eb7c3ab6267` | `d6c60515ec09fa247d619d53555fcfe3e9a9534eded31b12a724861751eba03e` |
| **C. GSM-Symbolic** | `apple/GSM-Symbolic` @ `93b5b3758d9d9841ffe81d6cd2ae2b030685b078` (`main/test.jsonl`) | `945055837b232bd9b56827b1e3a5aa019075f29e8ba4669d9a9df8b4439a291f` | `100` template × `instance ∈ {0, 1}` = **`200`** đề; `0` trùng prompt trực tiếp; **`15`** template gắn cờ `original_in_math400=True` | `6ef6a34f71446d64c43577922e26940b1cd05c8ec3068758daa77d13939c5724` | `c3988d3cd974543b41fc46fd678f34c76cd3626a299d063ac4f0bd3c9a5a3679` |

---

## 3. Bảng Kết quả Chính theo Từng Tập (`cap = 1.024`)

### 3.1 Tổng hợp 3 tập (`b0` vs `v8-static @ 0.70`)

| Tập (`n`) | Nhánh | Đúng (`n`) | Accuracy | 4 ô ghép cặp (`Cả 2 / Static / b0 / Sai 2`) | Chạm trần (`cap`) | `invalid_thinking` | Tổng token | Token / bài đúng | `p50` / `p95` (s) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| **A. Math 400** (`400`) | `b0` | `330/400` | `82.50%` | `324 / 36 / 6 / 34` | `61` | `0` | `173.075` | `524.5` | `4.05s / 13.90s` |
| | **`static`** | **`360/400`** | **`90.00%`** | | **`9`** | **`0`** | **`85.902`** | **`238.6`** | **`1.76s / 9.54s`** |
| **B. GSM1k** (`1.203`) | `b0` | `881/1.203` | `73.23%` | `852 / 192 / 29 / 130` | `297` | `0` | `689.663` | `782.8` | `6.47s / 13.36s` |
| | **`static`** | **`1.044/1.203`** | **`86.78%`** | | **`50`** | **`0`** | **`338.797`** | **`324.5`** | **`2.57s / 13.12s`** |
| **C. GSM-Symbolic** (`200`) | `b0` | `134/200` | `67.00%` | `127 / 37 / 7 / 29` | `63` | `0` | `120.706` | `900.8` | `6.69s / 13.45s` |
| | **`static`** | **`164/200`** | **`82.00%`** | | **`14`** | **`0`** | **`61.399`** | **`374.4`** | **`2.61s / 13.87s`** |

- **Chi tiết theo họ trên Math 400 (A):**
  - `gsm8k` (`n=200`): `b0 = 156/200 (78.00%, 690.7 tok/đúng)` vs `static = 174/200 (87.00%, 308.9 tok/đúng)`; ghép cặp `151 / 23 / 5 / 21`.
  - `svamp` (`n=200`): `b0 = 174/200 (87.00%, 375.5 tok/đúng)` vs `static = 186/200 (93.00%, 172.9 tok/đúng)`; ghép cặp `173 / 13 / 1 / 13`.
- **Đối chiếu lịch sử theo từng ID ở Bước A:** Cả `b0` (`330/400`) lẫn `static` (`360/400`) đạt **`400/400` khớp tuyệt đối** trên toàn bộ các trường (`correct`, `answer`, `total_completion_tokens`, `thinking_tokens`, `stop_reason`, `format_status`), `any_field_diff_count = 0`, `correct_set_identical = True`.

### 3.2 Khoảng tin cậy Bootstrap ghép cặp 95% (`10.000` lần rút mẫu, seed `42`)

| Tập & Đơn vị rút mẫu | `accuracy_static − accuracy_b0` | Tỷ lệ `tokens/bài đúng` (`static / b0`) | Tỷ lệ tổng token (`static / b0`) | Tỷ lệ `p95` latency (`static / b0`) |
|---|---|---|---|---|
| **A. Math 400** (phân tầng `gsm8k`/`svamp`) | **`+7.50%`** `[+4.50%, +10.50%]` (`360` vs `330`) | **`0.455`** `[0.419, 0.493]` (`238.6` vs `524.5`) | **`0.496`** `[0.463, 0.531]` (`85.902` vs `173.075`) | **`0.686`** `[0.566, 0.853]` (`9.54s` vs `13.90s`) |
| **B. GSM1k** (theo từng câu, `n=1.203`) | **`+13.55%`** **`[+11.22%, +15.88%]`** (`1.044` vs `881`) | **`0.415`** `[0.395, 0.435]` (`324.5` vs `782.8`) | **`0.491`** `[0.474, 0.508]` (`338.797` vs `689.663`) | `0.982` `[0.852, 1.026]` (`13.12s` vs `13.36s`) |
| **C. GSM-Symbolic** (theo cụm template, `100` cụm × `2`) | **`+15.00%`** `[+8.00%, +22.50%]` (`164` vs `134`) | **`0.416`** `[0.355, 0.483]` (`374.4` vs `900.8`) | **`0.509`** `[0.457, 0.561]` (`61.399` vs `120.706`) | `1.031` `[0.728, 1.040]` (`13.87s` vs `13.45s`) |

- Trên GSM1k và GSM-Symbolic, `p50` latency giảm `2.5×–2.6×` (`6.47s → 2.57s` và `6.69s → 2.61s`), còn `p95` giữ gần mức `~13.1s–13.9s` vì vẫn còn lần lượt `50/1.203` (`4.16%`) và `14/200` (`7.00%`) ca chạm trần `cap=1024`.

### 3.3 Độ bền theo Template trên GSM-Symbolic (`100` template × `instance 0, 1`)

| Phân nhóm template (`n`) | Nhánh | Đúng cả 2 biến thể | Chỉ đúng 1 biến thể | Sai cả 2 biến thể | Số lượt đúng (`instance`) |
|---|---|---:|---:|---:|---:|
| **Toàn bộ (`100` template)** | `b0` | `59` | `16` | `25` | `134/200` (`67.0%`) |
| | **`static`** | **`76`** | **`12`** | **`12`** | **`164/200`** (`82.0%`) |
| `original_in_math400 = False` (`85` template) | `b0` | `49` | `15` | `21` | `113/170` (`66.5%`) |
| | **`static`** | **`65`** | **`8`** | **`12`** | **`138/170`** (`81.2%`) |
| `original_in_math400 = True` (`15` template) | `b0` | `10` | `1` | `4` | `21/30` (`70.0%`) |
| | **`static`** | **`11`** | **`4`** | **`0`** | **`26/30`** (`86.7%`) |

- Chênh lệch tỷ lệ template đúng **cả hai biến thể**: **`+17.0%`** (`76%` vs `59%`, `CI 95% [+7.0%, +27.0%]`).
- Chuyển trạng thái theo template (`b0 → static`):
  - Cải thiện: `one_correct → both_correct`: `13`, `both_wrong → both_correct`: `9`, `both_wrong → one_correct`: `5` (tổng `27` template tiến bộ).
  - Giữ nguyên: `both_correct → both_correct`: `54`, `one_correct → one_correct`: `2`, `both_wrong → both_wrong`: `11` (tổng `67`).
  - Lùi: `both_correct → one_correct`: **`5`** (`t034`, `t035`, `t037`, `t070`, `t074`), `one_correct → both_wrong`: **`1`** (`t082`).

---

## 4. Phân tích Cơ chế & Kiểm tra Ca Thắng/Thua từ Completion

### 4.1 Bảng phân rã cơ chế theo hành vi của `b0`

| Tập | `b0` chạm trần (`cap`) | `static` cứu từ nhóm `b0` chạm trần | Cả hai sai trong nhóm `b0` chạm trần (cả hai chạm trần) | `b0` kết thúc đúng | `static` giữ đúng | `static` làm mất | `b0` kết thúc sai (`non-cap`) | `static` cứu trong nhóm `b0` kết thúc sai | Cả hai kết thúc nhưng khác đáp án (`static` đúng / `b0` đúng) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A. Math 400** | `61` | **`34`** (`55.7%`) | `27` (`8`) | `330` | `324` | **`6`** (`1.8%`) | `9` | `2` | `7` (`2 / 5`) |
| **B. GSM1k** | `297` | **`183`** (`61.6%`) | `114` (`46`) | `881` | `852` | **`29`** (`3.3%`) | `25` | `9` | `35` (`9 / 26`) |
| **C. GSM-Symbolic** | `63` | **`35`** (`55.6%`) | `28` (`14`) | `134` | `127` | **`7`** (`5.2%`) | `3` | `2` | `9` (`2 / 7`) |

Giả thuyết ban đầu được khẳng định nhất quán trên cả ba tập: nguồn lợi accuracy chủ yếu đến từ việc **cứu 55.6%–61.6% số bài làm `b0` chạm trần 1.024 token**, trong khi tỷ lệ làm mất các bài `b0` đã kết thúc đúng giữ ở mức `1.8%–5.2%`. Trên GSM1k, vì tỷ lệ `b0` chạm trần cao hơn Math 400 (`24.7%` vs `15.25%`), mức tăng accuracy ròng đạt tới `+13.55%`.

### 4.2 Tóm tắt kiểm tra completion ở từng tập

- **A. Math 400 — toàn bộ `6` ca `static` làm mất** ([audit-cases.jsonl](../runs/v8-static-a070-math400-cap1024-r1/audit-cases.jsonl)):
  - `1` ca `token_cap` (`gsm8k-test-266`, `static` chạm trần 1.024 token, `b0` kết thúc ở 716 token với đáp án đúng `118000`).
  - `5` ca `wrong_numeric_answer`: `gsm8k-test-433` (dùng nhầm `1 gallon = 16 pints` thay vì `8`, đáp `12` vs `6`), `gsm8k-test-948` (tính hoa hồng theo số tờ báo thay vì giá tiền, đáp `1.4` vs `15`), `gsm8k-test-1120` (tính `2 * 140 = 280` thay vì `560`), `gsm8k-test-478` (`3 * 200 = 600` bỏ sót người phụ trách, đáp `600` vs `621`), `svamp-chal-873` (nhầm hiệu không đổi sau khi cả hai mất `21`, đáp `30` vs `9`).
- **B. GSM1k — toàn bộ `29` ca `static` làm mất và `30` ca `static` thắng mẫu theo hash ID** ([audit-cases.jsonl](../runs/v8-static-a070-gsm1k-cap1024-r1/audit-cases.jsonl)):
  - Trong `30` ca thắng: `28` ca `b0` chạm trần `token_cap`, `2` ca `b0` lỗi trích xuất/định dạng (`gsm1k-test-1025` `b0` xuất `$115.00$`, `gsm1k-test-0673` `b0` xuất cả lời giải văn bản sau `</think>` thay vì chỉ số).
  - Trong `29` ca mất:
    - `3` ca `token_cap` (`gsm1k-test-0554`, `0806`, `0957`).
    - `2` ca `extraction_or_format_error` (`gsm1k-test-0230` xuất `$8400$` dù trong `<think>` tính đúng `8400`; `gsm1k-test-0671` xuất `$2970$` dù tính đúng `2970` — giữ nguyên grader đóng băng theo giao thức).
    - `24` ca `wrong_numeric_answer`: hầu hết là rút ngắn hoặc hiểu sai ràng buộc đề (ví dụ `gsm1k-test-0000` bỏ qua khách hàng thứ 4 ra `70` thay vì `133`; `gsm1k-test-0607` dừng ở `23` phút thay vì `25`; `gsm1k-test-0910` nhân đôi chi phí gỗ ra `40000` thay vì `20000`; `gsm1k-test-0317` tính `12/45 = 0.266` và quên nhân `100%` nên làm tròn lên `1` thay vì `27`).
- **C. GSM-Symbolic — toàn bộ `7` ca `static` làm mất** ([audit-cases.jsonl](../runs/v8-static-a070-gsmsymbolic-cap1024-r1/audit-cases.jsonl)):
  - Cả `7` ca đều là `wrong_numeric_answer` khi cả hai nhánh cùng kết thúc trước trần (`t034-i0`, `t035-i0`, `t037-i0`, `t070-i0`, `t072-i1`, `t074-i0`, `t082-i0`).
  - Có `1` ca sai phép tính cơ bản có bằng chứng phương trình trực tiếp trong completion: `gsm_symbolic-main-t037-i0` viết `5 * 5 = 10` (dẫn đến đáp án `2` thay vì `1`).
  - Các ca còn lại sai ở thiết lập/đọc đề khi nghĩ ngắn: ví dụ `t070-i0` đề cho làm `6` ngày/tuần nhưng completion thay bằng `2 weeks * 7 days/week = 14 days/month`; `t035-i0` dừng ở `210 - 42 = 168` mà quên trừ `₣30` có sẵn; `t074-i0` bỏ qua 4 học sinh vắng mặt; `t034-i0` (trùng `original_id=266` với `gsm8k-test-266` ở Math 400) bỏ qua khoản nợ cần trừ.

---

## 5. Danh mục Hồ sơ & Tệp Đầu ra

- **Bộ đề & Manifest đã pin:**
  - [gsm1k.jsonl](../runs/v8-eval-datasets/gsm1k.jsonl) · [gsm1k-manifest.json](../runs/v8-eval-datasets/gsm1k-manifest.json)
  - [gsm_symbolic.jsonl](../runs/v8-eval-datasets/gsm_symbolic.jsonl) · [gsm_symbolic-manifest.json](../runs/v8-eval-datasets/gsm_symbolic-manifest.json)
- **Kết quả Step A (Math 400):**
  - [report.json](../runs/v8-static-a070-math400-cap1024-r1/report.json) · [analysis.json](../runs/v8-static-a070-math400-cap1024-r1/analysis.json) · [audit-cases.jsonl](../runs/v8-static-a070-math400-cap1024-r1/audit-cases.jsonl) · [progress.sqlite](../runs/v8-static-a070-math400-cap1024-r1/progress.sqlite)
- **Kết quả Step B (GSM1k):**
  - [report.json](../runs/v8-static-a070-gsm1k-cap1024-r1/report.json) · [analysis.json](../runs/v8-static-a070-gsm1k-cap1024-r1/analysis.json) · [audit-cases.jsonl](../runs/v8-static-a070-gsm1k-cap1024-r1/audit-cases.jsonl) · [progress.sqlite](../runs/v8-static-a070-gsm1k-cap1024-r1/progress.sqlite)
- **Kết quả Step C (GSM-Symbolic):**
  - [report.json](../runs/v8-static-a070-gsmsymbolic-cap1024-r1/report.json) · [analysis.json](../runs/v8-static-a070-gsmsymbolic-cap1024-r1/analysis.json) · [audit-cases.jsonl](../runs/v8-static-a070-gsmsymbolic-cap1024-r1/audit-cases.jsonl) · [progress.sqlite](../runs/v8-static-a070-gsmsymbolic-cap1024-r1/progress.sqlite)
