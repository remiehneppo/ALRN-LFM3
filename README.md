# ALRN–LFM3

Pilot kiểm tra lượt MLP thứ hai trên hai nhiệm vụ gồm dự đoán bước kế tiếp khi đã biết trạng thái trước đó và tự suy ra đáp án qua nhiều bước. Sau khi qua cả hai cổng, GRPO thử giảm token thinking trong biên accuracy đã chốt. Backbone đóng băng và thinking bật trong cả hai pha. Dữ liệu, seed, revision và ngân sách được khóa trong [latent-pilot.toml](latent-pilot.toml).

## Môi trường

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match 'torch==2.11.0+cu128' -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
uv venv --python 3.12 .venv-grpo
uv pip install --python .venv-grpo/bin/python --index https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match 'torch==2.11.0+cu128' -r requirements-grpo.txt
```

Dùng GPU riêng khi đo latency. Smoke ghi phiên bản thư viện, thông tin GPU, thời gian cập nhật và peak VRAM. Trên cùng môi trường, dùng lại lệnh sau khi bị ngắt để tiếp tục từ checkpoint hoàn chỉnh.

## Pilot v8 (`v8-static @ 0.70`) — Triển khai & Tổng kết

Checkpoint **`v8-static` seed 123 (`K=8`, `T=0`, `gate_scale=0.70`, `598K` tham số = `0.035%` backbone)** đã vượt toàn bộ cổng tổng quát hóa, mở rộng ngân sách `cap = 2.048`, ngoài miền STEM/Luật, hội thoại nhiều lượt, tiếng Việt, sampling (`temp=0.6`) và đóng gói runtime phục vụ HTTP:

- **Tổng kết kiến trúc `v8` & tối ưu `v8b`:** [docs/results-v8.md](docs/results-v8.md)
- **Xác nhận `cap = 1.024` (Math 400, GSM1k `n=1.203`, GSM-Symbolic):** [docs/results-v8-static-a070-generalization.md](docs/results-v8-static-a070-generalization.md)
- **Sẵn sàng Pilot Hướng A (`GSM1k @ 2.048`, `BBH-Unseen6`, `MMLU-Pro 200`, `Sampling 100×3`, Runtime):** [docs/results-v8-track-a-pilot-readiness.md](docs/results-v8-track-a-pilot-readiness.md)
- **Hoàn thiện triển khai (`MMLU-Pro @ 2.048`, `Multi-Turn`, `Tiếng Việt`, `HTTP Server`, `Telemetry`):** [docs/results-v8-pilot-deployment.md](docs/results-v8-pilot-deployment.md)

```sh
# 1. Suy luận CLI qua runtime định tuyến chính sách + telemetry JSONL
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v8_infer \
  --prompt "What is 14 + 29?\nAfter thinking, give only the final answer." \
  --domain math --max-new-tokens 2048 \
  --telemetry-log runs/pilot-telemetry.jsonl

# 2. Chạy OpenAI-compatible HTTP/SSE server
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v8_server \
  --host 127.0.0.1 --port 8080 --telemetry-log runs/pilot-telemetry.jsonl

# 3. Xem thống kê & cảnh báo telemetry
.venv/bin/python -m alrn.latent.v8_telemetry --log runs/pilot-telemetry.jsonl
```

## Pilot v7a

Xem [kết quả V7a đến hiện tại và điểm tiếp tục nghiên cứu](docs/v7-roadmap-plan.md#kết-quả-v7a-hiện-tại-và-điểm-tiếp-tục-nghiên-cứu).

[Roadmap v7](docs/v7-roadmap-plan.md) định nghĩa các cổng trước khi mở huấn luyện nén CoT. Pilot hiện tại ép một vị trí latent vào giữa prompt đã render với thinking bật và thẻ `</think>`. Dùng cùng lịch prefill/decode trong train và eval.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v7a --smoke --output runs/v7a-smoke
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v7a --output runs/v7a-seed42
```

Mỗi lệnh cần thư mục output mới. Pilot chạy một lượt và ghi checkpoint adapter sau khi huấn luyện từng nhánh. `manifest.json` ghi cấu hình và dấu vân tay dữ liệu, `report.json` ghi accuracy theo độ sâu, `paired.json` ghi chênh lệch ghép cặp theo ID và CI bootstrap cho một seed. Thời gian đo trên đường chấm đáp án cưỡng bức chỉ dùng để chẩn đoán. Với nhánh `b3`, adapter chỉ hoạt động ở vị trí feedback trong pilot này.

Cấu hình curriculum dùng warm-up một bước, rồi hai bước và tập trộn depth 2–4. Với mỗi kiến trúc B3, local và block, pilot huấn luyện hai nhánh ghép cặp trên cùng thứ tự dữ liệu. Nhánh `-state` thêm loss dự đoán trạng thái sau bước đầu tiên trong các bài nhiều bước. Đọc trạng thái sau vòng đầu với local và block, và từ tầng cuối của cụm thử nghiệm với B3. Nhánh `-off` dùng lại checkpoint `-state`, giữ slot và bỏ extra loop khi chấm.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v7a --config latent-pilot-v7a-state.toml \
  --output runs/v7a-state-seed42
```

Pilot nén một bước dùng dữ liệu mod 11 depth 2–3 và đầu đọc tuyến tính 11 lớp. So trực tiếp, một dòng trạng thái dự đoán từ logits của backbone, dòng trạng thái đúng làm đối chứng, và một slot latent với cùng checkpoint khi bật/tắt local KVShare. Pilot ép ranh giới thinking và chấm nhãn đáp án, nên số vị trí chỉ mô tả phép thay thế đã thiết kế.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v7a_compress \
  --output runs/v7a-compress-seed42
```

Pilot giải tiếp dùng một khối chuyển trạng thái chung được huấn luyện trên các phép mod 11 một bước. Cả nhánh đối chứng và nhánh latent nhận các phép còn lại theo đúng thứ tự từ dữ liệu. Đối chứng nhận trạng thái đúng sau bước đầu. Nhánh latent truyền phân phối 11 trạng thái từ đầu đọc LFM3 vào cùng khối chuyển đã đóng băng. Báo cáo so cùng checkpoint khi bật/tắt local KVShare.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v7a_continue \
  --output runs/v7a-continue-seed42
```

Pilot một phép tách các bộ `(trạng thái, phép, toán hạng)` trước khi render. Train dùng hai cách diễn đạt, validation và test dùng cách diễn đạt thứ ba. Chọn checkpoint theo validation. Phép chuyển tiếp chỉ chấm các chuỗi mà phép đầu thuộc tập test của pilot một phép.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v7a_atomic \
  --output runs/v7a-atomic-seed42
```

## Pha 1

```sh
.venv/bin/python -m alrn.latent prepare-data
.venv/bin/python -m alrn.latent train-phase1 --smoke
.venv/bin/python -m alrn.latent train-phase1
.venv/bin/python -m alrn.latent evaluate-phase1
```

Xem `runs/latent-pilot-v2/data/manifest.json` và kiểm tra `review-40.jsonl` trước smoke. B3, ALRN và identity được huấn luyện trên cùng 4.096 mẫu online cho từng seed. Identity giữ adapter và hai gate của ALRN, đồng thời thay lượt MLP thứ hai bằng phép đồng nhất trong lúc train. Knockout áp dụng phép can thiệp tương tự trên checkpoint ALRN đã huấn luyện. Chọn checkpoint theo accuracy trạng thái trên validation.

Bài đo giới hạn nhãn chấm trạng thái có gợi ý, đáp án có gợi ý và đáp án chỉ từ trạng thái ban đầu trên toàn bộ test và OOD. Với câu chỉ có trạng thái ban đầu, OOD yêu cầu đủ năm hoặc sáu phép biến đổi. Sinh tự do tại batch 1 trên 12 câu cố định mỗi split để lấy EOS, lỗi định dạng và thời gian. Các nhánh huấn luyện cũng được đo trên 12 câu GSM8K test cố định để theo dõi chuyển giao trước và sau distillation.

Cổng OOD có gợi ý yêu cầu ALRN hơn B3 ít nhất 3 điểm phần trăm về accuracy trạng thái, cận dưới CI 95% dương trước B3 và knockout, cùng cận dưới chênh lệch accuracy đáp án từ −2 điểm phần trăm trở lên so với B3. Cổng nhiều bước yêu cầu cận dưới CI 95% dương cho accuracy đáp án của ALRN trước B3, identity đã huấn luyện và knockout. Báo cáo ghi chênh lệch từng seed. CI lấy mẫu lại theo câu sau khi lấy trung bình qua các seed đã chạy.

```sh
.venv/bin/python -m alrn.latent train-phase1 --distill
.venv/bin/python -m alrn.latent evaluate-phase1 --distill
```

Distillation chỉ chạy sau cổng solver. Teacher duyệt ứng viên GSM8K đã qua kiểm số học, ghi logits BF16 cho các target đã căn token và mở train khi đủ 640 cặp. Giữ checkpoint distill khi accuracy trạng thái validation cao hơn solver và NLL neo tăng tối đa 2%. Nếu không đạt, dùng checkpoint solver tương ứng.

## Pha 2

```sh
.venv-grpo/bin/python -m alrn.latent train-grpo --smoke
.venv-grpo/bin/python -m alrn.latent train-grpo --probe
.venv-grpo/bin/python -m alrn.latent train-grpo
.venv-grpo/bin/python -m alrn.latent train-grpo --evaluate
.venv/bin/python -m alrn.latent report
```

Smoke kiểm tra tương thích TRL trên adapter ALRN của smoke Pha 1. Probe và train dùng checkpoint seed 42 đã qua cổng Pha 1, ưu tiên kết quả distill nếu qua cổng OOD. Probe cần ít nhất 8 trong 32 nhóm có cả đáp án đúng và sai, với dưới 50% rollout chạm cap. Probe và train dùng cùng temperature 0,8, `top_p=1.0`, `top_k=0` và `repetition_penalty=1.0`. Hai nhánh train dùng cùng thứ tự prompt. Nhánh phạt độ dài bắt đầu phạt từ nhóm thứ 65. Hai nhánh chọn checkpoint từ các mốc 128, 192 và 256. Đánh giá dùng greedy với cap 2.048 và cùng verifier, trên GSM8K test, SVAMP, BBH và OOD có knockout.

Cổng cuối yêu cầu giảm ít nhất 10% median token thinking trên những câu GSM8K mà cả hai nhánh GRPO trả lời đúng. Điều kiện áp dụng cho cả checkpoint được chọn của hai nhánh và cặp checkpoint tại cùng số bước với nhánh phạt. Cận dưới CI 95% của accuracy nhánh phạt độ dài so với đối chứng ở cả hai phép so sánh và Pha 1 phải từ −2 điểm phần trăm trở lên. Kết quả ở seed 42 là pilot một seed.

Toàn bộ ngân sách GPU là 24 giờ, gồm smoke, teacher, train và đánh giá. Train dành lại ít nhất 25% ngân sách cho đánh giá. `runs/latent-pilot-v2/report.json` ghi split, checkpoint, trạng thái, số mẫu và log. Có thể đọc báo cáo khi các pha còn đang chờ. Giao thức này dùng thư mục riêng. Các artifact đời trước nằm ở `runs/latent-pilot/`.

## Lịch sử

[Pilot giám sát đáp án cuối](docs/history/final-answer-pilot.md) dùng `python -m alrn`, [pilot.toml](pilot.toml) và artifact tại `runs/pilot/`. Xem [ADR chiến lược hiện hành](docs/adr/0006-latent-step-and-rlvr.md), [thuật ngữ](GLOSSARY.md) và [literature review](docs/alrn-lfm3-literature-review.md).

### V7a · Tổng quát hóa sang toán hạng chưa gặp

Chạy pilot một slot ép với môi trường LFM3 đã ghim phiên bản.

```bash
.venv/bin/python -m alrn.latent.v7a_generalize --smoke --output runs/v7a-generalize-smoke
.venv/bin/python -m alrn.latent.v7a_generalize --output runs/v7a-generalize-pilot
```

Mỗi lần huấn luyện chạy 200 bước cập nhật và chấm validation mỗi 10 bước.
Từng nhánh chọn learning rate trên seed 42 rồi dùng cùng lịch và quy tắc chọn
checkpoint cho seed 123 và 2026. Runner ghi cấu hình đã khóa trước khi chạy hai
seed xác nhận và chấm test. Xem `report.json` để biết kết quả từng seed và quyết
định qua cổng. Thư mục `atomic/` lưu split, nhật ký, checkpoint và dự đoán từng
bài. Bootstrap lấy mẫu theo cặp trạng thái–toán hạng, giữ các nhánh và cả ba
seed cùng nhau.

Khi qua cổng một phép, runner chuyển checkpoint sang chuỗi depth 2 và 3. Tại
tầng 16, depth 2 giám sát đầu ra của hai vòng bổ sung, còn depth 3 giám sát
thêm đầu ra lượt gốc. Adapter một lượt nhận nhãn trạng thái cuối. Đối chứng
dương cấp trạng thái áp chót đúng và phép cộng cuối cho khối giải tiếp đã
huấn luyện. Smoke kiểm tra cả hai giai đoạn với một bước cập nhật mỗi lần
huấn luyện. Kết quả smoke chỉ dùng để kiểm tra luồng chạy.

### V7a · Chẩn đoán giới hạn học và tổng quát hóa

```bash
.venv/bin/python -m alrn.latent.v7a_diagnose --output runs/v7a-diagnose-pilot
```

Runner dùng hai split phát triển trên seed 42 để chọn bước dừng theo loss
validation. Sau khi ghi `locked.json`, runner huấn luyện lại trên seed 123
và 2026, rồi chấm riêng cặp mới, toán hạng mới và cách diễn đạt mới. Đối chứng
gồm `b0` sinh văn bản, đầu đọc tuyến tính trên hidden state tầng 16 của backbone
đóng băng, adapter một lượt và local KVShare.

### V7a · Distillation từ vết tính toán đã kiểm chứng

```bash
.venv/bin/python -m alrn.latent.v7a_distill --smoke --output runs/v7a-distill-smoke
.venv/bin/python -m alrn.latent.v7a_distill --output runs/v7a-distill-pilot
```

Hai nhánh local KVShare dùng cùng trạng thái khởi tạo theo seed, dữ liệu, thứ
tự batch và số bước cập nhật. Nhánh distill thêm cosine loss giữa đầu ra của
slot tại tầng 16 và hidden state của LFM3 đóng băng tại `</think>` sau vết
tính toán mod 11 được kiểm chứng. Teacher chỉ xử lý các hàng train. Hai split
phát triển chọn một bước dừng chung theo loss trên cặp mới. `locked.json`
lưu quyết định trước khi chạy xác nhận. `report.json` lưu accuracy từng seed
và khoảng tin cậy bootstrap ghép cặp theo bài.

Biến thể `--residual` so phần thay đổi từ lượt gốc đến vòng hai của slot với
hiệu hidden state teacher tại `</think>` khi có và khi không có vết tính toán.
Nhánh xáo trộn dùng chính các vector teacher của tập train, ghép mỗi vector
với một bài có đáp án khác. Chạy bằng lệnh sau.

```bash
.venv/bin/python -m alrn.latent.v7a_distill --residual --output runs/v7a-residual-pilot
```

### V7a · Kiểm tra teacher bằng cặp vết tính toán đúng và sai

```bash
.venv/bin/python -m alrn.latent.v7a_trace_probe --output runs/v7a-trace-probe
```

Runner chỉ giữ các cặp có cùng số token, vị trí `</think>` và đúng một token
khác ở kết quả cuối. Các phép đổi đáp án hai chiều cân bằng tần suất từng
token kết quả giữa vết đúng và vết sai. Hướng phân biệt ở từng tầng được học
từ tập train. Cổng chính ở tầng 16 yêu cầu accuracy ít nhất 70% và cận dưới
CI 95% trên 50% ở cả nhóm cặp mới và nhóm toán hạng mới.

Dùng `--wrap-only` để chỉ giữ các bài thực sự cần trừ mô-đun. Dùng
`--transfer-from <thư-mục-run>` để giữ nguyên hướng đã học và chấm mod 13.
Lượt transfer kế thừa lựa chọn `--wrap-only` từ manifest của lượt gốc.

Khi hướng tầng cuối vượt cổng transfer ở bài phải trừ mô-đun, có thể dùng
điểm teacher trên từng kết quả ứng viên làm nhãn mềm. Nhánh distill giữ
loss đáp án và thêm KL, với hai nhánh đối chứng chỉ nhãn đáp án và nhãn
mềm xáo trộn. Runner kiểm tra checksum của hướng teacher trước khi chạy.

```bash
.venv/bin/python -m alrn.latent.v7a_trace_distill \
  --source runs/v7a-trace-probe-wrap-01 \
  --transfer runs/v7a-trace-transfer-wrap-01 \
  --output runs/v7a-trace-distill-pilot
```

### V7a · Xếp hạng đáp án teacher theo từng đề

```bash
.venv/bin/python -m alrn.latent.v7a_trace_rank \
  --source runs/v7a-trace-probe-wrap-01 \
  --output runs/v7a-trace-rank
```

So hướng đóng băng từ phép thử trước, hướng trung bình fit lại trên dữ liệu
mới và một đầu xếp hạng tối ưu cross-entropy trên toàn bộ ứng viên của mỗi đề.
Runner chọn tầng và mức regularization trên mod 8/10, rồi khóa trước khi chấm
mod 11/13. Các toán hạng lớn hơn 10 được giữ ngoài tập fit. Báo cáo có top-1,
MRR và CI bootstrap ghép cặp theo đề.

Dùng `--text-control --source <run-xếp-hạng>` để chấm `b0` sinh tự do trên
chính các đề giữ riêng đã khóa, với trần 512 token sinh. Báo cáo ghi số bài
đóng thinking, số đáp án đọc được và so sánh ghép cặp với các đầu xếp hạng.

Nếu đối chứng text vượt cổng, truyền `--text-teacher <run-text-control>`
vào `v7a_trace_distill` để dùng phân phối 11 đáp án từ vết sinh tự do đã
kiểm chứng. Cả ba nhánh huấn luyện cùng tập hàng được teacher xác nhận và
căn chỉnh được ranh giới token.

### V7a · Giám sát tổng ở vòng đầu của slot

```bash
.venv/bin/python -m alrn.latent.v7a_process --output runs/v7a-process-pilot
```

So ba nhánh với cùng slot và lịch cập nhật: chỉ loss số dư, thêm loss tổng
ở vòng bổ sung thứ nhất, và thêm loss với nhãn tổng xáo trộn. Tất cả đọc số
dư ở vòng thứ hai. Một đầu đọc tuyến tính fit trên train chấm tổng ở cả ba
nhánh. Test mod 11 chỉ lấy bài cần trừ mô-đun và giữ riêng cặp toán hạng kể
cả khi đổi chỗ hoặc xuất hiện dưới mô-đun khác.

Bootstrap giữ từng cặp toán hạng không thứ tự làm một cụm, gộp cả hai hướng
đề và các seed trước khi lấy mẫu lại.

### V7a · Kiểm tra độ phủ giá trị tổng

```bash
.venv/bin/python -m alrn.latent.v7a_sum_coverage --output runs/v7a-sum-coverage-pilot
```

Phép so giữ bộ đề của pilot giám sát tổng. Hai tập train thêm cùng số bài,
cân bằng theo mô-đun và sự hiện diện của toán hạng 0. Một tập bổ sung các
mức tổng trước đây còn thiếu, tập kia chỉ bổ sung mức tổng đã có. Cả hai
được chạy với và không có loss tổng. Runner báo riêng kết quả trên các đề
mà mức tổng từng thiếu, với bootstrap theo cặp toán hạng không thứ tự.
