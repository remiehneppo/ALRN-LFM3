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

## Pilot v7a

[Roadmap v7](docs/v7-roadmap-plan.md) định nghĩa các cổng trước khi mở huấn luyện nén CoT. Pilot hiện tại ép một vị trí latent vào giữa prompt đã render với thinking bật và thẻ `</think>`. Dùng cùng lịch prefill/decode trong train và eval.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v7a --smoke --output runs/v7a-smoke
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v7a --output runs/v7a-seed42
```

Mỗi lệnh cần thư mục output mới. Pilot chạy một lượt và ghi checkpoint adapter sau khi huấn luyện từng nhánh. `manifest.json` ghi cấu hình và dấu vân tay dữ liệu, `report.json` ghi accuracy theo độ sâu, `paired.json` ghi chênh lệch ghép cặp theo ID và CI bootstrap cho một seed. Thời gian đo trên đường chấm đáp án cưỡng bức chỉ dùng để chẩn đoán. Với nhánh `b3`, adapter chỉ hoạt động ở vị trí feedback trong pilot này.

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
