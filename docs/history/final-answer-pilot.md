# ALRN–LFM3 pilot

Pilot so sánh LFM3 gốc (B0), adapter không lặp (B3) và adapter lặp MLP một lượt (ALRN). Cấu hình, revision LFM3 và revision GSM8K được khóa trong [pilot.toml](../../pilot.toml). Các lệnh dưới đây chạy từ thư mục dự án trên Linux với GPU CUDA hỗ trợ BF16.

## Môi trường

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match 'torch==2.11.0+cu128' -r requirements.txt
uv pip check
python -m unittest discover -s tests -v
```

Các kiểm thử mặc định dùng tokenizer và mã decoder đúng revision, với checkpoint nhỏ khởi tạo từ cấu hình LFM3. Dùng `ALRN_TEST_CUDA=1` để chạy fixture nhỏ với BF16 và đo một lượt sinh có cache trên CUDA. Dùng `ALRN_FULL_MODEL=1` để chạy các phép kiểm CUDA với checkpoint thật. Lần chạy đầu cần tải checkpoint khoảng 3,46 GB.

Mã và giao thức dùng [decoder LFM3 theo revision đã khóa](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/1da06bec6a819da10b54c67e5c90972b46d81871/modeling_lfm3.py), [Accelerate](https://huggingface.co/docs/accelerate/en/package_reference/accelerator) và [GSM8K theo revision đã khóa](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866).

## Chạy pilot

```sh
python -m alrn prepare-data
ALRN_FULL_MODEL=1 python -m unittest discover -s tests -v
python -m alrn train --smoke
python -m alrn train
python -m alrn evaluate
python -m alrn report
```

- `prepare-data` tạo JSONL, khóa hash từng split và ghi phân bố chiều dài prompt theo họ bài, độ sâu. Chuỗi loại phép toán được chia theo độ sâu của phần thực thi trước khi sinh toán hạng. Test cùng độ sâu dùng template riêng cho mỗi họ bài.
- `train --smoke` chạy một optimizer step cho hai adapter ở cùng giới hạn 256 token. Nếu CUDA hết bộ nhớ, cả hai thử lại ở 192 token. Smoke dùng mẫu train dài nhất vừa giới hạn và padding được mask đến chiều dài cần kiểm tra. Pilot dừng nếu không tìm được giới hạn chung.
- `train` chạy cả hai adapter cho ba seed. `--variant` và `--seed` cho phép hoàn thành từng lượt. Chạy lại lệnh để tiếp tục từ epoch đã lưu hoàn chỉnh gần nhất. Mỗi epoch ghi inference adapter và manifest, cùng optimizer, scheduler và RNG của Accelerate trong `resume/`. Chọn theo NLL trung bình mỗi câu trên toàn bộ validation, cùng quy tắc chọn epoch sớm hơn khi bằng nhau.
- `evaluate --calibrate` có thể chạy riêng trước khi train. Nó khóa short cap từ B0 trên validation. Một lần greedy với cap 512 cho biết số lượt kết thúc hợp lệ ở cả ba cap theo vị trí EOS. Một lượt hoàn thành khi sinh dấu đóng thinking và EOS. Bộ chấm yêu cầu nhãn pointer, đúng hai chữ số của state hoặc đáp án số GSM8K ở cuối sau thinking. GSM8K chấp nhận số nguyên, cách ngăn nghìn bằng dấu phẩy, lời dẫn đáp án, hoặc dạng đóng khung theo quy tắc trong mã.
- `evaluate` khóa toàn bộ checkpoint đã chọn, rồi đánh giá các chế độ trên từng split. Khi chạy lại, kết quả từng câu đã ghi trong SQLite được giữ lại. Từng nhóm hoàn chỉnh xuất JSONL có checksum. Đo thời gian tại batch 1, SDPA, BF16 và cache động, với CUDA đồng bộ hai đầu lúc gọi sinh. Nên dành GPU riêng cho phép đo thời gian để tránh tải nền thay đổi giữa các cấu hình.
- `report` so ba cấu hình theo chế độ, split, họ và độ sâu. Cổng suy luận dùng short cap trên test cùng độ sâu. Cổng hiệu quả dùng các split test gộp trong chế độ tự kết thúc. Bootstrap ghép cặp trên cùng câu, phân tầng theo họ và độ sâu sau khi lấy trung bình qua seed của từng adapter.

Kết quả mặc định nằm trong `runs/pilot/`. Các thư mục `data/`, `calibration/` và `round-one/` chứa manifest, adapter, dữ liệu kết quả và báo cáo. Để tạo một pilot mới, sao chép `pilot.toml` và thay `work_dir`, rồi truyền `--config` trước tên lệnh.

## Chạy bổ sung theo kết quả

Nếu báo cáo xác định CI còn giao ngưỡng cải thiện 3 điểm phần trăm mà pilot chưa qua cổng suy luận:

```sh
python -m alrn prepare-data --confirmation
python -m alrn evaluate --confirmation
python -m alrn report --confirmation
```

Nếu qua cổng suy luận và CI 95% của chênh lệch trên tập chuyển giao ở chế độ ngắn chưa có cận dưới dương:

```sh
python -m alrn prepare-data --round-two
python -m alrn train --round-two
python -m alrn evaluate --round-two
python -m alrn report --round-two
```

Vòng hai tạo tập train hỗn hợp với 1.000 mẫu GSM8K từ `main/train` đủ ngắn cho cả hai giới hạn train. Validation riêng bổ sung 200 mẫu khác từ nguồn đó. Đánh giá lại trên 200 câu GSM8K test đã khóa từ vòng một.
