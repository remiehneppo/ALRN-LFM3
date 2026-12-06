# 0006 Học trạng thái bước bị ẩn và kiểm chứng GRPO

**Trạng thái** Giao thức hiện hành dùng `runs/latent-pilot-v2/`.

Pilot kiểm tra đóng góp của lượt MLP thứ hai trên backbone LFM3-1.7B đóng băng. B3, ALRN và identity dùng cùng luồng mẫu theo seed. Identity giữ vị trí adapter và gate của ALRN trong khi thay lượt MLP thứ hai bằng phép đồng nhất ngay từ lúc train. Solver giám sát trạng thái sau bước bị ẩn và đáp án cuối bằng hai truy vấn. Dữ liệu tổng hợp được tái tạo online với template, họ đồ thị, chuỗi toán tử và split đã khóa. Đánh giá ghép cặp cùng câu, gồm câu có trạng thái trước đó, câu chỉ có trạng thái ban đầu và knockout trên cùng checkpoint ALRN.

Chỉ sau khi qua cả hai cổng OOD mới thử distillation từ teacher có thêm một bước số học kiểm chứng được. Dùng KL trên đích căn token, CE và neo về backbone. GRPO thưởng đáp án kiểm chứng được và phạt nhẹ độ dài thinking. Hai nhánh dùng cùng reference, thứ tự prompt và verifier. Probe và train dùng cùng sampler. Cổng cuối kiểm tra cả checkpoint được chọn và cặp checkpoint cùng số bước sau khi áp dụng phạt.

Quyết định này thay thế [0002](0002-final-answer-only-supervision.md) và [0004](0004-synthetic-first-training-data.md) cho pilot mới. Thiết kế backbone, đối chứng và vị trí tầng từ [0001](0001-frozen-lfm3-backbone.md), [0003](0003-compare-with-no-loop-adapter.md) và [0005](0005-fixed-mlp-recurrence-pilot.md) tiếp tục áp dụng. Giao thức chạy và báo cáo đặt tại [README](../../README.md). Hiệu quả accuracy và độ dài cần được kiểm chứng bằng cổng thực nghiệm.
