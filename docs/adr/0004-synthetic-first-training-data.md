# Dùng dữ liệu tổng hợp trước khi trộn bài toán tự nhiên

> **Superseded** cho pilot latent-step theo [ADR 0006](0006-latent-step-and-rlvr.md). Quyết định gốc áp dụng cho pilot lịch sử.

Vòng đầu huấn luyện trên pointer chasing và state tracking tổng hợp để có thể thay đổi số bước suy luận trong khi giữ đáp án ngắn. Dùng tập bài tự nhiên giữ riêng để đo chuyển giao. Nếu adapter lặp có lợi trên bài tổng hợp nhưng lợi ích chưa chuyển sang bài tự nhiên, vòng hai trộn thêm bài tự nhiên vào tập train và giữ riêng tập đánh giá tự nhiên.

Huấn luyện ở độ sâu 2, 4 và 6 bước. Dùng một tập kiểm tra cùng độ sâu với mẫu diễn đạt và tổ hợp phép toán mới, và một tập riêng ở 8 bước để đo ngoại suy. Giữ các dải độ dài prompt tương đương giữa các nhóm độ sâu để giảm tác động của độ dài đề lên kết quả.

Bắt đầu với khoảng 2.000 mẫu train tổng hợp, chia tương đối đều theo họ bài và độ sâu. Khóa các tập đánh giá trước khi thử cấu hình. Nếu chênh lệch độ chính xác còn khó phân biệt với nhiễu, tăng số mẫu đánh giá trước khi kết luận.
