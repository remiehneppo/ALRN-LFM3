# Thử một lượt lặp MLP cố định trong pilot

Pilot đầu tiên chạy lại MLP đúng một lượt bổ sung theo lịch cố định. Bottleneck adapter và hai gate trộn đầu vào và đầu ra được huấn luyện cùng nhau trên backbone đóng băng. Hoãn mã hóa bước lặp cho đến khi có nhiều lượt bổ sung.

MLP-only cho phép thử tinh chỉnh biểu diễn theo chiều sâu mà không phát sinh lượt ghi KV hoặc trạng thái convolution ở mixer của tầng đó. Nếu cần kiểm tra lợi ích từ việc trộn lại thông tin giữa các token, dùng lặp cả tầng làm thí nghiệm tiếp theo.

Cố định các chỉ số tầng zero-based 6, 9, 12 và 17 cho cả hai adapter. Các mixer tương ứng là global attention, gated short convolution, sliding-window attention và gated short convolution. Mixer chạy đúng một lượt ở mỗi tầng. [Cấu hình LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/config.json)

Hai nhánh adapter bắt đầu với bottleneck rank 16. Tính cross-entropy trên token đáp án và token kết thúc. Giám sát trạng thái trung gian là thí nghiệm riêng nếu kết quả với đáp án cuối cho thấy cần thêm tín hiệu trên bài nhiều bước.
