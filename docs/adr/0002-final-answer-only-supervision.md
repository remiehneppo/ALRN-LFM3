# Huấn luyện pilot với target chỉ gồm đáp án cuối

> **Superseded** cho pilot latent-step theo [ADR 0006](0006-latent-step-and-rlvr.md). Quyết định gốc áp dụng cho pilot lịch sử.

Pilot dùng đáp án cuối đã xác minh và dấu kết thúc làm đích huấn luyện. Lựa chọn này giúp kiểm tra liệu lượt lặp có cải thiện độ chính xác khi ngân sách đầu ra ngắn. Khi có lời giải trung gian, lưu riêng để kiểm chứng và dùng cho thí nghiệm giám sát trung gian nếu cần.

Trong mẫu train, đặt một khối thinking trống trước đáp án và mask các token mở, đóng khối khỏi loss. Khi đánh giá với thinking bật, prompt kết thúc ở dấu mở khối. Mô hình tự sinh nội dung thinking và dấu đóng dưới cùng ngân sách cho mọi cấu hình. Khoảng cách giữa tiền tố train trống và tiền tố thinking tự sinh được kiểm tra bằng đánh giá sinh tự hồi quy. [Chat template LFM3](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/chat_template.jinja)
