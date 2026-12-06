# ALRN trên LFM3

Nghiên cứu dùng các lượt lặp theo chiều sâu để cải thiện hiệu quả suy luận của LFM3.

## Thuật ngữ

**Backbone đóng băng**  
Checkpoint LFM3 gốc có toàn bộ trọng số được giữ cố định trong thí nghiệm huấn luyện adapter.

**Target chỉ gồm đáp án cuối**  
Đích huấn luyện chỉ chứa kết quả cần trả về và dấu kết thúc. Các bước trung gian có thể được lưu riêng để kiểm chứng.

**Token đầu ra**  
Tổng số token mô hình sinh để hoàn thành một câu, gồm token suy luận dạng văn bản và token đáp án.

**Thời gian hoàn thành câu**  
Thời gian từ lúc gửi prompt đến lúc nhận xong đầu ra của mô hình hoặc chạm giới hạn đánh giá.

**Tập kiểm tra chuyển giao**  
Tập bài toán diễn đạt tự nhiên được giữ riêng để đo liệu lợi ích học từ dữ liệu tổng hợp có xuất hiện trên câu hỏi tự nhiên hay không.

**Lượt lặp bổ sung**  
Một lần áp dụng lại toán tử đã chạy trong đường truyền chuẩn, ở cùng vị trí tầng.

**Step-skipping**  
Teacher thấy một bước suy luận kiểm chứng được. Student nhận tiền tố trước bước đó và học dự đoán đích ngắn giống teacher trên các token đã căn.

**Knockout**  
Can thiệp khi đánh giá trên cùng checkpoint. Chế độ identity thay lượt MLP thứ hai bằng đầu vào đã điều chỉnh `v`. Chế độ bỏ nhánh đưa hệ số sau sigmoid về 0.

**RLVR**  
Học tăng cường với reward kiểm chứng được. Trong pilot, bộ chấm xác minh đáp án và EOS trước khi áp dụng phạt độ dài thinking.
