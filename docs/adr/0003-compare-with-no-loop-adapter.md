# Đối chiếu adapter lặp với adapter không lặp

So LFM3 gốc, adapter không lặp và adapter có lặp trên cùng tập đánh giá, theo ba chỉ số chính là độ chính xác, tổng token đầu ra và thời gian hoàn thành từng câu. Hai adapter dùng cùng dữ liệu huấn luyện, ngân sách tham số tương đương và cùng giao thức đánh giá để quy kết chênh lệch cho lượt lặp. Mẫu sai hoặc bị cắt vẫn được tính vào số token và thời gian, đồng thời được chấm sai.

Chạy hai chế độ đánh giá. Chế độ ngân sách đầu ra ngắn kiểm tra độ chính xác khi giới hạn lượng suy luận viết ra. Chế độ tự kết thúc dùng cùng mức trần an toàn và cho phép so sánh độ chính xác, số token sinh thực tế và thời gian hoàn thành.

Adapter không lặp chạy MLP chuẩn một lần rồi điều chỉnh biểu diễn ở đầu ra MLP. Adapter lặp điều chỉnh đầu vào của lượt MLP bổ sung và trả biểu diễn ở cùng ranh giới tầng. Dùng cùng vị trí tầng, dữ liệu và ngân sách tham số tương đương cho hai nhánh.

Ở chế độ ngân sách đầu ra ngắn, lấy chênh lệch độ chính xác giữa hai adapter làm tiêu chí suy luận chính, với mục tiêu pilot là +3 điểm phần trăm và khoảng tin cậy ghép cặp theo câu. Ở chế độ tự kết thúc, đánh giá token đầu ra và thời gian hoàn thành tại mức độ chính xác tương đương. Khi độ chính xác và thời gian thay đổi theo hai hướng có lợi và bất lợi, báo rõ mức đánh đổi.

Dùng checkpoint post-trained `LiquidAI/LFM3-1.7B` và bật `enable_thinking=True` cho cả ba cấu hình đánh giá. Mọi cấu hình nhận cùng chat template và giao thức sinh tương ứng với từng chế độ đánh giá. Kiểm tra tính đúng đắn trước bằng no-cache và đối chiếu đầu ra có cache với no-cache. Đo thời gian hoàn thành bằng cache chuẩn LFM3 trên cùng GPU, dtype và batch size 1.
