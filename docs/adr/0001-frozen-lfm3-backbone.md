# Giữ backbone LFM3 đóng băng khi huấn luyện ALRN

Trong thí nghiệm chính, giữ nguyên toàn bộ trọng số của checkpoint LFM3 và chỉ tối ưu adapter. Điều kiện này cho phép đánh giá liệu một adapter nhỏ có tận dụng được các toán tử pretrained cho độ sâu lặp. Mở khóa các tầng gốc sẽ thay đổi giả thuyết và đòi hỏi một nhánh đối chứng riêng.
