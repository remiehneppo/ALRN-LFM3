# 0008 Kết hợp Track A (đánh giá CoT & GRPO trên v3) và Track B (v4 multi-step KVShare + KL anchor)

**Trạng thái** Triển khai song song hai nhánh từ bằng chứng thực nghiệm của `runs/latent-pilot-v3/`:
- **Track A** dùng các checkpoint v3 đã train xong trong `runs/latent-pilot-v3/solver/` để đánh giá mở rộng chế độ CoT (`eval-cot` trên 100 GSM8K, 100 SVAMP, 48 OOD) và thử nghiệm GRPO (`--exploratory-variant`) trong thư mục cô lập `runs/latent-pilot-v3/grpo-exploratory/`.
- **Track B** thiết kế giao thức v4 (`latent-pilot-v4.toml`, `runs/latent-pilot-v4/`) để kiểm chứng thuần suy luận ẩn nhiều bước không CoT.

## Cơ sở từ kết quả v3

1. **H6 được xác nhận trên cùng 4 tầng `[6, 8, 12, 16]`**: `alrn_kvshare` thắng `alrn_mlp` `+6.11%` (CI `[+4.56%, +7.72%]`) trên OOD `state` và `+2.00%` (CI `[+0.61%, +3.33%]`) trên OOD `answer`.
2. **Mất cân bằng bảo toàn ở `b3`**: Khi bỏ gate $\beta$ và không có neo KL, `b3` đạt 88.3% OOD constrained nhưng sụp hoàn toàn ở sinh tự do (`gsm_free = 36.1%`, `ood_free = 19.4%`), trong khi `alrn_kvshare` đạt `91.7%` GSM8K và `97.2%` OOD free-gen.
3. **Giới hạn độ sâu mạch cố định (`extra_loops = 1`)**: Cả `b3` và `alrn_kvshare` đều giảm dốc theo độ sâu khi không có CoT (`75% -> 49% -> 21% -> 10% -> 7%`), không ngoại suy được sang độ sâu 5–6 với 1 lượt lặp cố định.

## Quyết định kỹ thuật

1. **Tương thích checkpoint v3 & truy vết drift**: Giữ cấu trúc scalar `alpha`/`beta` khi `max_extra_loops == 1` để nạp lại toàn bộ `adapter.safetensors` của v3 đúng SHA-256; hàm `load_verified_selection(..., allow_source_drift=True)` vẫn kiểm tra chặt `config_sha256`, `manifest_sha256`, `seed`, `environment`, `complete.json` và `weights_sha256` đồng thời ghi cả hash mã nguồn lúc train và hiện tại vào báo cáo Track A.
2. **Multi-step `ALRN-KVShare` + Thinking Step Encoding (v4)**: Khi `max_extra_loops = 3`, thêm `step_embeddings` (`zeros` init, shape `(3, hidden_size)`) và vector gate `alpha`, `beta` theo từng bước lặp $t \in \{0, 1, 2\}$, giữ KV cache đúng $1\times$ qua toàn bộ các bước lặp. Train theo lịch khớp độ sâu (`1` bước cho `state_prompt`, `min(3, depth - 1)` bước cho `multi_prompt`), và quét `eval_loop_counts = [1, 2, 3, 4]` khi đánh giá OOD (bước 4 dùng lại tham số bước cuối để kiểm tra ngoại suy test-time).
3. **KL Retention Anchor ngay trong Pha 1 (v4)**: Cộng `anchor_kl_weight = 0.25` trên 1 tài liệu WikiText mỗi optimizer step cho mọi biến thể (`b3`, `identity_kvshare`, `alrn_kvshare`) và lọc tuyển chọn checkpoint theo ngưỡng `anchor_nll_max_ratio = 1.05` so với `b0`, buộc các nhánh đứng trên cùng biên bảo toàn.
