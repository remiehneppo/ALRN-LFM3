# 0009 Kiến trúc State-Gated / Self-Stopping `ALRN-KVShare` (v5)

**Trạng thái** Triển khai trên mốc khóa `c5aad7e` (`runs/latent-pilot-v5/`).

## Cơ sở Thực nghiệm từ v3 và v4

1. **Ngoại suy test-time có thật nhưng phụ thuộc vào chọn đúng số vòng lặp $T$** (`runs/latent-pilot-v4/loop-scaling/report.json`):
   - Trên `ood_pointer`, đỉnh của `alrn_kvshare` nằm dọc đường chéo $T \approx \text{depth} - 1$: `pointer:2` tại `T=1` (`74.00%`), `pointer:3` tại `T=2` (`72.67%`), `pointer:4` tại `T=3` (`49.33%`), `pointer:5` tại `T=4` (`31.11%`), và `pointer:6` tăng đơn điệu tới `T=6` (`19.78%`, gấp ~3× `b3 = 6.89%`).
   - Khi ngoại suy vượt `max_extra_loops = 3` sang `T = 4, 5, 6`, khoảng cách `alrn_kvshare - identity_kvshare` trên `ood_pointer` nới rộng đều `+4.67% → +6.11% → +10.22%` (CI 95% `[+7.22%, +13.22%]`), chứng minh Q-only KVShare re-attention chống sụp khi lặp sâu.
2. **Nút thắt duy nhất là overshooting do cổng $\beta_t$ vô hướng cố định theo bước**:
   - Đặt cố định `T = 4` làm `state` 1-hop `pointer` tụt `97.8% → 4.7%` và `pointer:2` tụt `74.0% → 1.3%`.
   - Phép thử nhân quả CoT trên v4 seed 42 chứng minh cùng một checkpoint: ở `T=1` đạt `gsm_test = 92.0%`, `svamp = 94.0%`, `ood = 100.0%` (`+6.45%` so với `b0`, giảm `26.7%` thinking tokens), nhưng ép lên `T=3` làm tụt xuống `82.0% / 90.0% / 70.8%`.
   - Xác nhận 3 seed trên v3 (`744` rollout ghép cặp) khẳng định `alrn_kvshare (T=1)` thắng `b0` `+5.65%` (CI `[+2.82%, +8.60%]`), giảm `-25.2%` thinking tokens và tiết kiệm `-1.45s/bài` thời gian thực.

## Quyết định Kỹ thuật

1. **Cổng phụ thuộc trạng thái theo từng token (`gate_mode = "state_gated"`)**:
   - Giữ nguyên `max_extra_loops = 3` (tạo 3 `step_embeddings` được học), nhưng thay vector `beta[t]` bằng bias scalar 0D dùng chung mọi bước kết hợp phép chiếu tuyến tính `gate_proj: width -> 1` (init 0) trên trạng thái đã chuẩn hóa $\hat{x}_{i,t} = \text{RMSNorm}(s_{i,t} + e_{\min(t, 2)})$:
     $$\beta_{i,t} = \sigma\big(b_\beta + w_{\text{gate}}^\top \hat{x}_{i,t}\big) \in (0, 1).$$
   - Không nhân tích lũy sinh tồn qua các bước lặp để giữ độ nhạy cho ngoại suy `T = 4..6`, và giữ nguyên `past_key_values` đúng `1×`.
   - `.alpha` và `.beta` dùng `gate_lr = 2e-2`; `.gate_proj.weight` (đầu vào RMSNorm chuẩn $\approx \sqrt{2048}$) dùng `lr = 2e-4` cùng `body_params`.
   - Khi `gate_mode = "scalar"`, `Adapter` và `adapter_identity` giữ nguyên vẹn cấu trúc tensor v1–v4.
2. **Lịch huấn luyện Overshoot tất định (`train_loop_schedule = "overshoot"`, `train_max_loops = 4`)**:
   - Giữ nguyên bộ dữ liệu khóa `50% pointer + 50% state mod 11` (`data_seed = 7217`, `train_samples = 8192`) để so sánh 1-1 với v4.
   - 50% mẫu chạy ở số vòng khớp độ sâu (`need`), 50% còn lại chạy vượt ngưỡng ngẫu nhiên đều trong `[need + 1, 4]` nhằm ép trạng thái đích thành điểm bất động hút ($\beta \to 0$) thay vì đếm bước cố định.
3. **Neo bảo toàn + thưa hóa cổng trên văn bản tự nhiên (`anchor_kl_weight = 0.25`, `anchor_beta_weight = 0.05`)**:
   - Với `T = 4` trên đoạn WikiText `anchor_train`, cộng `0.25 * KL + 0.05 * mean(beta)` thông qua `collect_gate_traces(model, keep_grad=True)` (tạm tắt `gradient_checkpointing` chỉ trong forward ngắn `<= 256` token để bảo toàn gradient tới `gate_proj`).
4. **Đánh giá không oracle (`eval_default_loops = 4`)**:
   - Validation, OOD/Test/CoT mặc định đều chấm ở cùng một mức `T = 4` cố định cho cả 1-hop lẫn multi-hop, kèm ghi lại trace $\bar{\beta}(t)$ theo từng bước lặp.

## Tiêu chí Thành công (Giả thuyết H8)

Ở `T = 4` cố định (không oracle độ sâu):
1. Triệt tiêu overshooting: OOD `state` đạt `>= 85%` trên `pointer` (`>= 70%` tổng), `test pointer:2, 3` không sụp khi lặp sâu.
2. Bảo toàn CoT ngay ở `T = 4`: `alrn_kvshare (v5, T=4)` giữ `gsm_test >= 88%` và `ood >= 90%`.
3. Ngoại suy `ood_pointer`: `alrn_kvshare` vượt `b3` và `identity_kvshare` với CI 95% > 0 tại `T = 4..6`, đồng thời $\bar{\beta}_{\text{anchor}} \ll \bar{\beta}_{\text{task}}$.
