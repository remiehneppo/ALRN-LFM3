# 0010 Kiến trúc Tách Rời: Discrete-Hop `ALRN-KVShare` + Hard-Halting Layer-6 Router (v6)

**Trạng thái** Triển khai trên mốc khóa `d975216` (`runs/latent-pilot-v6/`).

## Cơ sở Thực nghiệm từ v4, v5 & Thăm dò Khả năng Tách Biến

1. **Trade-off của v5 (`state_gated` + overshoot training)**:
   - v5 triệt tiêu hoàn toàn overshooting (`ood state = 86.3%` phẳng tới `T=6`, `test multi = 49.9%`), nhưng ép cùng một toán tử nhảy học thêm tính co rút đã làm biên ngoại suy `pointer:5–6` giảm từ `31.1% / 19.8%` (v4) xuống `19.8% / 9.3%` (v5).
   - Đồng thời, soft gating (`beta ≈ 0.044` trên WikiText) vẫn tiêu tốn đủ 4 Pass-2 mỗi token khi chạy `T=4`, khiến CoT ở v5 chậm hơn `b0` `+1.19s/bài` dù số token giảm `-27.7%`.
   - Việc `anchor_train` chỉ chứa WikiText thô (không có token `<think>`) gây lỗi `invalid_thinking` (dừng sớm ở 2 token) trên seed `42` và `123` của v5.
2. **Loại trừ confidence-based early exit**: Phép đo trực tiếp trên v4 cho thấy ở `pointer:4` tại `T=1`, độ chính xác là `0.0%` nhưng `vocab_maxp = 0.902` (`entropy = 0.257`) vì mô hình rất tự tin vào nút trung gian 1-hop.
3. **Thăm dò `Decoupled 3-Head Layer-6 Hard Router` trên `LFM3-1.7B`**:
   - Chỉ train từ `z_6.detach()` trên `depth ∈ {2, 3, 4}` + WikiText + GSM8K `<think>` (`grpo_train`): đạt `60/60 = 100%` chọn `T=0` trên WikiText validation, `60/60 = 100%` chọn `T=1` trên GSM8K `<think>`, `79/80 = 98.75%` chọn `T=1` trên `ood_state`, và ngoại suy tuyến tính `extra_head` sang OOD `depth 5` (`T ≈ 3..4`) và `depth 6` (`T ≈ 4..5`).

## Quyết định Kỹ thuật

1. **Bảo toàn toán tử nhảy 1-hop rời rạc của v4**:
   - Dùng `gate_mode = "scalar"`, `max_extra_loops = 3`, lịch train `"matched"` (`1` cho `state_prompt`, `min(3, depth - 1)` cho `multi_prompt`), giữ nguyên lực đẩy bước nhảy sắc nét.
2. **Router Hard-Halting tách gradient ở tầng đầu tiên (`router_mode = "layer6_hard"`)**:
   - `LoopRouter` tại tầng 6 nhận `z_6.detach()` (zero gradient về backbone và adapter) dự đoán $k_i = \text{clip}(\text{round}(\mathbb{I}[r_i \ge 0](1 + \mathbb{I}[m_i \ge 0]\max(0, e_i))), 0, 6)$ dùng chung cho cả 4 tầng `[6, 8, 12, 16]`.
   - Khi sinh `seq_len = 1`, nếu $k = 0$ trả về `z` ngay lập tức (bỏ qua hoàn toàn Pass 2); nếu $k = 1$ chỉ chạy đúng 1 vòng. Khi prefill theo batch, đóng băng từng vị trí bằng `torch.where(t < k_i, next_state, state)` giữ nguyên `1×` KV cache và tương đương tuyệt đối prefill/decode.
3. **Dual KL Retention Anchor (WikiText + CoT `<think>` từ `grpo_train`)**:
   - Luân phiên 50/50 giữa `anchor_train` (WikiText, mục tiêu router $T=0$) và `grpo_train` định dạng `<think>reasoning</think>\nanswer<eos>` (mục tiêu router $T=1$ cho vùng sinh CoT) ở `anchor_loops = 1` với `anchor_kl_weight = 0.25`.

## Tiêu chí Thành công (Giả thuyết H9 — Auto-Routed, Không Oracle)

Ở chế độ tự định tuyến (`use_router = True`):
1. Bảo toàn sức ngoại suy v4: `ood_pointer` `alrn_kvshare` thắng `b3` và `identity_kvshare` (CI 95% > 0, `pointer:5 >= 25%`, `pointer:6 >= 12%`), `ood state` trên `pointer >= 90%`.
2. Không còn `invalid_thinking` ở cả 3 seed `42, 123, 2026` (`gsm_free >= 85%` qua 3 seed).
3. Tiết kiệm thời gian thực (wall-clock) trên CoT tự do nhờ định tuyến `T=1` + bỏ qua compute thừa trên văn bản thường.
