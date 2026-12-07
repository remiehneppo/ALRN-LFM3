# Tổng kết Thực nghiệm Dự án ALRN trên `LiquidAI/LFM3-1.7B` (`v2 → v6b`)

Tài liệu này tổng hợp toàn bộ chuỗi thiết kế, kiểm chứng nhân quả và các phát hiện khoa học từ dự án **Adaptive Looped Residual Network (`ALRN-KVShare`)** gắn lên backbone đóng băng `LiquidAI/LFM3-1.7B` (chỉ gắn adapter ở 4 tầng attention `[6, 8, 12, 16]`, giữ nguyên `past_key_values` đúng `1×`).

---

## 1. Kiến trúc Cốt lõi: `ALRN-KVShare` (`1×` KV Cache)

```mermaid
flowchart TD
    X["hidden_states (residual)"] --> P1["Pass 1 Attention (1x KV cache update)"]
    P1 --> U["u = attn_out + residual"]
    U --> M1["z = mlp_branch(u)"]
    M1 --> R["LoopRouter tại tầng 6 (v6/v6b): dự đoán k từ z6.detach()"]
    M1 --> L["Vòng lặp t = 0 .. T-1 (hoặc t < k)"]
    L --> N["x_t = RMSNorm(state + step_emb[min(t, 2)])"]
    N --> AD["delta = up(silu(down(x_t)))"]
    AD --> V["v = (1 - alpha_t)*residual + alpha_t*state + delta"]
    V --> P2["Pass 2 Q-only KVShare Attention (tái sử dụng Pass-1 K, V) -> mlp_branch"]
    P2 --> B["state = state + beta * (candidate - state)"]
    B --> L
    L --> OUT["Đầu ra state"]
```

---

## 2. Dòng Thời Gian & Kết Quả Chi Tiết Từng Phiên Bản

### v2 — Thử nghiệm MLP sơ khai (chẩn đoán gốc rễ)
- **Thiết lập**: `ALRN-MLP` ở 1 vòng lặp cố định, khởi tạo `beta_logit = -3.5` không tách LR, tác vụ số học `mod 97`, 1 template train cố định.
- **Phát hiện**: `beta` bị kẹt ở `0.0296–0.0298`; recurrence chỉ dùng MLP không nhìn lại được prompt nên không giải được multi-hop không CoT; `mod 97` vượt ngưỡng năng lực latent (`~1.5%`); template đơn gây overfitting vị trí `{start}`; verifier GSM8K loại sai đơn vị/ký hiệu.

### v3 — `ALRN-KVShare` vs `ALRN-MLP` (`T = 1`, `[6, 8, 12, 16]`)
- **Nâng cấp**: Cơ chế Q-only re-attention dùng chung K/V (`1×` KV cache), tách `gate_lr = 2e-2` (`wd = 0.0`), chọn 4 tầng qua `scan-layers` (`[6, 8, 12, 16]`), dữ liệu `mod 11` + 4 template train cân bằng + 2 template eval held-out, giám sát thêm `multi_prompt` và `<eos>`.
- **Kết quả định lượng** ([v3 solver-gate.json](file:///home/tieubaoca/AI/Loop_LFM1.7B/runs/latent-pilot-v3/solver-gate.json), [v3 3-seed cot-eval](file:///home/tieubaoca/AI/Loop_LFM1.7B/runs/latent-pilot-v3/cot-eval/report-3seed.json)):
  - **Xác nhận H6 (`ALRN-KVShare > ALRN-MLP` trên cùng 4 tầng)**: OOD `state` **`+6.11%`** (CI `[+4.56%, +7.72%]`), OOD `answer` **`+2.00%`** (CI `[+0.61%, +3.33%]`), knockout giảm **`-12.89%`** (so với `-6.89%` của `ALRN-MLP`).
  - **Lệch bảo toàn ở `b3` (không gate, không KL anchor)**: `b3` đạt `88.33%` OOD `state` nhưng sụp trên sinh tự do (`gsm_free = 36.1%`, `ood_free = 19.4%`), trong khi `alrn_kvshare` giữ **`91.7%`** GSM8K và **`97.2%`** OOD free-gen.
  - **Xác nhận CoT trên đủ 3 seed (`42, 123, 2026`, `744` rollout ghép cặp so với `b0`)**:
    - Tổng `all` (`n=744`): accuracy **`+5.65%`** (CI `[+2.82%, +8.60%]`, `W/L = 53/11`, 3/3 seed dương), giảm **`-25.2%`** median thinking tokens (`241.5` vs `323.0`), tiết kiệm thực tế **`-1.45s/bài`** (CI `[-2.12s, -0.83s]`).
    - `gsm_test` (`n=300`): **`+1.67%`** (CI `[-1.67%, +5.33%]`), giảm `-22.5%` thinking tokens (`290` vs `374`).
    - `svamp` (`n=300`): **`+1.00%`** (CI `[-1.67%, +4.33%]`), giảm `-41.2%` thinking tokens (`107` vs `182`).
    - `ood` (`n=144`): **`+23.61%`** (CI `[+12.50%, +34.72%]`), giảm `-60.5%` thinking tokens (`490` vs `1242`), nhanh hơn `-8.25s/bài`.
  - **GRPO exploratory probe**: trên 32 mẫu GSM8K `grpo_probe`, `alrn_kvshare` giải đúng `25/32` mẫu `4/4` (`88.3%` tổng, `0` invalid, chỉ còn `5/32` mixed groups) — chứng tỏ GSM8K quá dễ so với `LFM3-1.7B` để GRPO có ích trên tập probe này.

### v4 — Multi-Step `ALRN-KVShare` (`max_extra_loops = 3`) + KL Retention Anchor (`0.25`)
- **Nâng cấp**: Vector gate `alpha[t]`, `beta[t]` + `step_embeddings` (init 0, shape `(3, d)`), train theo lịch khớp độ sâu (`T=1` cho `state_prompt`, `min(3, depth - 1)` cho `multi_prompt`), cộng WikiText KL anchor `0.25` và lọc tuyển chọn `anchor_nll_ratio <= 1.05`.
- **Kết quả định lượng** ([v4 loop-scaling](file:///home/tieubaoca/AI/Loop_LFM1.7B/runs/latent-pilot-v4/loop-scaling/report.json), [v4 cot-eval T=1](file:///home/tieubaoca/AI/Loop_LFM1.7B/runs/latent-pilot-v4/cot-eval-t1/report.json), [v4 cot-eval T=3](file:///home/tieubaoca/AI/Loop_LFM1.7B/runs/latent-pilot-v4/cot-eval-t3/report.json)):
  - **KL Anchor chữa xong quên thảm họa ở `b3`**: `b3` `gsm_free` hồi từ `36.1%` (v3) lên **`91.7%`** (v4), `anchor_nll_ratio = 1.003–1.005`.
  - **Sóng chéo hoàn hảo & ngoại suy test-time thật (`T = 0..6`, 3 seed)**:
    - `pointer:2` đỉnh `T=1`: **`74.00%`** → `T=4`: `1.33%`
    - `pointer:3` đỉnh `T=2`: **`72.67%`** → `T=4`: `19.33%`
    - `pointer:4` đỉnh `T=3`: **`49.33%`** (vượt `b3 = 44.67%`)
    - `pointer:5` (OOD) đỉnh `T=4`: **`31.11%`** (vs `b3 = 13.11%`, `identity_kvshare = 26.00%`)
    - `pointer:6` (OOD) tăng đơn điệu tới `T=6`: **`0.00% → 0.22% → 5.56% → 15.33% → 18.22% → 19.78%`** (gần 3× `b3 = 6.89%` và gần 2× `identity_kvshare = 10.44%`).
    - Bootstrap trên `ood_pointer` (`300` mẫu × 3 seed): **`alrn_kvshare(T=4) - b3 = +13.22%`** (CI `[+9.56%, +16.89%]`); **`alrn_kvshare(T=6) - identity_kvshare(T=6) = +10.22%`** (CI `[+7.22%, +13.22%]`).
    - `state` (1-hop `pointer`) giảm đều `97.5% (T=1) → 69.3% (T=2) → 15.0% (T=3) → 4.9% (T=4)`, xác nhận mỗi vòng lặp KVShare đẩy con trỏ tiến đúng 1 hop.
  - **Kiểm chứng nhân quả CoT (`seed 42`, `124` bài)**:
    - Cùng checkpoint v4: đặt `T=1` đạt **`gsm_test = 92.0%`**, **`svamp = 94.0%`**, **`ood = 100.0%`** (`+6.45%` vs `b0`, giảm `-26.7%` thinking tokens, nhanh hơn `-1.22s/bài`), nhưng ép `T=3` tụt ngay xuống `82.0% / 90.0% / 70.8%`.

### v5 — State-Gated / Self-Stopping `ALRN-KVShare` (`T = 4` cố định, không oracle)
- **Nâng cấp**: Bias scalar 0D dùng chung + `gate_proj: width -> 1` (init 0) tính $\beta_{i,t} = \sigma(b_\beta + w_{\text{gate}}^\top \hat{x}_{i,t})$, lịch overshoot `T ∈ [need, 4]`, phạt `anchor_beta_weight = 0.05` trên WikiText ở `T=4`.
- **Kết quả định lượng** ([v5 solver-gate.json](file:///home/tieubaoca/AI/Loop_LFM1.7B/runs/latent-pilot-v5/solver-gate.json), [v5 loop-scaling](file:///home/tieubaoca/AI/Loop_LFM1.7B/runs/latent-pilot-v5/loop-scaling/report.json), [v5 cot-eval T=4](file:///home/tieubaoca/AI/Loop_LFM1.7B/runs/latent-pilot-v5/cot-eval-t4/report.json)):
  - **Triệt tiêu hoàn toàn overshooting**: `ood state` giữ phẳng **`86.33%` (`T=4`) → `85.39%` (`T=6`)** (`pointer:5/6 = 96.7% / 95.3%`), `test multi` ở `T=4` đạt **`49.89%`** (`p2=90.0%, p3=80.0%, p4=50.7%`).
  - `gate_proj` học phân biệt tự nhiên (`anchor_beta = 0.044`) với bài toán suy luận (`task_beta = 0.12–0.23`).
  - **2 đánh đổi quan trọng**:
    1. Trộn overshoot CE làm mô hình chuyển sang phép tinh chỉnh co rút thay vì nhảy rời rạc: `pointer:5–6` giảm còn `19.78% / 9.33%` (vẫn thắng `b3 +2.89%` và `identity +3.89%` tại `T=6`, CI > 0).
    2. WikiText-only anchor không khóa token `<think>` (seed 42 & 123 bị `invalid_thinking` ở `T=4`, chỉ seed 2026 sạch `90% / 92% / 95.8%`); ngoài ra soft gating không bỏ qua compute GPU nên CoT ở `T=4` chậm hơn `b0` `+1.19s/bài`.

### v6 & v6b — Discrete-Hop + Hard-Halting Layer-6 Router + Dual KL Anchor
- **Nâng cấp**: Tách hoàn toàn toán tử nhảy rời rạc kiểu v4 (`matched`) khỏi bộ định tuyến 3 đầu `LoopRouter` tại tầng 6 (`z_6.detach()` stop-grad), Dual KL Anchor (50% WikiText `T=0` + 50% GSM8K `<think>` `T=1`), hard early-exit `T=0` khi skip. Ở bản `v6b` ([router_eval.py](file:///home/tieubaoca/AI/Loop_LFM1.7B/alrn/latent/router_eval.py)), sửa 2 lỗi kỹ thuật của router trên đúng checkpoint v6 đã train (gỡ `target_extra=0` khỏi CoT và định tuyến cấp chuỗi đồng nhất khi prefill).
- **Kết quả định lượng** ([v6 loop-scaling](file:///home/tieubaoca/AI/Loop_LFM1.7B/runs/latent-pilot-v6/loop-scaling/report.json), [v6 cot-eval](file:///home/tieubaoca/AI/Loop_LFM1.7B/runs/latent-pilot-v6/cot-eval/report.json), [v6b report](file:///home/tieubaoca/AI/Loop_LFM1.7B/runs/latent-pilot-v6/router-v6b/report.json)):
  - **Dual KL Anchor xóa sạch `invalid_thinking` về `0` qua cả 3 seed** (`372/372` rollout CoT sạch `invalid_thinking`, đạt `88.7% / 93.3% / 93.0%`).
  - **`stop_grad` bảo toàn ngoại suy rời rạc ở fixed-`T`**: `pointer:5 = 25.33%`, `pointer:6 = 13.56%`; trên `ood_pointer` (`T=4`), `alrn_kvshare - b3 = +9.11%` (CI `[+5.56%, +12.56%]`), `alrn_kvshare - identity = +4.11%` (`+5.11%` ở `T=6`).
  - **`v6b` định tuyến ngữ cảnh & 1-hop chính xác tuyệt đối**: WikiText `100.0%` (`7,942/7,942`) chọn `T=0`, CoT `99.93%` (`2,941/2,943`) chọn `T=1`, `ood_state` `100.0%` (`600/600`) chọn `T=1` (khôi phục hoàn toàn `ood state = 66.33%`, `test state = 75.56%`, và đẩy `test multi` từ `10.89% → 27.22%`).
  - **Giới hạn đã được chứng minh của prefill-only linear depth routing**: `ood_pointer_d6` bị `74/150` mẫu (~1 trong 2 template held-out OOD) rớt về `T=1`, khiến `ood pointer` auto-routed chỉ đạt `11.11% / 2.44%`.

---

## 3. Tổng Hợp Các Phát Hiện Khoa Học Chính

| Khám phá | Bằng chứng chính |
|---|---|
| **Q-only KVShare là cơ chế thật** | Vượt `ALRN-MLP` (`+6.11%` state) ở v3; vượt `identity_kvshare` trên `ood_pointer` ở v4 (`+10.22%` `T=6`), v5 (`+3.89%` `T=6`) và v6 (`+5.11%` `T=6`) với CI 95% > 0. |
| **Lặp latent giải tốt suy luận con trỏ, không giải được số học `mod 11` không CoT** | `pointer:5–6` tạo sóng chéo rõ và đạt tới `31.1% / 19.8%` (v4), còn `state:5–6` (`mod 11`) đứng phẳng ở mức ngẫu nhiên `~7–11%` xuyên suốt v3–v6. |
| **Cần Dual KL Anchor (WikiText + `<think>`) cho Looped Adapter** | WikiText-only KL chữa `b3` (`36% → 92%`) nhưng vẫn hở lỗ hổng `invalid_thinking` ở 2/3 seed của v5; thêm CoT `<think>` KL đưa `invalid_thinking → 0` qua cả 3 seed. |
| **Trade-off `Discrete-Hop` (v4) vs `Contractive Fixed-Point` (v5)** | Trộn overshoot training bảo vệ 1-hop (`86.3%` tới `T=6`) nhưng làm giảm gần một nửa đỉnh ngoại suy OOD (`31.1% → 19.8%`). |
| **Giới hạn định tuyến độ sâu từ `z_6` trước khi lặp** | Phân loại chế độ (`Wiki=0`, `CoT=1`, `1-hop=1`) đạt `~100%`, nhưng hồi quy số hop OOD (`5, 6`) từ hidden state prefill bị lệch khi sang template chưa từng thấy. |

---

## 4. Hướng Mở cho Giai Đoạn Tiếp Theo

1. **Adaptive Per-Hop Halting không làm cùn toán tử nhảy**: huấn luyện trước toán tử nhảy rời rạc như v4/v6, sau đó dùng RL/GRPO hoặc đầu dừng lặp tuần tự đọc trạng thái sau **từng hop** $s_t$ (không backprop vào trọng số bước nhảy `up`/`down`).
2. **RL / Compression trên benchmark khó hơn GSM8K**: dùng tập bài toán mà model gốc chỉ giải đúng `40–70%` (như MATH, GSM-Hard, hoặc OOD multi-hop) để tạo đủ mixed groups cho GRPO.

---

## 5. Mốc Git & Tài Liệu Tham Chiếu

- **ADR thiết kế**: [0007](file:///home/tieubaoca/AI/Loop_LFM1.7B/docs/adr/0007-v3-kvshare-gate-and-data.md), [0008](file:///home/tieubaoca/AI/Loop_LFM1.7B/docs/adr/0008-v4-multistep-kvshare-and-kl-anchor.md), [0009](file:///home/tieubaoca/AI/Loop_LFM1.7B/docs/adr/0009-v5-state-gated-self-stopping-kvshare.md), [0010](file:///home/tieubaoca/AI/Loop_LFM1.7B/docs/adr/0010-v6-decoupled-hard-router-kvshare.md).
- **Cấu hình**: [latent-pilot-v3.toml](file:///home/tieubaoca/AI/Loop_LFM1.7B/latent-pilot-v3.toml), [latent-pilot-v4.toml](file:///home/tieubaoca/AI/Loop_LFM1.7B/latent-pilot-v4.toml), [latent-pilot-v5.toml](file:///home/tieubaoca/AI/Loop_LFM1.7B/latent-pilot-v5.toml), [latent-pilot-v6.toml](file:///home/tieubaoca/AI/Loop_LFM1.7B/latent-pilot-v6.toml).
