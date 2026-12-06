# Đề xuất nghiên cứu: Adaptive Layer-wise Recurrent Networks (ALRN)

> **Trạng thái thực nghiệm.** [ADR 0006](adr/0006-latent-step-and-rlvr.md) chọn giám sát bước bị ẩn trên dữ liệu online, rồi thử distillation và GRPO nếu qua các cổng. Các kiến trúc và lợi ích đề xuất bên dưới là giả thuyết. [Pilot giám sát đáp án cuối](history/final-answer-pilot.md) là thí nghiệm lịch sử. Các số đo và trạng thái của pilot mới xem tại [README](../README.md) và báo cáo trong `runs/latent-pilot/`.

## Tối ưu hóa khả năng suy luận của mô hình ngôn ngữ Tri-Hybrid bằng vòng lặp thích nghi tại từng layer

- **Mô hình thực nghiệm:** `LiquidAI/LFM3-1.7B` (và đối chứng `LiquidAI/LFM3-1.7B-Base`)
- **Mô hình & công trình tham chiếu chính:** `sliderforthewin/Looped-Qwen3.8-27B`, `Thinking Machines Lab / Inkling 2 Mini`, `OpenSenseNova / SenseNova-Loop-9B`, `ByteDance / Ouro-1.4B`
- **Hướng nghiên cứu:** Adaptive Computation, Latent Reasoning, Recurrent Depth, Parameter-Efficient Retrofitting, Tri-Hybrid Architectures
- **Trạng thái:** Đề xuất nghiên cứu và thiết kế thực nghiệm hoàn chỉnh (**Research Proposal – v0.2**, cập nhật tháng 12/2026). Lộ trình thích nghi bên dưới là đề xuất. Pilot MLP hai pha và bằng chứng thực nghiệm được theo dõi theo [ADR 0006](adr/0006-latent-step-and-rlvr.md).

## 1. Abstract — Tóm tắt nghiên cứu

Nghiên cứu đề xuất kiến trúc **Adaptive Layer-wise Recurrent Networks (ALRN)** — một phương pháp retrofit độ sâu tính toán lặp thích nghi trực tiếp lên từng layer của một mô hình ngôn ngữ pretrained đã đóng băng trọng số, thay vì lặp lại cả một khối nhiều layer cố định như phần lớn các mô hình Looped Transformer hiện nay.

Giả thuyết trung tâm là sự sai lệch phân phối biểu diễn (representation distribution shift) giữa đầu vào và đầu ra của một layer đơn lẻ thường nhỏ hơn so với giữa hai đầu của một khối nhiều layer. Do đó, việc tái sử dụng từng layer thông qua một **Recurrence Adapter** cục bộ có mã hóa bước lặp (**Thinking Step Encoding**), cơ chế bảo toàn điểm neo khởi tạo gần-0 (**Near-Zero Gated Anchor Recurrence**) và một **Adaptive Router** có thể giúp mô hình phân bổ compute vào đúng những layer và bài toán cần suy luận sâu mà không làm sụp đổ biểu diễn gốc.

Nghiên cứu chọn [LiquidAI/LFM3-1.7B](https://docs.liquid.ai/lfm/models/lfm3-1.7b) làm nền tảng thực nghiệm không chỉ vì kích thước gọn nhẹ (1.73B tham số, phù hợp 1 GPU 16–24 GB) mà vì kiến trúc **tri-hybrid** gồm ba loại toán tử trộn chuỗi khác nhau: *gated short convolution*, *sliding-window attention* và *global attention*. Điều này cho phép kiểm chứng một câu hỏi khoa học mà các mô hình thuần Transformer chưa trả lời được: **trong quá trình suy luận ẩn (latent reasoning), loại toán tử nào hưởng lợi nhiều nhất từ việc tăng độ sâu lặp?**

Bản v0.2 tích hợp các phát hiện kỹ thuật mới nhất giai đoạn 2025–2026 từ [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/), [SenseNova-Loop-9B](https://github.com/OpenSenseNova/SenseNova-Loop), [Ouro](https://ouro-llm.github.io/), [Inner Thinking Transformer (ITT)](https://arxiv.org/abs/2502.13842), [Mixture-of-Recursions (MoR)](https://arxiv.org/abs/2507.10524) và [Looped-Qwen3.8-27B](https://www.reddit.com/r/LocalLLaMA/comments/1y8t2wh/looped_qwen3827b_retrofitting_recurrent_depth/), bao gồm: mã hóa bước lặp, khởi tạo gate gần-0, chiến lược **KV Sharing**, **Loop Contrastive Decoding (LoopCD)** không cần huấn luyện, và giao thức đánh giá hai nhánh để tách biệt *pure latent reasoning* với *thinking-token efficiency*.

## 2. Đặt vấn đề và hệ giả thuyết nghiên cứu

### 2.1. Hạn chế của Block-level Recurrence khi retrofit backbone đóng băng

Xét một mô hình ngôn ngữ gồm $N$ layer:

$$h_{i+1} = F_i(h_i; \theta_i)$$

Mỗi layer $F_i$ được pretrain để xử lý một phân phối đầu vào đặc thù tại độ sâu $i$. Trong kiến trúc lặp theo khối (block-level recurrence), một chuỗi gồm $k$ layer được tái sử dụng:

$$G = F_{i+k-1} \circ \cdots \circ F_i, \qquad h^{(t+1)} = G\big(A(h^{(t)})\big)$$

Dù lặp theo khối tạo được chu trình phản hồi liên tầng (*abstract $\to$ verify $\to$ refine*), các layer ở đầu và cuối khối thường đảm nhiệm chức năng rất khác nhau dù cùng kích thước ẩn. Khi retrofit lên một backbone đóng băng, adapter $A$ phải gánh một bước nhảy phân phối lớn, đồng thời lịch lặp cố định cho cả khối buộc mọi token phải trả cùng một chi phí tính toán.

### 2.2. Hệ giả thuyết cần kiểm chứng độc lập

| Giả thuyết | Nội dung cần kiểm chứng | Điều kiện bác bỏ |
| :--- | :--- | :--- |
| **H1** | Layer lân cận có khoảng cách biểu diễn nhỏ hơn các layer cách xa nhau xét trên trung bình. | Ma trận Linear CKA / Cosine không giảm đơn điệu theo khoảng cách layer. |
| **H2** | Recurrence adapter cục bộ cần ít tham số hơn để thích nghi ổn định trên backbone đóng băng. | Adapter cục bộ cần rank lớn tương đương hoặc cao hơn block adapter để đạt cùng loss. |
| **H3** | Không phải mọi layer đều hưởng lợi như nhau; nhóm layer giữa đóng góp lớn hơn nhóm đầu/cuối. | Sensitivity map phẳng hoặc layer đầu/cuối cho lợi ích ngang nhóm giữa. |
| **H4** | Adaptive router học được cách phân bổ compute theo độ khó bài toán tốt hơn lịch cố định/ngẫu nhiên. | Learned router không vượt được random routing (E2) hoặc static routing (E1) ở cùng FLOPs. |
| **H5** | Local recurrence (hoặc mini-block dị thể) vượt hoặc ngang block recurrence tại cùng ngân sách FLOPs và VRAM. | Block loop có adapter (B4) luôn vượt trội trên toàn bộ đường Pareto. |
| **H6** | Convolution, sliding-window attention, global attention và MLP có mức hưởng lợi khác biệt rõ rệt từ recurrence. | Ba loại toán tử và MLP-only cho mức cải thiện tương đương nhau. |
| **H7** *(mới)* | Độ sâu lặp giúp giảm đáng kể số thinking tokens sinh ra trên LFM3-1.7B, tạo lợi ích thực về tổng FLOPs toàn chuỗi. | Accuracy chỉ tăng khi thinking tokens dài hơn hoặc không giảm độ dài chuỗi suy nghĩ. |

*Lưu ý phương pháp luận:* Các giả thuyết trên độc lập với nhau; đặc biệt, H1 đúng về mặt hình học biểu diễn không tự động suy ra H5 đúng về mặt năng lực suy luận.

## 3. Phân tích kiến trúc LiquidAI/LFM3-1.7B

### 3.1. Thông số thực tế từ cấu hình chính thức

Các thông số dưới đây được đối chiếu từ [tài liệu chính thức Liquid AI](https://docs.liquid.ai/lfm/models/lfm3-1.7b), [bài giới thiệu kỹ thuật LFM3](https://www.liquid.ai/blog/lfm3) và `config.json` của checkpoint `LiquidAI/LFM3-1.7B`:

| Thông số | Giá trị |
| :--- | :--- |
| Kiến trúc | `Lfm3ForCausalLM` (Tri-Hybrid Dense) |
| Tổng tham số | 1.73B (BF16: ~3.46 GB trọng số thô; 4-bit: ~1 GB) |
| Số layer | 24 (13 Gated Short Conv + 5 Sliding-Window Attn + 6 Global Attn) |
| Hidden size / Intermediate size | 2,048 / 7,680 (SwiGLU MLP) |
| Vocabulary / Tied embeddings | 128,000 / Có |
| Context window | 262,144 token (256K; 128K context chỉ tốn ~1.6 GB KV cache) |
| Attention heads / KV heads / Head dim | 16 / 4 (GQA) / 128 |
| Sliding window / Conv kernel | 256 token / kernel size 7 |
| RoPE theta (Global / Local) | 1,000,000 (partial rotary 0.5) / 10,000 (full rotary) |
| Chuẩn hóa & Attention gating | Sandwich Normalization (RMSNorm $\epsilon = 10^{-5}$), QK-Norm, Head-wise sigmoid gate |
| Chế độ Reasoning mặc định | **Bật sẵn** (`enable_thinking=True` mặc định; có thể tắt nhưng dễ kém ổn định trên bài toán suy luận) |
| Dữ liệu pretraining / License | ~22 nghìn tỷ token / LFM Open License v1.0 |

### 3.2. Phân bố toán tử và vùng khảo sát đề xuất

24 layer của `LFM3-1.7B` gồm 13 layer Gated Short Convolution (54.2%), 5 layer Sliding-Window Attention (20.8%) và 6 layer Global Attention (25.0%), xen kẽ nhau dọc theo chiều sâu.

- **Vùng khảo sát mở rộng (Layer 4–19):** Chứa đúng 16 layer (8 convolution, 4 sliding attention, 4 global attention), tạo môi trường cân bằng để so sánh ba loại toán tử. Thực nghiệm trên [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) (cũng có 24 layer) củng cố mạnh lựa chọn này: lặp 12 layer giữa (7–18) vượt trội lặp 12 layer cuối trên **27/28 benchmark**, vì các layer đầu/cuối chủ yếu dịch giữa không gian token và biểu diễn nội tại.
- Tuy nhiên, Phase 1 vẫn quét toàn bộ 24 layer (0–23) để kiểm chứng bằng dữ liệu thực nghiệm thay vì giả định trước.

## 4. Phân tích toán học từng loại toán tử và ngân sách tham số

### 4.1. Khối Decoder với Sandwich Normalization

Mỗi layer của LFM3 thực hiện hai bước trộn chuỗi (*sequence mixing* $M_i$) và trộn kênh (*channel mixing* $\operatorname{MLP}_i$) với chuẩn hóa trước và sau mỗi khối con:

$$u_i = h_i + N_2\big(M_i(N_1(h_i))\big)$$

$$h_{i+1} = u_i + N_4\big(\operatorname{MLP}_i(N_3(u_i))\big)$$

Sandwich Normalization giữ thang giá trị của từng residual update trong biên độ ổn định — điều kiện rất thuận lợi cho recurrence — nhưng không tự đảm bảo loại bỏ sai lệch tích lũy qua nhiều bước lặp.

### 4.2. Đặc tính của ba loại Sequence Mixer khi lặp $r$ lần

1. **Gated Short Convolution (13 layer):**
   $$[B, C, X] = W_{\text{in}} h, \qquad Z = B \odot X, \qquad Y = W_{\text{out}}\big(C \odot \operatorname{CausalConv}_7(Z)\big)$$
   Khi áp dụng liên tiếp $r$ lần với kernel $k = 7$, receptive field lý thuyết của riêng toán tử này mở rộng tuyến tính: $R(r) = 1 + 6r$ (từ 7 token ở lượt 1 lên 13, 19, 25 token ở các lượt 2, 3, 4). Điều này hỗ trợ tổng hợp mẫu ký hiệu và cấu trúc cục bộ, nhưng phức tạp hơn về quản lý trạng thái khi decode từng token.
2. **Sliding-Window Attention (5 layer):**
   Cửa sổ $w = 256$ token, full RoPE ($\theta = 10{,}000$). Lặp $r$ lần mở rộng phạm vi truyền thông tin lý thuyết theo $R(r) = 1 + 255r$ (256 $\to$ 511 $\to$ 766 token), là ứng viên cân bằng tốt giữa chi phí và phạm vi ngữ cảnh.
3. **Global Attention (6 layer):**
   GQA (16Q/4KV), QK-Norm, head-wise sigmoid gate và partial RoPE (0.5). Vì đã bao phủ toàn bộ causal context ngay ở lượt 1, việc lặp Global Attention không nhằm mở rộng receptive field mà nhằm thực hiện thêm các bước tổng hợp và đối chiếu nhiều thực thể (multi-hop reasoning).

### 4.3. Phân bổ tham số và hệ quả thiết kế

Mỗi SwiGLU MLP ($\operatorname{MLP}(h) = W_d(\operatorname{SiLU}(W_g h) \odot W_u h)$) chiếm $3 \times 2048 \times 7680 = 47.19\text{M}$ tham số mỗi layer — chiếm tỷ trọng lớn nhất trong toàn bộ 1.73B tham số:

| Thành phần | Tham số ước tính |
| :--- | :--- |
| 13 Convolution layers (mixer + MLP) | 831.71M |
| 5 Sliding-Window Attention layers (mixer + MLP) | 288.52M |
| 6 Global Attention layers (mixer + MLP) | 346.23M |
| Token embeddings / tied LM head | 262.14M |
| **Tổng trước normalization** | **1,728.60M** |

**Hệ quả quan trọng:** Vì MLP chiếm phần lớn năng lực tính toán của mỗi layer và **không phụ thuộc vào KV cache hay convolution state**, biến thể chỉ lặp MLP (`ALRN-MLP`) và biến thể lặp attention dùng chung KV (`ALRN-KVShare`) có giá trị thực dụng đặc biệt cao và được nâng lên thành ứng viên chính thức ngay từ giai đoạn đầu.

## 5. Cơ sở toán học về sai lệch biểu diễn và độ ổn định

Với mạng residual $h_{i+1} = h_i + \Delta_i$, kỳ vọng bình phương khoảng cách biểu diễn qua một khối $k$ layer là:

$$\mathbb{E}\left\|\sum_{j=i}^{i+k-1} \Delta_j\right\|^2 = \sum_{j=i}^{i+k-1} \mathbb{E}\|\Delta_j\|^2 + 2 \sum_{a < b} \mathbb{E}\langle \Delta_a, \Delta_b \rangle$$

Nếu các cập nhật $\Delta_j$ ít tương quan hoặc cùng hướng, khoảng cách biểu diễn tăng dần theo độ sâu, củng cố H1; ngược lại, nếu tồn tại tương quan âm mạnh giữa các layer, giả thuyết H1 sẽ bị bác bỏ và cần đo trực tiếp trên activation của LFM3 ở Phase 2.

Về độ ổn định, ánh xạ lặp $h^{(t+1)} = T_i(h^{(t)})$ phụ thuộc vào chuẩn phổ của Jacobian $J_{T_i}(h)$. Thay vì ép chặt $T_i$ thành contraction mapping (dễ gây mất thông tin và hội tụ sớm), ALRN hướng tới **bounded recurrence** trên 1–3 bước lặp bổ sung thông qua ba chốt chặn: chuẩn hóa Sandwich Norm sẵn có, bảo toàn điểm neo (*anchor*) với gate khởi tạo gần-0, và stability penalty trên norm của cập nhật lặp.

## 6. Kiến trúc ALRN-LFM3 (Phiên bản v0.2)

### 6.1. Recurrence Adapter tích hợp Thinking Step Encoding (TSE)

Để khắc phục hiện tượng **mù bước lặp (step blindness)** — khi layer không phân biệt được mình đang ở bước trích xuất (pass 1) hay bước kiểm chứng/tinh chỉnh (pass 2, 3) — ALRN v0.2 bổ sung vector mã hóa bước lặp $e_i^{(t)} \in \mathbb{R}^{2048}$ lấy cảm hứng từ [Inner Thinking Transformer (ITT)](https://arxiv.org/abs/2502.13842):

$$A_i^{(t)}(z) = W_{u,i}\,\operatorname{SiLU}\!\Big(W_{d,i}\,N\big(z + e_i^{(t)}\big)\Big)$$

Trong đó $W_{d,i} \in \mathbb{R}^{r \times 2048}$, $W_{u,i} \in \mathbb{R}^{2048 \times r}$ với $W_{u,i}$ khởi tạo bằng $0$ để bước lặp bắt đầu đúng tại điểm identity. Mỗi vector $e_i^{(t)}$ chỉ tốn 2,048 tham số — gần như miễn phí về bộ nhớ.

### 6.2. Near-Zero Gated Anchor Recurrence & Mở rộng Đa luồng

Đặt điểm neo đầu vào $a_i = h_i^{(0)}$ và đầu ra chuẩn $z_i^{(1)} = F_i(a_i)$. Nếu router chọn **Continue**, đầu ra giữ nguyên chính xác $z_i^{(1)}$ (đảm bảo bảo toàn 100% đường truyền gốc).

Nếu thực thi lượt lặp bổ sung $t \in \{1, \dots, T_{\max}-1\}$:

$$v_i^{(t)} = (1 - \alpha_i^{(t)})\,a_i + \alpha_i^{(t)}\,z_i^{(t)} + A_i^{(t)}(z_i^{(t)})$$

$$\hat{z}_i^{(t+1)} = F_i(v_i^{(t)}), \qquad z_i^{(t+1)} = z_i^{(t)} + \beta_i^{(t)}\big(\hat{z}_i^{(t+1)} - z_i^{(t)}\big)$$

**Cập nhật quan trọng từ Inkling 2 Mini & SenseNova-Loop-9B:**
- **Khởi tạo gate gần đóng:** Học theo cơ chế *gated message* của [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/), `beta_logit` cho mỗi bước $t$ được khởi tạo ở mức **$-3.5$** ($\beta^{(t)} = \sigma(-3.5) \approx 0.029$) thay vì $-1.0$, giúp backbone đóng băng ổn định tuyệt đối ở đầu quá trình train và mở dần biên độ lặp theo tín hiệu gradient. Tham số $\alpha_i^{(t)}, \beta_i^{(t)}$ được tách riêng theo từng bước $t$.
- **Mở rộng khi $T_{\max} \ge 3$ (tùy chọn ablation):**
  1. *Attention-Residual Mini* (lấy cảm hứng từ Inkling 2 Mini): thay tổ hợp 2 vector bằng trọng số softmax học được trên toàn bộ lịch sử $\{a_i, z_i^{(1)}, \dots, z_i^{(t)}\}$.
  2. *Two-stream Residual nhẹ* (lấy cảm hứng từ [SenseNova-Loop-9B](https://github.com/OpenSenseNova/SenseNova-Loop)): tách luồng ngữ cảnh gốc và luồng *latent scratchpad* nếu phát hiện representation collapse ở Phase 3.

### 6.3. Adaptive Router

Router tại layer $i$ nhận tổ hợp tín hiệu:

$$s_i^{(t)} = \left[ P\big(N(z_i^{(t)})\big),\; \delta_i^{(t)},\; t \right], \qquad \delta_i^{(t)} = \frac{\|z_i^{(t)} - z_i^{(t-1)}\|}{\|z_i^{(t-1)}\| + \epsilon}$$

và dự đoán xác suất lặp tiếp $p_i^{(t)} = \sigma(R_i(s_i^{(t)}))$. Router không dựa đơn thuần vào độ lệch hidden state mà học trực tiếp từ lợi ích biên (*marginal utility*) của lượt tính toán bổ sung.

### 6.4. Ngân sách tham số bổ sung

Với cấu hình 16 layer (4–19), bottleneck rank $r = 16$ và tối đa 2 bước lặp bổ sung ($T_{\max} = 3$):
- Mỗi Recurrence Adapter: $2 \times 2048 \times 16 = 65{,}536$ tham số.
- Thinking Step Encoding (2 bước): $2 \times 2048 = 4{,}096$ tham số/layer.
- Tổng 16 layer (chưa tính router nhỏ và RMSNorm): **~1.114M tham số** ($\approx \mathbf{0.064\%}$ backbone, ~2.13 MiB ở BF16).

## 7. Năm biến thể kiến trúc cần đối chứng

| Biến thể | Cơ chế lặp | Ưu điểm / Câu hỏi kiểm chứng |
| :--- | :--- | :--- |
| **ALRN-Full** | Lặp toàn bộ decoder layer | Kiểm chứng trực tiếp giả thuyết gốc; so sánh đầy đủ 3 loại toán tử. |
| **ALRN-MLP** *(ứng viên hạng nhất)* | Chỉ lặp khối SwiGLU MLP | **0 phát sinh KV cache và conv state**; tận dụng phần lớn tham số của layer; cực dễ triển khai thực tế. |
| **ALRN-KVShare** *(mới, ứng viên hạng nhất)* | Lặp Attention + MLP nhưng **dùng chung KV của pass 1** | Lấy cảm hứng từ [MoR](https://arxiv.org/abs/2507.10524): chỉ tính lại $Q^{(t)}$ từ pass 2 trở đi, giữ bộ nhớ KV cache ở mức $1\times$. |
| **ALRN-Mixer** | Chỉ lặp sequence mixer (Conv / SWA / Global Attn) | Tách riêng đóng góp của trộn chuỗi so với biến đổi phi tuyến của MLP. |
| **ALRN-Group (Heterogeneous)** | Lặp mini-block 2–4 layer dị thể (ví dụ `[Conv → Global Attn]` hoặc `[SWA → Global Attn]`) | Kiểm tra xem chu trình phản hồi liên tầng giữa hai toán tử khác loại có vượt trội lặp đơn lẻ 1 layer không. |

## 8. Chiến lược KV Cache, Convolution State và thực tế triển khai

Quản lý trạng thái là thách thức kỹ thuật khó nhất của kiến trúc lặp. Ghi đè hoặc ghi trùng token vào cùng vị trí cache sẽ phá vỡ độ dài chuỗi và RoPE alignment; tương tự, trạng thái của Gated Short Convolution (kernel 7) lưu ngữ cảnh của 6 token trước đó và không thể dùng chung giữa các pass khác nhau.

Bài học thực tế từ [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) cho thấy ngay cả khi mô hình hỗ trợ token-level early-exit, các inference engine tối ưu batching như vLLM vẫn gặp rào cản lớn khi chạy adaptive depth theo từng token. Do đó, ALRN áp dụng lộ trình thực dụng 4 giai đoạn:

| Phiên bản | Chính sách trạng thái (KV & Conv) | Chính sách Routing | Mục tiêu |
| :--- | :--- | :--- | :--- |
| **V0** | Tắt cache (`use_cache=False`) | Lịch loop cố định | Xác minh tính đúng đắn toán học & huấn luyện pilot. |
| **V1** | Tắt cache | Adaptive **theo prompt** (quyết định 1 lần từ prefix) | Kiểm chứng learned router mà không gặp causal leakage hay lỗi cache. |
| **V2a (KV-Split)** | Cache theo khóa `(layer_idx, pass_idx)` | Lịch cố định cho mỗi request | Chuẩn đối chứng chính xác nhưng KV cache tăng theo số pass. |
| **V2b (KV-Share + MLP)** | **KV Sharing** (pass $\ge 2$ chỉ tính lại $Q^{(t)}$) hoặc `ALRN-MLP` | Prompt-level hoặc Token-level | **Giữ nguyên KV cache $1\times$**, giải quyết bài toán missing cache cho cả V3. |

*Lưu ý với Gated Short Convolution ở chế độ decode:* Vì conv state phụ thuộc nghiêm ngặt vào 6 token liền trước ở cùng pass, nếu triển khai adaptive routing theo từng token, nên giới hạn lặp ở các layer Attention (dùng KV Sharing) và MLP, trong khi các layer Convolution chỉ áp dụng lịch lặp theo prompt (V1/V2a).

## 9. Lộ trình nghiên cứu cho kiến trúc thích nghi

### Phase 0 — Thiết lập Baseline & Unit Test
Cố định phiên bản `transformers`, `torch`, revision của `LiquidAI/LFM3-1.7B`, đóng băng toàn bộ trọng số gốc, tắt cache và xác minh đường truyền chuẩn khớp tuyệt đối khi `extra_loops=0`.

### Phase 1 — Layer Sensitivity Mapping (Không cần huấn luyện)
Quét toàn bộ 24 layer trên tập 128–256 mẫu validation (kết hợp GSM8K/SVAMP và synthetic tasks) bằng teacher-forced evaluation để đo:

$$S_i(\beta) = \mathcal{L}_{\text{base}} - \mathcal{L}_{\text{repeat}(i, \beta)}$$

**Cải tiến v0.2:** Ngoài direct repeat ($\beta = 1.0$), bắt buộc quét **damped repeat với $\beta \in \{0.1, 0.25, 0.5\}$** để tránh loại nhầm các layer có tiềm năng cao nhưng nhạy cảm với bước nhảy biên độ khi chưa có adapter. Giữ lại 4–6 layer điểm cao nhất cùng 2 layer đối chứng điểm thấp.

### Phase 2 — Representation Analysis (Kiểm chứng H1 & H6)
Thu thập hidden states của cả 24 layer trên 256–512 mẫu đa dạng (toán, logic, truy xuất, hội thoại) và đo: **Cosine similarity**, **Relative L2 distance**, **Linear CKA**, **Effective rank**, **Activation RMS**, **Logit KL divergence** và **MMD**. Phân tách kết quả theo từng cặp toán tử (*Conv–Conv*, *Conv–SWA*, *Conv–Global*, *Attn–Attn*) để đối chiếu trực tiếp H1 và H6.

### Phase 3 — Huấn luyện Adapter đơn lẻ (Pilot 4 layer)
Chọn 4 layer ứng viên, đóng băng backbone, huấn luyện adapter rank 8–16 với `extra_loops = 1`:

$$\mathcal{L}_{\text{adapter}} = \mathcal{L}_{\text{CE}} + \lambda_{\text{KL}}\,D_{\text{KL}}(p_{\text{base}} \| p_{\text{ALRN}}) + \lambda_s\,\mathcal{L}_{\text{stability}}$$

Distillation loss chỉ áp dụng mạnh trên tập bảo toàn năng lực tổng quát (tránh ép adapter bắt chước lỗi suy luận của backbone trên tập toán/logic).

### Phase 4 — Mở rộng Multi-Adapter (4 $\to$ 8 $\to$ 16 layer)
Mở rộng dần số layer gắn adapter bằng lịch loop ngẫu nhiên có kiểm soát (*random loop schedule*) để các adapter ở layer sâu thích ứng với phân phối biểu diễn đã bị biến đổi bởi recurrence ở các layer trước.

### Phase 5 — Huấn luyện Adaptive Router
Sử dụng **Counterfactual Utility Supervision** theo prompt:

$$U_i = \mathcal{L}_{\text{continue}}^{\text{crit}} - \mathcal{L}_{\text{loop}}^{\text{crit}} - \lambda_c C_i$$

**Cải tiến v0.2:**
- Tính $\mathcal{L}^{\text{crit}}$ **chỉ trên các token mang tính quyết định suy luận** (con số, phép biến đổi trung gian, đáp án cuối hoặc các token có entropy của backbone vượt ngưỡng $\tau_H$) thay vì trung bình toàn bộ chuỗi — loại bỏ nhiễu từ từ nối và dấu câu.
- Router chỉ quan sát prompt/prefix hợp lệ để tránh causal leakage.
- Bổ sung đối chứng nhẹ hơn lấy cảm hứng từ [Ouro](https://ouro-llm.github.io/): huấn luyện router bằng tín hiệu giám sát trực tiếp từ **LM head loss tại từng bước lặp** để so sánh chi phí tạo nhãn và độ ổn định với phương pháp counterfactual.

### Phase 6 — Joint Optimization & LoopCD Inference
Tinh chỉnh đồng thời adapter và router bằng soft routing / straight-through estimator kèm regularization chi phí $\lambda_c \sum_{i,t} p_i^{(t)} C_i$.

**Bổ sung kỹ thuật suy luận không cần huấn luyện — LoopCD (Loop Contrastive Decoding):**
Học từ [Looped-Qwen3.8-27B](https://www.reddit.com/r/LocalLLaMA/comments/1y8t2wh/looped_qwen3827b_retrofitting_recurrent_depth/) và thực nghiệm trên [Inkling 2 Mini](https://www.reddit.com/r/LocalLLaMA/comments/1y8afab/testing_inkling_lora_adapters_loopcd_and_thinking/), vì backbone đóng băng luôn cho phép lấy trực tiếp $\text{logits}_{\text{base}}$, ta kiểm thử tương phản logit giữa nhánh lặp và nhánh gốc:

$$\text{logits}_{\text{LoopCD}} = (1 + \gamma)\,\text{logits}_{\text{looped}} - \gamma\,\text{logits}_{\text{base}}, \qquad \gamma \in [0.1, 0.5]$$

LoopCD giúp khuếch đại tín hiệu suy luận sinh ra bởi các vòng lặp và hạn chế hiện tượng mô hình rơi vào vòng lặp ngôn từ dài vô ích khi tạo thinking tokens.

## 10. Cấu hình huấn luyện, ngân sách dữ liệu và phần cứng

| Tham số | Cấu hình Pilot khởi điểm |
| :--- | :--- |
| Backbone & Precision | `LiquidAI/LFM3-1.7B` (Frozen) / BF16 |
| Adapter rank & Step Encoding | Rank 8–16 (mở rộng 32); `step_embeddings` kích thước 2048 |
| Khởi tạo gate | `up.weight = 0`, `alpha_logit = 0.0`, `beta_logit = -3.5` |
| Số layer & Max executions | 4 layer (pilot) $\to$ 16 layer; `max_executions = 2` (mở rộng 3) |
| Sequence length & Batch | 256–512 token; micro batch 1–2; grad accumulation 8–16 |
| Optimizer & LR | AdamW; LR adapter `1e-4 – 3e-4`, LR router `1e-4`; warmup 5%; clip `1.0` |
| Gradient checkpointing / Cache | Bật checkpointing / Tắt KV cache trong pilot |
| Random seeds | 42, 123, 2026 |

**Ngân sách dữ liệu đề xuất:** 128–256 mẫu (Phase 1), 256–512 mẫu (Phase 2), 1,000–2,000 mẫu (Phase 3 pilot), 5,000–10,000 mẫu (Phase 4), 2,000–5,000 mẫu (Phase 5), mở rộng 20,000–50,000 mẫu chỉ khi pilot đạt ngưỡng mục tiêu.

**Ước tính phần cứng:** Trọng số thô BF16 của LFM3 chỉ chiếm ~3.46 GB, nhưng backpropagation qua backbone vẫn cần lưu activation. Cấu hình thực dụng khuyến nghị là **1 GPU 16–24 GB VRAM** (12 GB chạy được pilot với sequence ngắn và gradient checkpointing; 48 GB thuận lợi cho joint training). Mục tiêu compute overhead là **+10% đến +25% FLOPs/token** thay vì tăng gấp đôi effective depth.

## 11. Thiết kế Benchmark khách quan (Hai nhánh đánh giá)

Rút kinh nghiệm từ cả [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) và [Ouro](https://ouro-llm.github.io/) (*looping cải thiện thao tác suy luận chứ không tạo thêm tri thức lưu trữ*), đồng thời tính đến đặc thù **bật sẵn `enable_thinking=True`** của `LFM3-1.7B`, hệ thống benchmark được tách thành **2 nhánh độc lập**:

### Nhánh A — Pure Latent Reasoning (Không CoT / Fixed Output)
Ép trả lời trực tiếp hoặc teacher-forced trên các bài toán có độ khó điều chỉnh được để chứng minh recurrence thực sự mở rộng năng lực tính toán ẩn:
- **Synthetic Multi-hop Pointer Chasing** (điều chỉnh số hop $k = 2, 4, 6, 8$).
- **Synthetic Modular Arithmetic & State Tracking** (điều chỉnh số bước biến đổi trạng thái).
- *Câu hỏi kiểm chứng:* Khi độ sâu logic $k$ tăng, router có chủ động tăng số lượt lặp và duy trì accuracy tốt hơn baseline hay không?

### Nhánh B — End-to-End Thinking Efficiency & General Preservation
Đánh giá trong chế độ suy luận chuẩn của LFM3 trên các benchmark công khai và đo đồng thời **Accuracy**, **số thinking tokens trung bình** và **tổng FLOPs toàn chuỗi (wall-clock)**:
- **Suy luận trọng tâm:** GSM8K, SVAMP, MultiArith, BBH subsets, ARC-Challenge, MATH-500 (bổ sung).
- **Bảo toàn năng lực gốc:** HellaSwag, BoolQ, IFEval, WikiText perplexity.
- **Kiểm tra lượng tử hóa (bổ sung):** Đánh giá ở 4-bit (như trên Looped-Qwen3.8-27B) để kiểm tra xem ALRN có giúp bù đắp suy giảm độ chính xác khi quantize trên thiết bị biên hay không.

### Ma trận Ablation hoàn chỉnh

| ID | Cấu hình | Adapter | Router | Ghi chú kiểm chứng |
| :--- | :--- | :--- | :--- | :--- |
| **B0** | LFM3-1.7B nguyên bản | Không | Không | Baseline gốc |
| **B1** | Direct block loop | Không | Không | Lặp khối không thích nghi |
| **B2** | Direct local loop (damped) | Không | Không | Tác động thuần của lặp đơn tầng |
| **B3** | **Standard adapter fine-tuning (không loop)** | Có | Không | **Đối chứng bắt buộc** tách fine-tuning khỏi recurrence |
| **B4** | Block loop có adapter | Có | Không | Đại diện hướng Looped-Qwen |
| **E1** | Local loop cố định | Có | Không | Kiểm chứng hiệu quả adapter + TSE |
| **E2** | Local loop ngẫu nhiên | Có | Random | **Đối chứng bắt buộc** cho router cùng FLOPs |
| **E3** | Local loop thích nghi (không anchor) | Có | Learned | Tách vai trò của Anchor |
| **E4** | **ALRN-Full (Anchor + TSE + Near-zero gate)** | Có | Learned | Cấu hình đề xuất chuẩn |
| **E5** | **ALRN-MLP** | Có | Learned | 0 phát sinh KV/Conv cache |
| **E6** | **ALRN-KVShare** *(mới)* | Có | Learned | Giữ KV cache $1\times$ |
| **E7** | ALRN-Mixer | Có | Learned | Chỉ lặp sequence mixer |
| **E8** | ALRN-Group (mini-block dị thể) | Có | Learned | Phản hồi liên tầng giữa 2 toán tử |
| **E9** | **ALRN + LoopCD** *(mới)* | Có | Learned | Khuếch đại inference không cần train thêm |

### Tiêu chí Go / No-Go sau Pilot

| Tiêu chí | Ngưỡng mục tiêu |
| :--- | :--- |
| Bảo toàn đường truyền gốc (`extra_loops=0`) | Khớp logit tuyệt đối (sai số số học BF16 không đáng kể), 0 NaN/Inf |
| Cải thiện Reasoning (Nhánh A hoặc B) | Tăng tối thiểu **+3 điểm %** so với B0 và vượt rõ rệt **B3** (no-loop adapter) |
| Hiệu quả Compute (Pareto Frontier) | Overhead $\le 25\%$ FLOPs/token **hoặc** giảm $\ge 20\%$ tổng thinking tokens ở cùng accuracy |
| Bảo toàn năng lực tổng quát | Không giảm quá 1–2 điểm % trên IFEval / WikiText / HellaSwag |
| Giá trị Router & Độ tin cậy thống kê | E4 vượt E2 (random) ở cùng FLOPs trên $\ge 3$ seed, có paired bootstrap CI |

## 12. Kế hoạch mã nguồn và Prototype cập nhật (v0.2)

### Cấu trúc Repository đề xuất

```text
alrn-lfm3/
├── configs/
│   ├── baseline.yaml
│   ├── pilot.yaml
│   └── adaptive.yaml
├── alrn/
│   ├── adapter.py          # RecurrenceAdapter + Thinking Step Encoding
│   ├── router.py           # Prompt-level & utility-supervised router
│   ├── recurrent_layer.py  # Near-zero gated anchor recurrence + KVShare hook
│   ├── lfm3_wrapper.py     # Non-invasive wrapper cho LiquidAI/LFM3-1.7B
│   ├── cache.py            # V2a (pass-split) & V2b (KV-sharing)
│   ├── loopcd.py           # Loop Contrastive Decoding lúc inference
│   └── losses.py           # CE, selective KL distill, stability penalty
├── analysis/
│   ├── layer_sensitivity.py
│   ├── activation_capture.py
│   ├── representation_metrics.py
│   └── compute_profiler.py
├── training/
│   ├── train_adapter.py
│   ├── train_multi_adapter.py
│   ├── collect_router_targets.py
│   └── train_router.py
├── evaluation/
│   ├── run_benchmarks.py   # Hỗ trợ cả Nhánh A (No-CoT) và Nhánh B (Thinking)
│   ├── synthetic_tasks.py
│   └── pareto_analysis.py
├── tests/
│   ├── test_identity.py
│   ├── test_causality.py
│   ├── test_gradients.py
│   └── test_cache_equivalence.py
└── results/
```

### Prototype cập nhật (tích hợp TSE & Near-zero Per-step Gating)

```python
import torch
import torch.nn as nn


class RecurrenceAdapter(nn.Module):
    def __init__(self, hidden_size: int = 2048, rank: int = 16, max_extra_loops: int = 2):
        super().__init__()
        self.step_embeddings = nn.Parameter(torch.zeros(max_extra_loops, hidden_size))
        self.norm = nn.RMSNorm(hidden_size)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=False)
        self.act = nn.SiLU()
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden_states: torch.Tensor, step_idx: int) -> torch.Tensor:
        x = hidden_states + self.step_embeddings[step_idx]
        x = self.norm(x)
        x = self.down(x)
        x = self.act(x)
        return self.up(x)


class RecurrentLayer(nn.Module):
    def __init__(self, base_layer: nn.Module, hidden_size: int = 2048, rank: int = 16, max_extra_loops: int = 2):
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        self.adapter = RecurrenceAdapter(hidden_size, rank, max_extra_loops)
        self.alpha_logits = nn.Parameter(torch.zeros(max_extra_loops))
        # Khởi tạo gần đóng (sigmoid(-3.5) ≈ 0.029) học theo Inkling 2 Mini
        self.beta_logits = nn.Parameter(torch.full((max_extra_loops,), -3.5))

    def forward(self, hidden_states: torch.Tensor, extra_loops: int = 0, **kwargs):
        # Prototype giai đoạn V0/V1: tắt cache để kiểm chứng kiến trúc
        kwargs["past_key_values"] = None
        anchor = hidden_states
        out = self.base_layer(anchor, **kwargs)
        state = out[0] if isinstance(out, tuple) else out

        for step_idx in range(extra_loops):
            alpha = torch.sigmoid(self.alpha_logits[step_idx])
            beta = torch.sigmoid(self.beta_logits[step_idx])
            mixed_in = (1.0 - alpha) * anchor + alpha * state + self.adapter(state, step_idx)
            next_out = self.base_layer(mixed_in, **kwargs)
            next_state = next_out[0] if isinstance(next_out, tuple) else next_out
            state = state + beta * (next_state - state)

        if isinstance(out, tuple):
            return (state,) + out[1:]
        return state
```

### Danh sách 9 Unit Test bắt buộc trước khi train
1. Logit ALRN với `extra_loops=0` khớp tuyệt đối với LFM3 nguyên bản.
2. Toàn bộ trọng số backbone bất biến sau `optimizer.step()`.
3. `adapter`, `step_embeddings`, `alpha_logits`, `beta_logits` đều nhận gradient khác 0 khi `extra_loops >= 1`.
4. Causal mask được tuân thủ nghiêm ngặt ở mọi pass lặp.
5. Router không rò rỉ thông tin từ token đáp án tương lai.
6. Không phát sinh `NaN`/`Inf` khi chạy tới `max_extra_loops`.
7. V2a (pass-split cache) và V0 (no-cache) cho đầu ra tương đương trên lịch cố định.
8. Số lần thực thi thực tế khớp chính xác quyết định của router.
9. Profiler xác nhận hard routing bỏ qua hoàn toàn FLOPs của các nhánh không lặp.

## 13. Roadmap thực hiện dự kiến (6 tuần)

| Tuần | Mục tiêu & Sản phẩm bàn giao |
| :--- | :--- |
| **Tuần 1** | Hoàn thiện Phase 0–1–2: wrapper LFM3, 9 unit tests, Layer Sensitivity Map (kèm damped sweep) và Representation CKA Heatmap tách theo 3 loại toán tử. |
| **Tuần 2** | Huấn luyện pilot 4 layer (Phase 3): so sánh B0, B3 (no-loop adapter), E1 (ALRN-Full), E5 (ALRN-MLP), E6 (ALRN-KVShare) và thử nghiệm LoopCD (E9). |
| **Tuần 3** | Đánh giá cổng Go/No-Go sau pilot; nếu đạt ngưỡng, mở rộng lên 8–16 layer (Phase 4) và kiểm chứng mini-block dị thể (E8). |
| **Tuần 4** | Triển khai Phase 5: thu thập Counterfactual Utility trên reasoning-critical tokens + đối chứng LM-head supervision, huấn luyện Prompt-level Adaptive Router. |
| **Tuần 5** | Joint optimization (Phase 6), triển khai cache V2b (KV-Share), đo đạc compute/VRAM/latency và kiểm thử quantization 4-bit. |
| **Tuần 6** | Chạy toàn bộ bộ benchmark Nhánh A & Nhánh B trên 3 seed, vẽ Pareto Frontier (FLOPs/token và tổng FLOPs toàn chuỗi), hoàn thiện bản thảo paper. |

## 14. Related Work — Định vị tính mới trong bức tranh 2025–2026

| Công trình | Cấp độ & Cách huấn luyện | Cơ chế cốt lõi | Khác biệt / Đóng góp của ALRN |
| :--- | :--- | :--- | :--- |
| [ACT (2016)](https://arxiv.org/abs/1603.08983) & [Universal Transformers (2018)](https://arxiv.org/abs/1807.03819) | Train from scratch | Học số bước lặp & chia sẻ trọng số theo chiều sâu | Đặt nền móng lý thuyết; chưa giải bài toán retrofit LLM hiện đại. |
| [Mixture-of-Depths (2024)](https://arxiv.org/abs/2404.02258) | Train from scratch | Bỏ qua layer động theo token | Tập trung giảm độ sâu (skip), không lặp tăng độ sâu. |
| [Recurrent Depth / Huginn (2025)](https://arxiv.org/abs/2502.05171) | Pretrain from scratch | Lặp khối giữa để mở rộng test-time compute | Yêu cầu pretrain từ đầu trên Transformer thuần. |
| [Inner Thinking Transformer — ITT (ACL 2025)](https://arxiv.org/abs/2502.13842) | Layer-wise, train from scratch | Adaptive Token Routing, Residual Thinking Connections, Thinking Step Encoding | Rất gần ALRN về cơ chế tầng đơn, nhưng pretrain từ đầu trên Transformer thuần. |
| [Skip a Layer or Loop it? — CoLa (2025)](https://arxiv.org/abs/2507.07996) | Layer-wise, post-hoc | Tìm chuỗi skip/loop cho từng mẫu bằng MCTS | Cần MCTS tốn kém ở test-time; không có adapter thích nghi hay learned router. |
| [Mixture-of-Recursions — MoR (NeurIPS 2025)](https://arxiv.org/abs/2507.10524) | Block-wise, train from scratch | Token-level routing + Recursion-wise KV caching & **KV Sharing** | Pretrain từ đầu bằng weight sharing; truyền cảm hứng cho biến thể `ALRN-KVShare`. |
| [Ouro-1.4B / 2.6B (Oct 2025)](https://ouro-llm.github.io/) | Stack-wise ($R=4$), pretrain 7.7T | Exit gate + LM head loss ở mọi bước lặp | Cùng quy mô ~1.4B với LFM3; chứng minh loop tăng *knowledge manipulation*, vướng hạn chế vLLM với token-level exit. |
| [SenseNova-Loop-9B (Nov 2026)](https://github.com/OpenSenseNova/SenseNova-Loop) | Block-wise (24 layer $\times 2$), Hybrid | **Two-stream mHC** + Hybrid Linear/Full Attention | Mô hình hybrid 9B huấn luyện lớn; gợi ý hướng tách 2 luồng residual nếu gặp collapse. |
| [Inkling 2 Mini (Nov 2026)](https://thinkingmachines.ai/news/inkling-2-mini/) | Block-wise (12 layer giữa $\times 3$), MoE | **Attention Residuals**, prelude anchor, gated message gần đóng | Xác nhận lặp nhóm layer giữa thắng áp đảo (27/28 evals); định hướng khởi tạo gate gần-0 cho ALRN. |
| [Looped-Qwen3.8-27B (Nov 2026)](https://www.reddit.com/r/LocalLLaMA/comments/1y8t2wh/looped_qwen3827b_retrofitting_recurrent_depth/) | Block-wise, **retrofit frozen model** | Loop adapter ~0.23% tham số + **LoopCD** | Giảm 50%–90% thinking tokens; nhưng lịch cố định theo khối trên Qwen 27B thuần, chưa adaptive theo layer & toán tử. |

**Định vị đóng góp cốt lõi của ALRN-LFM3:** Công trình đầu tiên khảo sát có hệ thống **layer-wise adaptive recurrence** theo hướng **parameter-efficient retrofitting trên backbone Tri-Hybrid đóng băng**, phân rã định lượng hiệu quả lặp giữa 4 thành phần (*Gated Short Conv*, *Sliding-Window Attention*, *Global Attention*, *SwiGLU MLP*), đồng thời đối chứng trực tiếp đánh đổi giữa *FLOPs/token*, *KV cache ($1\times$ qua KV Sharing/MLP-only)* và *độ dài thinking tokens*.

## 15. Rủi ro khoa học và hướng giảm thiểu

1. **Tương đồng hình học không đồng nghĩa khả năng tái sử dụng:** Hai layer lân cận có Linear CKA cao vẫn có thể giữ vai trò chức năng khác nhau $\to$ *Giảm thiểu:* Luôn dùng B3 (no-loop adapter) và đo trên bài toán suy luận thực thay vì chỉ dựa vào heatmap.
2. **Thiếu vòng phản hồi liên tầng ở lặp đơn lẻ:** Lặp 1 layer có thể kém hơn lặp khối khi cần chu trình kiểm chứng chéo $\to$ *Giảm thiểu:* Đối chứng song song với `ALRN-Group` (mini-block dị thể 2–4 layer) và `B4` (block loop có adapter).
3. **Tính tổng quát từ mô hình Tri-Hybrid 1.7B lên mô hình lớn:** Kết quả trên LFM3-1.7B không tự động áp dụng cho Transformer thuần 27B $\to$ *Giảm thiểu:* Sau khi pilot trên LFM3 thành công, kiểm chứng chéo cấu hình tốt nhất trên một mô hình thuần attention cùng quy mô (~1.5B–3B) trước khi mở rộng.

## 16. Cấu hình MVP khuyến nghị (ALRN-LFM3-1.7B v0.2)

- **Backbone:** `LiquidAI/LFM3-1.7B` (0% tham số backbone trainable, BF16)
- **Phạm vi pilot:** 4 layer chọn từ Phase 1 (ưu tiên ít nhất 1 Conv, 1 SWA, 1 Global Attn), rank 16 + Thinking Step Encoding (~278K tham số trainable)
- **Độ sâu & Gate:** `max_executions = 2` (1 vòng lặp bổ sung), `beta_logit = -3.5`
- **Biến thể chạy song song:** `B0`, `B3` (no-loop adapter), `ALRN-Full`, `ALRN-MLP`, `ALRN-KVShare`, và bật/tắt `LoopCD` lúc eval
- **Dữ liệu & phần cứng:** 2,000 mẫu, sequence length 512, 1 GPU 16–24 GB, tắt KV cache ở pilot
- **Benchmark quyết định:** Synthetic Pointer Chasing, Modular Arithmetic (Nhánh A), GSM8K & SVAMP kèm đo độ dài thinking tokens (Nhánh B)

## 17. Tài liệu tham khảo chính

- Liquid AI — [LFM3-1.7B Documentation](https://docs.liquid.ai/lfm/models/lfm3-1.7b) & [Introducing LFM3 Technical Blog](https://www.liquid.ai/blog/lfm3) (10–11/2026)
- Liquid AI — [LiquidAI/LFM3-1.7B Model Card & config.json](https://huggingface.co/LiquidAI/LFM3-1.7B)
- Thinking Machines Lab — [Introducing Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) & [Hugging Face Blog](https://huggingface.co/blog/inkling2mini) (11/2026)
- OpenSenseNova — [SenseNova-Loop-9B Repository](https://github.com/OpenSenseNova/SenseNova-Loop) (11/2026)
- ByteDance — [Ouro: Scaling Latent Reasoning via Looped Language Models](https://ouro-llm.github.io/) & [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) (10/2025)
- Jason Titus (`sliderforthewin`) — [Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) (11/2026)
- Chen et al. — [Inner Thinking Transformer (ITT), ACL 2025](https://arxiv.org/abs/2502.13842)
- Bae et al. — [Mixture-of-Recursions (MoR), NeurIPS 2025](https://arxiv.org/abs/2507.10524)
- Li, Li & Zhou — [Skip a Layer or Loop it? (CoLa), 2025](https://arxiv.org/abs/2507.07996)
- Geiping et al. — [Scaling up Test-Time Compute with Latent Reasoning, 2025](https://arxiv.org/abs/2502.05171)
