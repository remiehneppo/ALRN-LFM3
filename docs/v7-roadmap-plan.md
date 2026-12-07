# Kế hoạch Nghiên cứu & Triển khai v7: Deep Latent Reasoning & Thinking-Token Compression cho LFM3-1.7B

Tài liệu này tổng hợp kết quả thực nghiệm từ các phiên bản `v3` đến `v6b` (baseline commit `af988fd`), chẩn đoán các nút thắt kiến trúc và huấn luyện khiến mô hình hiện tại chưa đồng thời đạt được **tăng độ sâu tư duy (compositional depth)**, **giảm thinking tokens** và **tăng tốc suy luận thực tế (wall-clock speedup)**, từ đó đề xuất lộ trình triển khai 3 giai đoạn cho **v7 (`v7a` -> `v7b` -> `v7c`)**.

> [!IMPORTANT]
> Mọi số liệu trong phần đánh giá được trích xuất trực tiếp từ các báo cáo thực nghiệm đã lưu trong `runs/` (`solver-gate.json`, `cot-eval/report-3seed.json`, `loop-scaling`, `router-v6b/report.json`) và tài liệu tổng hợp `docs/results-v1-v6.md`.

---

## Kết quả V7a hiện tại và điểm tiếp tục nghiên cứu

**Trạng thái hiện tại.** Các phép thử một slot ép trên bài cộng modulo chưa qua cổng tổng quát hóa. LFM3 sinh văn bản tự giải đúng phần lớn đề trên cùng tập kiểm tra, và có tín hiệu phân biệt vết tính đúng/sai ở tầng cuối. Các cách truyền tín hiệu đã thử chưa làm tăng độ chính xác số dư của slot trên cặp mới. Pha chuỗi depth 2–3 mới được kiểm tra bằng smoke. Sinh latent tự do, tự dừng, nén thinking, latency và GRPO vẫn chờ cổng. Phần tiền kiểm bên dưới lưu lịch sử dẫn tới các thí nghiệm này.

### Thiết lập và cách đọc số liệu

- Backbone `LiquidAI/LFM3-1.7B` đóng băng, revision `1da06bec6a819da10b54c67e5c90972b46d81871`, renderer bật `enable_thinking=True`. Cấu hình phổ biến dùng rank 16, attention layers `[6, 8, 12, 16]`, một slot ép và hai lượt local KVShare. Seed 42 dùng để phát triển. Các lượt xác nhận ghi seed cụ thể trong `locked.json`. [Cấu hình gốc](../latent-pilot-v7a-generalize.toml)
- **Cặp mới** là một tổ hợp đầu vào giữ riêng. Ở các phép thử giám sát tổng và độ phủ tổng, tách theo cặp không thứ tự, kể cả khi đổi chỗ hai toán hạng hoặc đổi mô-đun. **Toán hạng mới** là giá trị chưa gặp ở vị trí toán hạng. **Mẫu câu mới** giữ nguyên bài toán và đổi cách diễn đạt.
- Tỷ số đúng/tổng trong bảng gộp các lần chấm theo seed khi có nhiều seed. Bootstrap giữ các seed cùng nhau và, ở hai lượt gần nhất, gộp hai cách viết của cùng cặp không thứ tự. Khoảng tin cậy vì vậy phản ánh số cụm bài, với trọng số khác tỷ lệ gộp theo từng đề. Các hàng giữa những pilot khác split hoặc khác lịch cập nhật chỉ dùng để theo dõi tiến trình.
- Báo cáo JSON, dữ liệu split và dự đoán từng bài trong `runs/` là nguồn số liệu. Các artifact này được Git bỏ qua và có trên máy đã chạy. Khi chuyển máy, cần chuyển thư mục run cùng checkpoint và checksum. Tên run sửa hoặc chạy lại trong bảng trỏ đến bản hoàn tất. Các thư mục lượt dừng giữa chừng và smoke chỉ dùng để truy vết kỹ thuật.

### Từ ngoại suy toán hạng đến thử tín hiệu huấn luyện slot

| Phép thử | Kết quả chính | Điểm rút ra |
|---|---|---|
| Một phép, tiền kiểm seed 42 | KVShare 5/66 khi bật loop, 4/66 khi tắt trên phép tính giữ riêng. Probe nhỏ khớp 11/11 bài cộng cố định đã gặp. | Đường cập nhật học được ví dụ đã gặp. Dữ liệu này chưa chứng minh khả năng ngoại suy. [Atomic](../runs/v7a-atomic-seed42-01/report.json) |
| Ngoại suy toán hạng, ba seed | KVShare đạt 33,77% train, 1,52% toán hạng mới trên mẫu câu quen, 6,06% khi đổi cả mẫu câu. Adapter một lượt lần lượt đạt 40,69%, 12,12%, 10,61%. Tắt loop ở cùng checkpoint đạt 9,09% trên nhóm mẫu câu mới. KVShare kém adapter 4,55 điểm phần trăm, CI 95% [−10,61; +1,52]. | Trượt cổng 50% trung bình, 40% mỗi seed và lợi thế ghép cặp dương. LR khóa ở `2e-4` cho KVShare và `1e-3` cho adapter. [Báo cáo](../runs/v7a-generalize-pilot-01/report.json), [cấu hình khóa](../runs/v7a-generalize-pilot-01/locked.json) |
| Chẩn đoán hai split phát triển, xác nhận seed 123 và 2026 | `b0` tự giải 17/17 cặp mới và 21/22 toán hạng mới trong dạng công thức. Đầu đọc tuyến tính tầng 16, adapter một lượt và KVShare đạt lần lượt 2/34, 2/34 và 1/34 cặp mới. Với mẫu mặt đồng hồ, `b0` đạt 0/22 ở trần 256 token vì cả 22 bài chưa đóng thinking, rồi đạt 18/22 ở trần 1.024. | Dạng diễn đạt và ngân sách sinh đều ảnh hưởng đến đối chứng văn bản. Cấu hình được chốt ở 50 bước dựa trên NLL validation của hai split. [Báo cáo](../runs/v7a-diagnose-pilot-01/report.json), [kiểm tra trần token](../runs/v7a-diagnose-pilot-01/text-wording-cap1024.json) |
| Distill hidden state tại `</think>` từ vết tính đúng | Trên cặp mới, ghép đúng đạt 3/51, chỉ nhãn đáp án đạt 4/51. Chênh lệch −1,96 điểm phần trăm, CI 95% [−5,88; 0,00]. Loss căn chỉnh giảm trong dev, trong khi điểm test thấp. | Cosine của vector teacher cùng đáp án chỉ cao hơn khác đáp án khoảng 0,0006–0,0016. Trừ vector trung bình của split làm khoảng cách tăng, tạo giả thuyết về thành phần chung ở vị trí đọc. [Báo cáo](../runs/v7a-distill-pilot-01/report.json), [phân tích teacher](../runs/v7a-distill-pilot-01/teacher-geometry.json) |
| Distill hiệu hidden state có vết đúng trừ vết trống | Cả nhãn đáp án, ghép đúng, và xáo trộn đều đạt 1/54 cặp mới. Cosine của slot đã học với vector đúng và vector xáo trộn đều khoảng 0,855, chênh khoảng 0,0001. | Hiệu vector vẫn mang hướng chung. Đối chứng cuối dùng hoán vị có seed, bảo toàn bộ vector và luôn ghép khác đáp án. [Báo cáo](../runs/v7a-residual-pilot-02/report.json), [audit căn chỉnh](../runs/v7a-residual-pilot-02/alignment-audit.json) |

### Teacher phân biệt vết và chọn đáp án

- **Probe đúng–sai.** Hai vết cùng đề, cùng số token, cùng vị trí `</think>` và chỉ khác một token ở kết quả cuối. Đổi đáp án hai chiều cân bằng tần suất token ứng viên. Tầng 16 trên mod 11 đạt 81,85% cặp mới và 68,64% toán hạng mới, trượt ngưỡng 70%. Tách theo số lần trừ mô-đun cho thấy nhánh không cần trừ đạt 100%, trong đó đáp án trùng tổng xuất hiện ở dòng trước. [Probe gốc](../runs/v7a-trace-probe-01/report.json), [transfer gốc](../runs/v7a-trace-transfer-01/report.json)
- **Probe chỉ trên bài cần trừ.** Tầng 16 đạt 60,29% cặp mới và 51,72% toán hạng mới trên mod 11. Tầng 23 đạt 82,35% và 77,01%. Giữ nguyên hướng tầng 23 khi chuyển sang mod 13 đạt 80,61% với toán hạng 1–10 và 72,52% với toán hạng 11–12. CI 95% nhóm 11–12 là [60,5%; 83,9%]. Đây là tỷ lệ xếp vết đúng cao hơn một vết sai trong cùng đề. [Wrap-only](../runs/v7a-trace-probe-wrap-01/report.json), [transfer mod 13](../runs/v7a-trace-transfer-wrap-01/report.json)
- **Distill điểm đúng–sai thành nhãn mềm.** Hướng tầng 23 đưa đáp án đúng lên đầu trên 16/32 bài train xác nhận. Sau 25 bước chung, slot đạt 4/27 cặp mới khi ghép đúng, 4/27 khi xáo trộn, và 5/27 khi chỉ dùng đáp án. [Xếp hạng teacher](../runs/v7a-trace-distill-pilot-01/confirm/teacher.json), [báo cáo slot](../runs/v7a-trace-distill-pilot-01/report.json)
- **Xếp hạng trực tiếp toàn bộ ứng viên.** Fit trên mod 7/9/12/15 với toán hạng tối đa 10, chọn tầng và regularization trên mod 8/10. Bộ listwise chọn tầng 23, penalty 0,01 và đạt 56/73 trên dev. Trên mod 11, mod 13, và mod 13 với toán hạng 11–12, top-1 của hướng cũ lần lượt là 14/38, 31/78, 5/23. Listwise đạt 18/38, 38/78, 6/23. CI cải thiện chứa 0 ở cả ba nhóm. [Bộ xếp hạng](../runs/v7a-trace-rank-02/report.json), [audit top-3](../runs/v7a-trace-rank-02/ranking-audit.json)
- **Đối chứng văn bản và distillation đáp án.** `b0` tự giải đúng 38/38, 72/78 và 21/23 trên cùng ba nhóm. Trên train của slot, teacher sinh đáp án đúng cho 32/32 bài và phân phối đã căn chỉnh dành trung bình 98,2% xác suất cho đáp án đúng. Sau 25 bước, slot ghép đúng đạt 4/27 cặp mới, bằng xáo trộn và thấp hơn 5/27 của nhãn đáp án. Tín hiệu KL đo được tập trung vào nhãn cuối. [Đối chứng văn bản](../runs/v7a-trace-rank-text-01/report.json), [báo cáo slot](../runs/v7a-text-teacher-pilot-01/report.json), [audit phân phối](../runs/v7a-text-teacher-pilot-01/teacher-distribution-audit.json)

### Giám sát tổng và phép thử độ phủ

Ở lượt giám sát quá trình, đọc tổng `a+b` sau vòng bổ sung thứ nhất và số dư sau vòng thứ hai. Trên 26 đề cặp mới thuộc 14 cặp không thứ tự, gộp ba seed, nhánh đáp án, tổng xáo trộn và tổng đúng lần lượt đạt 10/78, 10/78 và 9/78 số dư đúng. Đầu đọc phân loại tổng đạt 0/78 ở cả ba nhánh. Đầu đọc hồi quy hậu kiểm ở nhánh tổng đúng đọc đúng 25/48 trường hợp có mức tổng đã gặp, và 1/30 khi mức tổng chưa gặp. Cả ba nhánh đều đạt 0/30 số dư đúng ở nhóm tổng chưa gặp. Việc đọc được giá trị bằng hồi quy là bằng chứng về khả năng giải mã, chưa đủ để xác nhận mô hình dùng giá trị đó trong vòng thứ hai. [Báo cáo giám sát tổng](../runs/v7a-process-pilot-02/report.json), [audit đầu đọc](../runs/v7a-process-pilot-02/sum-readout-audit.json)

Lượt độ phủ giữ nguyên các đề kiểm tra để đối chiếu cơ chế. Mỗi tập xác nhận có thêm 15 ví dụ, cân bằng theo mô-đun và việc có toán hạng 0. Tập phủ rộng có đúng ba ví dụ cho mỗi mức tổng 15, 17, 18, 19 và 20. Tập đối chứng bổ sung khối lượng ở các mức đã có. Các tổ hợp giữ riêng vẫn bị loại khỏi train qua mọi mô-đun. Hai tập được so cùng seed, cùng 25 bước đã khóa, với và không có loss tổng. [Độ phủ](../runs/v7a-sum-coverage-pilot-01/confirm/coverage.json), [cấu hình khóa](../runs/v7a-sum-coverage-pilot-01/locked.json)

| Nhánh | Số dư đúng, toàn bộ cặp mới | Số dư đúng, các mức tổng từng thiếu | Đọc đúng tổng ở các mức từng thiếu |
|---|---:|---:|---:|
| Thêm bài ở mức tổng đã gặp, chỉ đáp án | 8/78 | 1/30 | 0/30 |
| Thêm bài ở mức tổng đã gặp, thêm loss tổng | 9/78 | 0/30 | 0/30 |
| Phủ đủ mức tổng, chỉ đáp án | 7/78 | 1/30 | 0/30 |
| Phủ đủ mức tổng, thêm loss tổng | 8/78 | 2/30 | 0/30 |

So theo cụm, nhánh phủ đủ với loss tổng kém đối chứng cùng khối lượng có loss tổng khoảng 1,19 điểm phần trăm, CI 95% [−11,90; +10,71]. Tăng từ 25 đến 150 cập nhật trên dev đưa accuracy train lên 88–92% trong khi NLL cặp mới tăng ở cả bốn nhánh. Ba ví dụ trên mỗi mức tổng đủ để phủ nhãn, nhưng phép thử chưa cho thấy chúng đủ để học cách ghép các toán hạng. Đây là phép đo cơ chế trên bộ đề tái sử dụng. [Báo cáo độ phủ](../runs/v7a-sum-coverage-pilot-01/report.json), [log dev nhánh phủ và loss tổng](../runs/v7a-sum-coverage-pilot-01/develop/coverage-process/training.jsonl)

### Tiếp tục từ đây

1. **Xây tập phát triển có nhiều cặp khác nhau trên mỗi mức tổng.** Phân biệt độ phủ nhãn, số cặp duy nhất trên từng mức và số mẫu diễn đạt. Dùng cùng ngân sách và cùng bộ đề phát triển để so tăng số cặp với tăng số bước. Giữ một bộ xác nhận chưa dùng, tách theo cặp không thứ tự xuyên mô-đun. Kiểm tra riêng cặp mới với tổng đã gặp và tổng thật sự chưa gặp.
2. **Đo việc học phép cộng trước khi tối ưu tiếp vòng lặp.** Giữ đầu đọc hậu kiểm chung giữa các nhánh. Có thể dùng hồi quy hoặc loss có thứ tự cho tổng để chấm sai số số học và ngoại suy giá trị. Chấm riêng tổng, số dư và tỷ lệ cả hai đúng, kèm đường cong train/dev. Nếu tổng đọc tốt hơn mà số dư vẫn thấp, chạy đối chứng cấp tổng đúng để kiểm tra riêng bước lấy dư.
3. **Giữ cổng một phép trước khi chuyển sang chuỗi.** Đóng băng split, seed, quy tắc checkpoint, ngân sách và thước đo trước khi đọc test. Xác nhận lợi thế trên đáp án cuối với đối chứng cùng ngân sách, khoảng tin cậy ghép cặp và báo cáo theo seed. Theo kế hoạch đã phê duyệt, chuỗi còn cần lợi thế ở cả depth 2 và 3. Đường chạy smoke hiện có kiểm tra kỹ thuật ba mức vòng và khối giải tiếp nhận trạng thái đúng. [Chain smoke](../runs/v7a-generalize-smoke-03/chain/report.json)
4. **Bàn giao artifact.** Giữ `locked.json`, manifest, split JSONL, log train, checkpoint `safetensors`, dự đoán và báo cáo theo cùng thư mục run. Xác minh hash trước khi so lại. CUDA preflight của lượt hiện tại kiểm tra parity text với `b0`, gradient hữu hạn, reload chính xác và số lần ghi KV/cập nhật convolution. Suite model thật của lượt độ phủ có 56 test đạt và 2 bỏ qua. [Preflight](../runs/v7a-sum-coverage-pilot-01/preflight/report.json)

Tái lập lượt độ phủ bằng thư mục output mới. Các lệnh cho từng pilot trước nằm trong [README](../README.md#pilot-v7a).

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v7a_sum_coverage \
  --smoke --output runs/v7a-sum-coverage-replay-smoke
HF_HUB_OFFLINE=1 .venv/bin/python -m alrn.latent.v7a_sum_coverage \
  --output runs/v7a-sum-coverage-replay
```

---

## Quyết định triển khai sau tiền kiểm v7 (lịch sử)

**Pilot synthetic một seed đã tách giá trị của vị trí latent khỏi giá trị của block lặp.** Kết quả từ v3–v6 cho thấy KVShare hỗ trợ truy xuất con trỏ và có lúc rút ngắn CoT. Bằng chứng hiện tại về phép tính hợp thành modulo 11 yếu hơn. Chỉ mở rộng sang ba seed, nén CoT và GRPO theo thứ tự các cổng bên dưới.

### Pilot v7a seed 42 đã hoàn tất

Pilot ở `alrn/latent/v7a.py` huấn luyện 384 mẫu, 24 bước optimizer cho mỗi nhánh học được. Chấm constrained `multi` trên 240 validation, 300 test và 600 OOD. Backbone đóng băng và renderer bật thinking. Bốn tầng `[6, 8, 12, 16]` thực hiện hai lượt bổ sung cho cả local và block tại đúng một slot. Block chạy sau tầng 16 và đọc K/V lượt đầu. Kiến trúc block và local giữ cùng số tham số adapter và số lượt attention bổ sung.

| Nhánh | Pointer 5 | Pointer 6 | Mod 11 depth 5 | Mod 11 depth 6 |
| --- | ---: | ---: | ---: | ---: |
| b0 | 4,67% | 2,67% | 9,33% | 10,00% |
| Slot embedding tĩnh | 5,33% | 5,33% | 15,33% | 4,00% |
| Slot continuous feedback | 3,33% | 5,33% | 9,33% | 10,67% |
| Feedback + B3 tại slot | 6,00% | 8,00% | 6,67% | 8,00% |
| Feedback + local KVShare | 5,33% | 6,00% | 8,00% | 12,67% |
| Feedback + block KVShare | 3,33% | 7,33% | 7,33% | 13,33% |

Mỗi ô có 150 bài. Với mod 11, block trừ local là −0,67 điểm phần trăm tại depth 5 (CI 95% [−6,67; +5,33]) và +0,67 tại depth 6 (CI [−5,33; +7,33]). Continuous feedback cao hơn embedding tĩnh tại depth 6, trong khi điểm ước lượng tại depth 5 thấp hơn. Chưa có cải thiện nhất quán qua độ sâu. Peak PyTorch allocated của pilot là 3.339 MiB khi làm tròn lên.

**Quyết định sàng lọc.** Giữ v7a ở mức prototype kỹ thuật. Tiêu chí accuracy H10 chưa đạt trong lần chạy 384 mẫu. Cấu hình cố định hai vòng và chỉ giám sát đáp án plus EOS, do đó chưa đánh giá hiệu quả của curriculum trạng thái trung gian hoặc ba seed. Thử nghiệm synthetic tiếp theo có giá trị phân biệt là thêm cùng tín hiệu trạng thái trung gian đã xác minh cho B3, local và block, chọn cấu hình trên dev, rồi chấm `multi` trên holdout không có gợi ý. Hoãn mở v7b/v7c theo cổng đã định.

Checkpoint, manifest, log train theo nhánh, kết quả từng bài và báo cáo ghép cặp nằm trong `runs/v7a-seed42-01/`. CI được bootstrap theo ID trong từng độ sâu với 10.000 lượt lấy mẫu và một seed huấn luyện. Timing ghi nối tiếp từng nhánh trên đường chấm đáp án cưỡng bức, dùng để chẩn đoán. Benchmark latency ghép cặp, tách depth/template và xác nhận ba seed vẫn nằm ở bước xác nhận.

### Thử curriculum với loss trạng thái bước đầu

Lần chạy `runs/v7a-state-seed42-02/` dùng seed 42, 384 mẫu và 24 cập nhật cho mỗi nhánh. B3, local KVShare và block KVShare đều học theo cùng thứ tự một bước, hai bước rồi trộn depth 2–4. Mỗi kiến trúc có một nhánh chỉ dùng đáp án cuối và một nhánh thêm loss trạng thái bước đầu qua LM head đóng băng. Nhánh tắt loop dùng cùng checkpoint và cùng slot. Validation, test và OOD có 120 mẫu mỗi split. Bảng chỉ lấy 60 bài mod 11 OOD, chia đều depth 5 và 6.

| Nhánh | Đúng trạng thái bước đầu | Đúng đáp án cuối |
| --- | ---: | ---: |
| B3 chỉ đáp án | 11,7% | 10,0% |
| B3 thêm loss trạng thái | 11,7% | 13,3% |
| Local chỉ đáp án | 13,3% | 15,0% |
| Local thêm loss trạng thái | 8,3% | 6,7% |
| Local cùng checkpoint, tắt loop | 0,0% | 15,0% |
| Block chỉ đáp án | 5,0% | 11,7% |
| Block thêm loss trạng thái | 1,7% | 10,0% |
| Block cùng checkpoint, tắt loop | 3,3% | 15,0% |

Thêm loss trạng thái với LM head đóng băng ở cấu hình này chưa cải thiện kết quả local hoặc block. Các CI 95% của chênh lệch `-state` và `-final` trên local và block đều chứa 0 ở từng độ sâu. Khi tắt loop, điểm tổng trên 60 bài tăng ở cả hai checkpoint `-state`. CI của chênh lệch bật/tắt từng độ sâu cũng chứa 0. Phép đo trạng thái của nhánh tắt loop lấy hidden state ở tầng cuối của cụm thử nghiệm, vì nhánh đó không có đầu ra sau lượt lặp thứ nhất. H10 chưa đạt. Một phép thử chẩn đoán tiếp theo là fit đầu đọc trạng thái nhỏ trên hidden state rồi chấm một bước trên dev, để phân biệt giới hạn của đầu đọc từ vựng đóng băng và giới hạn biểu diễn của loop.

### Thử thay một bước reasoning bằng một slot latent

`runs/v7a-compress-seed42-01/` ghi một pilot mod 11 depth 2–3 với 384 bài train, 24 cập nhật, 80 bài validation và 100 bài test. Local KVShare chạy hai lượt bổ sung trên một slot. Đầu đọc tuyến tính 11 lớp học trạng thái đúng sau lượt đầu, song song với loss đáp án cuối và EOS. Dòng trạng thái bằng chữ chiếm 10 vị trí. Phép thử ép vị trí latent và thẻ đóng thinking, nên số vị trí đo độ dài của đoạn thay thế trong thiết kế.

| Cấu hình chấm | Validation | Test |
| --- | ---: | ---: |
| Backbone trả lời trực tiếp | 9/80 | 7/100 |
| Dòng trạng thái do backbone dự đoán | 10/80 | 5/100 |
| Dòng trạng thái đúng | 7/80 | 5/100 |
| Một slot latent, tắt loop | 9/80 | 7/100 |
| Một slot latent, bật loop | 7/80 | 10/100 |

Bật loop hơn tắt loop 3 điểm phần trăm trên test (CI 95% [−5; +11]) và thấp hơn 2,5 điểm trên validation (CI [−12,5; +7,5]). Đầu đọc tại slot bật loop đạt 7/80 trên validation và 8/100 trên test. Đối chứng dùng dòng trạng thái đúng cũng chưa cải thiện đáp án so với backbone trả lời trực tiếp. Vì vậy phép thử hiện chưa xác nhận loop thay thế được một bước reasoning hữu ích. Trước khi thử trên CoT tự sinh, cần xác lập đối chứng dương bằng cách huấn luyện đường trả lời tiếp từ một trạng thái được cung cấp, xác nhận nó giải được phần bài còn lại, rồi kiểm tra latent có truyền được thông tin tương đương. Chưa đo khả năng tự dừng, giảm thinking token khi sinh tự do hay latency.

### Huấn luyện khối giải tiếp và thay trạng thái đầu bằng latent

`alrn/latent/v7a_continue.py` huấn luyện một khối chuyển dùng chung trên 363 bộ (trạng thái, phép toán, toán hạng) của mod 11. Các phép một bước đều nằm trong bảng train. Validation và test kiểm tra ghép nhiều phép trên các đề giữ riêng. Cả hai nhánh nhận danh sách phép còn lại theo thứ tự do bộ sinh cung cấp. Đối chứng nhận trạng thái đúng sau bước đầu. Nhánh latent nhận phân phối 11 trạng thái từ LFM3 với local KVShare. Khối chuyển đóng băng khi huấn luyện adapter, slot và đầu đọc LFM3 bằng loss trạng thái bước đầu và loss đáp án cuối.

| Cấu hình | Validation | Test |
| --- | ---: | ---: |
| Trạng thái đầu đúng, cả hai lần chạy | 80/80 | 100/100 |
| Lượt 1, đưa vector mềm trực tiếp vào khối chuyển | 7/80 | 6/100 |
| Lượt 1, cùng checkpoint nhưng tắt loop | 10/80 | 5/100 |
| Lượt 2, truyền xác suất qua từng phép chuyển | 9/80 | 8/100 |
| Lượt 2, cùng checkpoint nhưng tắt loop | 9/80 | 8/100 |

Hai lần đều dùng seed 42, 384 bài LFM3 train và 24 cập nhật. Lượt 2 áp dụng phép chuyển đã học cho từng trạng thái rời rạc, sau đó cộng theo xác suất của trạng thái đầu vào. Khi đổi trạng thái đúng thành giá trị kế tiếp modulo 11, đầu ra đối chứng đổi trên 180/180 bài. Đầu đọc ở lượt 2 chỉ dự đoán đúng trạng thái bước đầu trên 8/100 bài test, bằng nhánh tắt loop. Nút thắt quan sát được nằm ở việc LFM3 tạo trạng thái bước đầu. Kết quả chưa đo khả năng tự chọn phép toán, tự dừng hay giảm thinking. Các artifact nằm tại `runs/v7a-continue-seed42-01/` và `runs/v7a-continue-seed42-02/`.

### Huấn luyện riêng phép tính đầu tiên

`alrn/latent/v7a_atomic.py` chia 330 bộ (trạng thái, phép, toán hạng khác 0) thành 198 train, 66 validation và 66 test trước khi tạo câu hỏi. Train có hai mẫu diễn đạt, validation và test dùng mẫu thứ ba. Với seed 42, chạy 12 epoch và chọn epoch 3 theo validation. Backbone giữ đóng băng. Loss chỉ giám sát trạng thái sau một phép. Cả hai phép chấm bật/tắt loop dùng cùng checkpoint và slot.

| Phép đo | Bật local KVShare | Tắt local KVShare |
| --- | ---: | ---: |
| Phép đầu, validation | 7/66 | 5/66 |
| Phép đầu, test | 5/66 | 4/66 |
| Đáp án chuỗi với phép đầu thuộc tập test | 1/22 | 0/22 |

Chênh lệch bật/tắt trên test một phép là +1,52 điểm phần trăm (CI 95% [−4,55; +7,58]). Khối giải tiếp đạt 22/22 khi được cấp trạng thái bước đầu đúng. Chấm lại cùng checkpoint với hai mẫu câu đã dùng lúc train cho kết quả 7/66 và 6/66 trên các bộ test. Ngay trên 198 bộ train, checkpoint được chọn chỉ đúng 21 và 22 bài theo hai mẫu đó. Lỗi đổi mẫu câu chưa giải thích được kết quả thấp. Thiết lập hiện tại chưa học vững phép tính đầu tiên ngay trên dữ liệu đã gặp.

Kết quả, checkpoint và log nằm trong `runs/v7a-atomic-seed42-01/`. Phép chẩn đoán mẫu câu dùng `runs/v7a-atomic-logs/template_probe.py`. Một probe riêng train lặp lại 11 bài cộng 3 với cùng mẫu câu và LR 0,001. Bật loop đạt 11/11 trên chính tập train sau 40 bước. Sau 80 bước, bật loop giữ 11/11 và tắt loop đạt 7/11. Kết quả này xác nhận đường cập nhật tham số có thể học tập nhỏ. Phép thử tiếp theo cần tách ngoại suy toán hạng khỏi đổi toán tử, rồi so cùng ngân sách với một đường chỉ có adapter không lặp. Chưa mở pha nén thinking.

### Kết quả chạy lại và thử nghiệm mới

Bộ test CPU hoàn tất với **31 pass, 3 skip**. Tại baseline `af988fd`, trên RTX 5060 Ti với checkpoint LFM3 BF16 đã ghim trong cấu hình, bộ test CUDA hoàn tất với **32 pass, 2 skip**. Test full-model KVShare giữ argmax khi so prefill + decode với forward toàn chuỗi trên các cấu hình đang có. Hai skip là GRPO recovery cần môi trường TRL và resume replay dành cho CPU.

Thử nghiệm hậu kiểm chấm lại `multi` trên cùng ID trong 7 mức loop `T=0..6` của mỗi checkpoint `alrn_kvshare`. Mỗi cột gồm 150 bài OOD × 3 seed, tức 450 kết quả trên 150 bài riêng biệt. Mỗi ô ghi **fixed T tốt nhất / đúng ở ít nhất một T**. Số thứ hai trong mỗi ô dùng nhãn đáp án để chọn T sau khi chấm và chỉ là trần trên các dự đoán đã lưu.

| Checkpoint | Pointer 5 | Pointer 6 | Mod 11 depth 5 | Mod 11 depth 6 |
| --- | ---: | ---: | ---: | ---: |
| v4 | 31,11% / 48,67% | 19,78% / 30,00% | 10,67% / 28,89% | 10,89% / 32,00% |
| v5 | 19,78% / 30,89% | 9,33% / 16,67% | 9,33% / 19,56% | 10,67% / 24,00% |
| v6 | 25,33% / 45,11% | 13,56% / 24,44% | 10,44% / 33,11% | 10,67% / 36,89% |
| v6b đã route | 11,11% | 2,44% | 8,00% | 11,78% |

Khoảng cách fixed T và v6b cho thấy router còn dư địa trên pointer. Với mod 11, ngay cả phương án dùng nhãn để chọn T tốt nhất cũng ở dưới ngưỡng H10 40% cho cả hai độ sâu. Chỉ số `state` trong báo cáo là chấm một trạng thái trung gian. Kết luận về hợp thành phải dựa vào `multi` không có trạng thái xác minh cho sẵn. Tập `test` hiện chỉ có depth 2–4. Depth 5–6 thuộc riêng `ood`, đồng thời đổi template.

Một probe CUDA mới đưa **last hidden state** của prefix vào một vị trí qua `inputs_embeds` trên frozen `b0` rồi decode tiếp một token text cố định. Giữ `enable_thinking=True` qua renderer hiện có. Cả vị trí feedback và đối chứng embedding tĩnh đều cho cache dài 29 vị trí, argmax khớp forward toàn chuỗi và max logit delta 0,25 trong dung sai BF16 hiện có. Logit token text tiếp theo thay đổi tối đa 7,4375 khi thay embedding tĩnh bằng feedback. Kết quả xác nhận đường truyền hidden-state khả thi với cache trong ca này. Chất lượng suy luận, vị trí latent tự sinh và cache của block lặp vẫn cần thử nghiệm riêng.

### Thiết kế thử nghiệm kế tiếp

1. **Smoke một seed, dữ liệu synthetic.** Giữ frozen backbone, seed 42, tập mẫu, ngân sách optimizer và cách chấm như nhau. Dùng một slot được ép tại ranh giới sau prompt. So embedding tĩnh và continuous feedback cùng số slot, cộng đối chứng hiện có `b3` và local KVShare. Thêm một đối chứng `b3` hoặc local KVShare huấn luyện với cùng curriculum trạng thái trung gian nếu ứng viên dùng curriculum. Dùng seed 42 để sàng lọc và khóa cấu hình trên dev trước khi xem holdout.
2. **Thêm cross-layer recurrence như một ablation.** So slot có và không có recurrence, rồi so local và block với cùng layer-pass và số slot. Chạy block attention-only sau output layer 16, trước layer 17, dùng lại K/V theo từng layer và mask/RoPE đúng vị trí. Lớp chạy sau 16 là đường ghi thông tin đã tinh chỉnh vào cache cho token sau. Với v7a ban đầu, ép slot ở bước decode riêng, dùng cùng cách xếp lịch khi train và eval. Thiết kế prefill một lần trên chuỗi có latent nằm giữa cần chứng minh parity riêng vì K/V các lớp chạy sau block phụ thuộc vào các vị trí latent trước đó.
3. **Kiểm thử trước khi train dài.** Chuỗi toàn text phải giữ parity b0 với cùng lịch chạy. Kiểm số lần ghi K/V và short-conv trên mỗi vị trí, snapshot cache trước/sau phần extra loop và chạy nhiều bước decode sau latent. So các trạng thái conv ở ranh giới tương đương vì lớp sau điểm ghép nhận hidden state đã đổi. Alias cache cần được kiểm bằng giá trị tensor và số lượt cập nhật, bên cạnh độ dài chuỗi.
4. **Đánh giá đóng băng theo từng độ sâu.** Tạo dev tách riêng các trục depth và template để chẩn đoán, giữ OOD xác nhận độc lập. Báo `multi` từng nhóm depth 5 và 6, đối chiếu v4 và chọn T trên dev. Với ba seed, báo kết quả riêng từng seed và bootstrap ghép cặp theo ID bài, giữ ba kết quả seed của cùng một bài trong cùng mẫu bootstrap. Với latency, đo prefill, decode, tổng thời gian trên toàn tập và trên `both_correct`, warm-up và xen kẽ thứ tự chạy, cùng GPU, dtype, prompt và cap. Mức 5% trong H10 là dung sai vận hành được đề xuất cho chuỗi text, cần khóa trước phép đo.
5. **CoT rồi mới đến RL.** Theo Coconut, slot liên tiếp lấy hidden state của vị trí trước; pause embedding tĩnh là đối chứng. Dùng teacher CoT đã kiểm chứng đáp án từ tập train, bảo vệ thẻ và đáp án bằng loss tại đúng vị trí khớp cặp. Test can thiệp thay feedback bằng embedding tĩnh ở cùng số bước để đo giá trị thông tin riêng của feedback. Với GRPO, giữ MATH-500 và BBH đánh giá ngoài train và reward calibration. So với cả checkpoint SFT trước RL và b0. Báo tỷ lệ nhóm có lẫn đúng/sai riêng với tỷ lệ nhóm có reward variance vì phạt chiều dài có thể tạo variance ngay cả khi cả nhóm đúng.

### Prior art và lựa chọn áp dụng

- Coconut cung cấp code thay token latent bằng final hidden state trước đó và curriculum thay dần CoT. Tái sử dụng mẫu feedback, lịch chuyển giai đoạn và đối chứng độ dài. V7 vẫn phải tự đo hiệu quả trên LFM3 đóng băng. [Mã Coconut](https://github.com/facebookresearch/coconut/blob/main/coconut.py)
- Pause Tokens cung cấp đối chứng embedding tĩnh với cùng số vị trí và compute. [Goyal et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/76917808731dae9e6d62c2a7a6afb542-Abstract-Conference.html)
- Huginn xác lập block lặp làm trục tăng compute. UpLoop dùng lặp cục bộ để giữ phân cấp biểu diễn pretrained, nên cần giữ local KVShare làm đối chứng cho phép nhảy từ 16 về 6. [Huginn](https://arxiv.org/abs/2502.05171), [UpLoop](https://arxiv.org/abs/2610.25004)
- Mã LFM3 cho thấy short convolution có state phụ thuộc vị trí theo thời gian. Tham chiếu kỹ thuật khi thử snapshot/read-only cần lấy từ checkpoint đã ghim. [Mã LFM3 tại revision dùng trong pilot](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/1da06bec6a819da10b54c67e5c90972b46d81871/modeling_lfm3.py)

### Tái lập tiền kiểm

Script và log thử nghiệm cục bộ nằm trong `runs/v7-preflight/` (thư mục runs được Git ignore). Chạy ở repo root.

```bash
.venv/bin/python runs/v7-preflight/oracle.py
PYTHONPATH=. HF_HUB_OFFLINE=1 .venv/bin/python runs/v7-preflight/feedback.py
ALRN_TEST_CUDA=1 ALRN_FULL_MODEL=1 HF_HUB_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -v
```

---

## 1. Đánh giá tổng hợp các phiên bản `v3` -> `v6b`

### 1.1 Bảng đối chiếu kết quả thực nghiệm

Tất cả các phiên bản đều dùng backbone đóng băng `LiquidAI/LFM3-1.7B`, gắn adapter LoRA/gated (`rank = 16`) tại các attention layers `[6, 8, 12, 16]`, tập huấn luyện `train_samples = 8192`, `data_seed = 7217`, `state_modulus = 11`, `seeds = [42, 123, 2026]`, `bootstrap_draws = 10000`.

| Phiên bản | Cơ chế cốt lõi | OOD Pointer / State Accuracy | CoT Accuracy & Thinking Tokens (vs `b0`) | Wall-Clock Latency | Hạn chế chính |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`v3` (`T=1`)** | Fixed 1 extra loop trên từng layer `[6, 8, 12, 16]`, KVShare `1x` cache | OOD `state`: `alrn_kvshare=70.67%` (vs `alrn_mlp=64.56%`, `identity=82.33%`, `b0=5.67%`, `b3=88.33%`); `kvshare - mlp = +6.11%` `CI=[+4.56%, +7.72%]` | 3-seed (`n=744`): `+5.65%` `CI=[+2.82%, +8.60%]`, `W/L=53/11`. `both_correct (n=634)`: `-25.2%` med thinking (`241.5` vs `323.0`). OOD (`n=144`): `91.7/97.9/100.0%` vs `72.9%` (`+23.61%`), `-60.5%` med tok (`490` vs `1242`) | `-1.45s/problem` tổng thể `CI=[-2.12, -0.83]`; OOD `-8.25s` | Chỉ cố định `T=1`, chưa mở rộng chiều sâu suy luận nhiều bước (`multi-hop`, `mod 11`). |
| **`v4` (`T<=3`, matched)** | Huấn luyện matched discrete hop (`max_extra_loops=3`), `anchor_kl_weight=0.25` (WikiText) | `loop-scaling`: `pointer:5 (ood)` `T=4: 31.11%` (vs `b3=13.11%`); `pointer:6 (ood)` `T=6: 19.78%` (vs `b3=6.89%`, `identity@6=10.44%`). `kvshare(T=4) - b3 = +13.22%` `CI=[+9.56%, +16.89%]` | Seed 42 (`n=124`): Tại `T=1`, `+6.45%` (`gsm=92.0%`, `svamp=94.0%`, `ood=100.0%`), `-26.7%` tok (`244` vs `333`). Tại `T=3`: tụt xuống `-4.84%` (`gsm=82.0%`, 3 `invalid_answer`, `ood=70.8%`) | `T=1`: `-1.22s/problem`; `T=3`: **`+1.09s/problem` chậm hơn** | (1) `state:5,6 (mod 11)` ở mức đoán mò `6.4% - 10.9%` (chance `9.09%`); (2) Ép `T=3` cố định làm hỏng CoT text và tăng latency; (3) Early-exit theo entropy thất bại (`pointer:4..6` tại `T=1` cho `acc=0.0%` nhưng `vocab_maxp=0.821-0.902`). |
| **`v5` (`state_gated`)** | Cổng dừng mềm theo trạng thái + overshoot `T in [need, 4]`, `anchor_beta_weight=0.05` | Tại `T=4`: OOD `state=86.33%` (phẳng tới `T=6: 85.39%`); `test multi=49.89%` (`p2=90.0%, p3=80.0%, p4=50.7%`). Nhưng ngoại suy giảm một nửa vs v4: `pointer:5` đỉnh `19.78% (T=6)`, `pointer:6` `9.33% (T=6)` | Tại `T=4`: Seed `42` (`0/12` `gsm_free`, `0/12` `ood_free`) và `123` (`5/12` `gsm_free`, `0/12` `ood_free`) sập vì `invalid_thinking`. Seed `2026`: `gsm=90.0%`, `svamp=92.0%`, `ood=95.8%`, `-27.7%` thinking tok | Seed `2026` (`both_correct`): **`+1.19s/problem` chậm hơn** (`+1.57s` trên `gsm_test`), dù `b3` nhanh hơn `-2.94s` | WikiText-only KL anchor không bảo vệ cấu trúc `<think>...</think>`, dẫn tới collapse trên 2/3 seeds khi chạy loop; soft-gating không bỏ qua tính toán thực tế trên token text nên tốn FLOPs trên mọi token. |
| **`v6` (`LoopRouter` + Dual KL)** | `LoopRouter` tại Layer 6 + discrete-hop v4 + Dual KL Anchor (WikiText + `<think>` CoT) | `v6` fixed-`T`: `pointer:5 (T=4)=25.33%`, `pointer:6 (T=4)=13.56%`, `test pointer:3 (T=2)=76.67%`. `v6` auto-routed gốc sập (`test multi=10.89%`, `ood state=61.00%`) | `cot-eval` (`mean_T=0.96`, 3 seeds `372` rollouts): **`0 invalid_thinking`**, `gsm=88.7%`, `svamp=93.3%`, `ood=93.0%` (`+22.22%` vs `b0`). **Nhưng** `gsm_test` thinking tokens quay về gần `b0` (`342` vs `353` tok) | OOD `-4.31s`; nhưng mất nén token trên GSM8K (`342` vs `353`) | Hai lỗi trong `v6`: `cot_anchor` dùng `target_extra=0` đè bẹp `extra_head`, và per-token `k=0` làm lệch KV cache trong prompt; `cot_anchor` KL (`0.25`) giữ nguyên độ dài thinking của `b0`. |
| **`v6b` (Sequence Router Calibration)** | Calibrate sequence-level router hậu kỳ trên checkpoint `v6` (giữ nguyên adapter weights) | `anchor_wiki=100.0% (T=0)`, `anchor_cot=99.93% (T=1)`, `ood_state=100.0% (T=1)` (`66.33%` acc). `test multi` tăng `10.89% -> 27.22%` (`p2=70.00%, p3=30.67%, p4=24.00%`). Nhưng OOD `pointer:6` bị route nhầm `T=1` trên `74/150` (~50%) mẫu, làm `p5=11.11%`, `p6=2.44%` | (Chưa chạy lại `cot-eval` riêng sau calibration router chọn `T` ở cấp sequence nên số liệu CoT của v6 chưa xác nhận hành vi v6b) | Không tốn thêm loop trên WikiText (`mean_T=0.000`) | Probe tuyến tính trên hidden state Layer 6 không tổng quát hóa qua held-out OOD prompt templates và chiều dài prompt mới (`74/150` `pointer:6` bị phân loại thành 1-hop). |

### 1.2 Những gì đã chứng minh vững chắc vs Những gì chưa đạt

**Đã chứng minh:**
1. **`KVShare` 1x cache hoạt động chuẩn xác trên phần cứng và cho hiệu quả vượt trội MLP:** Kiểm thử CUDA trên `LiquidAI/LFM3-1.7B` BF16 khẳng định cache equivalence (`argmax_eq=True`, bộ nhớ KV `1x`). Trên tác vụ đa bước có cấu trúc, `alrn_kvshare` vượt `alrn_mlp` (`+6.11%` ở `v3`) và vượt `b3` (`+13.22%` ở `v4`, `+9.11%` ở `v6` trên `ood_pointer`).
2. **Overshoot / State-gated giúp ổn định theo chiều sâu nhưng chưa tự động hóa được ở ngoài phân phối:** `v5` giữ `ood state` phẳng từ `T=4 (86.33%)` tới `T=6 (85.39%)`, chứng tỏ cơ chế dừng mềm kiểm soát được trạng thái, nhưng cái giá phải trả là khả năng ngoại suy `pointer:5..6` giảm một nửa và sập `<think>` nếu thiếu CoT anchor.
3. **Dual KL Anchor (WikiText + CoT `<think>`) đi kèm với việc không quan sát thấy lỗi format (`0 invalid_thinking` trên 372 rollouts ở `v6`).**

**Chưa đạt (Khoảng trống cốt lõi trước khi vào v7):**
1. **Chưa giải được bài toán tổng hợp đa bước (`mod 11` / compositional arithmetic):** `state:5, 6 (mod 11 multi)` vẫn chỉ đạt `6.4% - 10.9%` (bằng mức đoán ngẫu nhiên `1/11 = 9.09%`).
2. **Chưa có cơ chế vừa tăng độ sâu tư duy vừa nén thinking tokens thực chất:** Khi chưa có CoT KL (`v3`, `v4` `T=1`, `v5` seed 2026), CoT ngắn đi `-25%` đến `-46%`; nhưng khi thêm `cot_anchor` KL để cứu format (`v6`), độ dài CoT quay về `342 vs 353` tokens.
3. **Chưa đạt được tốc độ thực tế khi chạy nhiều loop (`T >= 3`):** Ở cả `v4 (T=3)` và `v5 (T=4)`, thời gian suy luận bị chậm đi `+1.09s` đến `+1.57s/problem` vì mọi token đều phải chạy qua vòng lặp.

---

## 2. Bốn giả thuyết giải thích kết quả v3–v6b

### Root Cause 1: Vòng lặp độc lập từng layer (`1-layer local loop`) thiếu chiều sâu tổng hợp
Trong `v3–v6`, mỗi layer trong `[6, 8, 12, 16]` lặp **độc lập bên trong chính nó** rồi mới truyền hidden state lên layer kế tiếp.
- **Hệ quả:** Kiểu lặp này thực chất chỉ tăng số lần tra cứu (attention readout) trên cùng một không gian biểu diễn tầng nông — phù hợp cho chuỗi truy xuất con trỏ (`pointer` hop), nhưng không tạo ra chu trình biến đổi nối tiếp nhiều lớp cho phép tính số học liên hoàn (`state:5, 6` `mod 11`).
- **Ràng buộc phần cứng LFM3:** Trong LFM3, các layer nằm xen kẽ giữa 6 và 16 là kiến trúc lai (`attention` + `conv`/short-conv). Nếu lặp chéo nhiều layer một cách ngây thơ qua các `conv` layer, trạng thái `conv` cache của bước thời gian `t` sẽ bị ghi đè/nhiễu bởi bước lặp `k >= 1`. Do đó, thiết kế cross-layer recurrence phải giữ tính toàn vẹn cache của các khối hybrid.

### Root Cause 2: Nhầm lẫn giữa "rút ngắn format CoT" của `b3` và "nội hóa tư duy (CoT internalization)"
Trong `v4` và `v5`, `b3` nén được `-37%` đến `-46%` thinking tokens trên `gsm_test`, nhưng không hề có vòng lặp KVShare sâu hơn. Thực chất `b3` chỉ học một **confidence/format shortcut**: đóng thẻ `</think>` sớm khi bài toán dễ đoán.
- Khi `v6` thêm `cot_anchor` KL (`weight=0.25`) trên các token CoT của mô hình gốc `b0`, hàm mất mát trực tiếp **phạt mô hình nếu xác suất phát sinh từng token `<think>` khác với `b0`** -> triệt tiêu luôn việc rút ngắn CoT (`342` vs `353` tokens).
- **Kết luận:** Không thể dùng `cot_anchor` KL lên phần thân suy nghĩ bị nén nếu muốn giảm thinking tokens. Mô hình cần được huấn luyện để **thay thế các bước CoT trung gian bằng biểu diễn ẩn liên hoàn (latent thought tokens)**, chỉ giữ KL anchor ở tầng bảo toàn ngôn ngữ/format biên (`<think>`, `</think>`, câu trả lời cuối và WikiText).

### Root Cause 3: Chạy loop đồng loạt trên mọi token (`Uniform Per-Token Compute`) phá hỏng latency và gây nhiễu
Phân bố token theo vai trò trong `<think>...</think>` chưa được đo.
- Chạy `T=3..4` vòng lặp trên những token này có thể dư thừa và làm tăng số lượt chạy các toán tử trong các layer mục tiêu, khiến `v4 (T=3)` chậm `+1.09s` và `v5 (T=4)` chậm `+1.19s/problem`.
- Tệ hơn, như quan sát ở `v4`, các bước lặp trung gian trên bài toán khó có `vocab_maxp = 0.821 - 0.902` nhưng `acc = 0.0%` (tự tin sai), nên mọi heuristic early-exit dựa trên entropy/softmax xác suất từ vựng đều thất bại hoàn toàn.
- Khi `LoopRouter` ở `v6b` cố phân loại độ sâu `T` ngay từ prompt prefix (trước khi sinh `<think>`), nó sập dưới dịch chuyển mẫu câu OOD (`74/150` mẫu `pointer:6` bị phân loại thành `T=1`).

### Root Cause 4: Bão hòa tín hiệu thưởng trên GSM8K khi thăm dò GRPO
Trong probe GRPO của `v3` (`32` prompt GSM8K), `alrn_kvshare` đã giải đúng `4/4` ở `25/32` prompt (`88.3%` tổng thể), chỉ còn `5/32` nhóm có độ phân tán (`mixed groups`). Khi nhóm rollout có phần thưởng gần như bằng nhau (`all-1`), gradient advantage của GRPO suy biến thành `0` hoặc chỉ tối ưu chiều dài một cách mù quáng, không ép mô hình phải tận dụng vòng lặp sâu để giải bài khó hơn.

---

## 3. Kiến trúc mục tiêu `v7` & Lộ trình 3 Giai đoạn (`v7a` -> `v7b` -> `v7c`)

Để đạt đồng thời **3 mục tiêu**: *(1) giải được bài toán tổng hợp đa bước (`mod 11`, logic nhiều tầng)*, *(2) giảm thực chất thinking tokens mà giữ/tăng độ chính xác*, và *(3) giảm wall-clock latency*, `v7` thực hiện dịch chuyển kiến trúc theo sơ đồ sau:

```mermaid
flowchart LR
    V6["v6b: Per-Token 1-Layer Loop + External Router"] --> V7A["v7a: Cross-Layer Block-Recurrent KVShare + Conditional &lt;latent&gt; Compute"]
    V7A --> V7B["v7b: Progressive CoT Internalization (iCoT / Coconut Curriculum)"]
    V7B --> V7C["v7c: Hard-Benchmark GRPO (Asymmetric Text vs Latent Length Penalty)"]
```

*(Lưu ý biểu diễn nguyên lý trên sơ đồ: nhãn khối dùng ký tự ASCII thuần để đảm bảo tương thích parser).*

```mermaid
flowchart TD
    T["Input / Generated Token"] --> Check{"Token == '&lt;latent&gt;' or force_latent?"}
    Check -- "No (Text Token)" --> Fast["Exact b0 Fast Path (T = 0, Bypass Adapters)"]
    Check -- "Yes (Latent Step)" --> Block["Cross-Layer Recurrent Block (Attention [6, 8, 12, 16])"]
    Block --> Loop{"k &lt; T_loop?"}
    Loop -- "Yes (KVShare 1x Cache)" --> Block
    Loop -- "No" --> Head["Autoregressive Next-Token Decision: emit '&lt;latent&gt;' or Text / '&lt;/think&gt;'"]
```

---

### Giai đoạn 1 (`v7a`): Cross-Layer Block-Recurrent `KVShare` + Conditional `<latent>` Compute

Mục tiêu của `v7a` là **sửa đúng hai khiếm khuyết cấu trúc từ `v3–v6b`**: thay thế local 1-layer loop bằng cross-layer block recurrence để tạo chiều sâu tính toán thật (`mod 11`), và giới hạn vòng lặp chỉ chạy trên token đặc biệt `<latent>` để xóa bỏ triệt để độ trễ trên text token cũng như nhu cầu dùng bộ định tuyến dự đoán trước độ sâu trên prompt.

1. **Cross-Layer Block-Recurrent `KVShare` (bảo toàn Hybrid Cache của LFM3):**
   - Trong Pass 1 (`k = 0`), toàn bộ mô hình chạy forward bình thường qua cả `conv` layers và `attention` layers; KV cache ở các attention layers `[6, 8, 12, 16]` được lưu lại duy nhất một lần (`1x` KV cache, không ghi thêm khi lặp `k >= 1`).
   - Trong các bước lặp `k = 1 .. T_loop`, hidden state sau layer `16` được chiếu qua residual block adapter (hoặc quay vòng lại đầu block `[6 -> 8 -> 12 -> 16]`).
   - **Quy tắc bất biến cho LFM3 hybrid layers:** Ở `k >= 1`, để không làm hỏng `conv` state cache vốn chỉ được cập nhật mỗi token một lần theo chiều thời gian, có 2 phương án kỹ thuật cần kiểm chứng trực tiếp bằng cache-equivalence unit test:
     - *Phương án ưu tiên (`attention-only stack`):* Ở `k >= 1`, hidden state chỉ chạy nối tiếp qua các attention layers `[6, 8, 12, 16]` (dùng lại K/V Pass 1 với `KVShare`), bỏ qua các `conv` layers xen kẽ trong vòng lặp. Điều này biến 4 attention layers thành một khối Transformer recurrent sâu `4 * (T_loop + 1)` layers hiệu dụng mà `conv` cache không bao giờ bị xáo trộn.
     - *Phương án dự phòng (`snapshot conv state`):* Chạy đầy đủ khối `[6..16]` với snapshot/read-only `conv` state ở `k >= 1` nếu bỏ qua `conv` giữa `[6..16]` làm lệch phân phối hidden state quá mạnh (sẽ quyết định tại Go/No-Go `H10`).

2. **Token đặc biệt `<latent>` & Conditional Compute (Thay thế `LoopRouter` ngoại lai):**
   - Thêm `<latent>` vào tokenizer (hoặc tận dụng reserved special token của LFM3 để không phá embedding table đóng băng, chỉ mở khóa embedding + lm_head row cho `<latent>` hoặc ghép continuous hidden feedback theo kiểu Coconut/Pause-token).
   - **Trên text token thông thường:** Bỏ qua extra recurrence tại vị trí này. Chỉ kiểm tra parity với `b0` trên chuỗi toàn text có cùng prefix và cache. Text sau latent có thể nhận ngữ cảnh khác qua cache. Đo overhead điều phối trên chuỗi toàn text.
   - **Trên token `<latent>` (hoặc khi bật cờ `force_latent` ở Phase 1 cho tác vụ synthetic không có CoT):** Chạy cross-layer recurrent block với `T_loop` bước (ví dụ `T_loop = 2` hoặc `3`), tích lũy tính toán sâu vào hidden state tại vị trí đó.
   - **Autoregressive Halting tự nhiên (Không còn bài toán dự đoán trước `T` từ prompt):** Thay vì bắt `LoopRouter` tại Layer 6 phải đoán trước trên prompt xem bài toán cần `T=1` hay `T=6` (vốn sập khi đổi template OOD ở `v6b`), chính LM head sau mỗi token `<latent>` sẽ quyết định tự hồi quy: phát tiếp một `<latent>` nữa nếu trạng thái tính toán chưa hội tụ, hoặc phát text / `</think>` khi đã sẵn sàng trả lời.

---

### Giai đoạn 2 (`v7b`): Progressive CoT Internalization (Nội hóa bước suy nghĩ)

Mục tiêu của `v7b` là **biến chiều sâu tính toán của `<latent>` thành khả năng rút ngắn thinking tokens thực sự**, khắc phục vấn đề của `v6` (`cot_anchor` KL kéo dài lại token) và `b3` (chỉ học đóng `</think>` sớm).

1. **Tạo dữ liệu Paired `<think>` -> `<latent>` Compression:**
   - Từ tập CoT chuẩn của `b0` (trên GSM8K, SVAMP, MATH mức cơ bản, và synthetic multi-hop), chia chuỗi `<think>` thành `S` bước suy luận logic (tách theo dòng / câu phương trình trung gian).
   - Áp dụng **Progressive Curriculum (tinh chỉnh theo Coconut / iCoT)**:
     - *Stage 2.1:* Thay thế `1` bước CoT đầu tiên bằng `K` token `<latent>` (ví dụ `K = 2` tokens `<latent>`, mỗi token chạy block-recurrent -> gấp nhiều lần độ sâu tầng ẩn trên chỉ 2 token), giữ nguyên các bước CoT còn lại và kết quả cuối.
     - *Stage 2.2:* Tăng dần tỷ lệ bước CoT bị thay thế (`25% -> 50% -> 75%` số bước trung gian), đẩy dần gánh nặng duy trì trạng thái trung gian vào vector ẩn của `<latent>` và KV cache tại các vị trí `<latent>`.
2. **Tách bạch hàm mất mát Anchor (`Selective KL Anchor`):**
   - **Không** áp dụng `cot_anchor` KL lên vùng bước CoT đã thay thế bằng `<latent>` (đây là sai lầm ở `v6` làm mất khả năng nén).
   - Chỉ giữ **WikiText KL anchor** (bảo vệ ngôn ngữ tổng quát) và **Format Boundary / Final-Answer Loss** (bảo vệ thẻ `<think>`, `</think>`, định dạng số cuối).
   - Bổ sung **Teacher Latent Distillation (`distill.py`):** Đối chiếu hidden state hoặc log-prob đáp án cuối của mô hình học sinh (dùng `<latent>` nén) với mô hình giáo viên (`b0` full CoT) trên cùng bài toán để đảm bảo bước `<latent>` thực sự mã hóa thông tin toán học tương đương các câu CoT đã lược bỏ.

---

### Giai đoạn 3 (`v7c`): Hard-Benchmark GRPO với Asymmetric Length Penalty

Mục tiêu của `v7c` là **dùng RL (GRPO) để mô hình tự học chiến lược phân bổ tư duy tối ưu**: khi nào cần sinh nhiều `<latent>` thay cho text dài dòng, và khi nào cần suy luận thật sâu trên bài toán khó mà `b0` thường làm sai.

1. **Chuyển dịch tập huấn luyện RL khỏi vùng bão hòa GSM8K:**
   - Dữ liệu GSM8K probe ở `v3` đã bão hòa ở mức `88.3%` (`25/32` nhóm đạt `4/4`).
   - Tập GRPO cho `v7c` bắt buộc phải nằm trong vùng độ khó **30% – 70% baseline accuracy** của `LFM3-1.7B` để tạo `mixed groups` giàu tín hiệu gradient:
     - **Bài train từ split train của MATH, độ khó đo bằng rollout**
     - **BBH (BIG-Bench Hard, 10 tác vụ đã có sẵn parser trong `alrn/latent/data.py`)**
     - **GSM-Hard / GSM-Symbolic** (tránh memorization số học đơn giản)
     - **OOD Pointer & `mod 11` multi-hop depth 5–7**
2. **Hàm thưởng bất đối xứng (`Asymmetric Text vs Latent Reward`):**
   - Thay thế công thức `reward` hiện tại trong `alrn/latent/scoring.py` (đang phạt tuyến tính tổng `thinking_tokens`) bằng công thức phân tách số lượng token text và token `<latent>`:

   $$R = \mathbb{I}[\text{correct}] \cdot \max\Big(R_{\min},\; 1 - \lambda_{\text{text}} \cdot \frac{N_{\text{text}}}{C_{\text{cap}}} - \lambda_{\text{lat}} \cdot \frac{N_{\text{lat}}}{C_{\text{cap}}}\Big) - \gamma_{\text{invalid}} \cdot \mathbb{I}[\text{invalid\_format}]$$

   - Thiết lập trọng số: **`lambda_text = 0.40 >> lambda_lat = 0.05`** (chênh lệch `8x`). Điều này khuyến khích mạnh mẽ việc thay thế các đoạn text giải thích dài dòng bằng chuỗi `<latent>` ngắn gọn, đồng thời vẫn có hệ số phạt nhỏ `lambda_lat` để mô hình không spam `<latent>` vô ích.
   - Đọc/bảo toàn đúng quy ước `ROLLOUT_CAP`, `GROUP`, `PENALTY_START`, và chạy trong môi trường `.venv-grpo` (`trl` + `add_fused_lm_head`) như cấu trúc hiện có.

---

## 4. Kế hoạch Triển khai Chi tiết & Cổng Kiểm định (Go/No-Go)

### 4.1 Ánh xạ thay đổi vào codebase hiện tại

| Module hiện tại | Trạng thái / Ký hiệu liên quan đã kiểm chứng | Thay đổi dự kiến cho `v7` |
| :--- | :--- | :--- |
| `alrn/model.py` | `VARIANT_SPECS`, `LOOPED_VARIANTS`, `LoopRouter`, `Adapter`, `wrap_layer`, `_run_attention_pass1`, `_run_attention_pass2_kvshare`, `attach`, `set_active_loops`, `set_use_router`, `bypass_adapters` | Thêm biến thể `v7_block_kvshare` trong `VARIANT_SPECS`; hỗ trợ cross-layer block recurrence qua tập layer `[6, 8, 12, 16]` trong Pass `k >= 1` mà giữ nguyên `1x` KV cache và không làm bẩn `conv` state; thêm cơ chế `conditional_latent_mask` (`T=0` khi `token != <latent>` trừ khi bật `force_latent`). |
| `alrn/train.py` | `optimizer_for` (3 nhóm params: `body_params`, `gate_params`, `router_params`) | Thêm parameter group cho projection/cross-layer adapter và `<latent>` token embedding/head row (nếu mở khóa) mà vẫn giữ backbone đóng băng. |
| `alrn/latent/data.py` | `BBH_TASKS` (10 tasks), `synthetic`, `stream`, `step_pair`, `prepare`, `split_rows` | Bổ sung generator cho dữ liệu curriculum CoT -> `<latent>` (Stage 2) và pipeline trộn tập khó (MATH Level 2–4, BBH, GSM-Hard, OOD depth 5–7) kèm split chống rò rỉ template. |
| `alrn/latent/phase1.py` | `train`, `evaluate`, `_validate_solver`, `constrained`, `score_cases` | Cập nhật Stage 1 (`v7a`) dùng `force_latent` cho synthetic multi-hop (`pointer` + `state mod 11`) và kiểm chứng xem cross-layer recurrence có phá vỡ trần đoán mò `9.09%` trên `mod 11` hay không. |
| `alrn/latent/distill.py` | `aligned_examples`, `kl`, `teacher_targets` (đã có khung cho `640` candidates) | Hoàn thiện Stage 2 (`v7b`): progressive CoT-to-`<latent>` curriculum, Selective Anchor (chỉ giữ WikiText + boundary/answer KL), và teacher hidden/logit distillation từ `b0` full-CoT. |
| `alrn/latent/scoring.py` & `alrn/latent/grpo.py` | `verify_completion`, `reward`, `render_problem`, `rollout`, `paired`; `ROLLOUT_CAP = 1024`, `GROUP = 4`, `GROUPS = 256`, `PENALTY_START = 64`, `AdapterTrainer` | Tách `thinking_tokens` thành `text_thinking_tokens` và `latent_tokens` trong `scoring.py`; cài đặt asymmetric reward (`lambda_text = 0.40`, `lambda_lat = 0.05`) và đánh giá cả wall-clock latency trong `paired`. |
| `alrn/latent/cot_eval.py` & `alrn/latent/loop_scaling.py` | `evaluate_cot`, `compare_cot`, `evaluate_loop_scaling` | Báo cáo tách bạch: accuracy, `text_thinking_tokens`, `latent_tokens`, tổng forward layer-pass tương đương, và `both_correct` wall-clock latency (`mean_sec_diff`) trên từng benchmark. |
| `configs/` | `latent-pilot-v3.toml` .. `latent-pilot-v6.toml` | Tạo `latent-pilot-v7a.toml`, `latent-pilot-v7b.toml`, `latent-pilot-v7c.toml` giữ quy ước `3 seeds` (`[42, 123, 2026]`) và `10000` bootstrap draws để so sánh công bằng với `v3–v6b`. |

---

### 4.2 Trình tự thực thi & Kiểm thử bắt buộc

1. **Bước 0 — Cache-Equivalence & Hybrid State Unit Tests (trước khi train GPU dài):**
   - Mở rộng bài test CUDA hiện có (`test_full_model_kvshare_cache_equivalence`) để kiểm chứng biến thể `v7_block_kvshare` trên `LiquidAI/LFM3-1.7B` BF16:
     - Xác minh `T=0` trên text token cho kết quả bit/argmax tương đương tuyệt đối với `b0`.
     - Xác minh `T >= 1` trên `<latent>` giữ nguyên dung lượng KV cache `1x` và không làm sai lệch `conv` state cho các token sinh kế tiếp.
2. **Bước 1 — Pilot `v7a` (Phase 1 trên synthetic multi-hop + `mod 11`):**
   - Chạy smoke test và full 3-seed trên `pointer` (depth 2–6) và `state mod 11` (depth 2–6) với `force_latent`.
   - Kiểm tra qua `loop-scaling` (`T = 0..6`) xem cross-layer recurrence có nâng `state:5, 6 (mod 11)` vượt hẳn mức đoán ngẫu nhiên `9.09%` hay không.
3. **Bước 2 — `v7b` Progressive CoT Internalization (`distill.py`):**
   - Chạy curriculum thay thế `25% -> 50% -> 75%` bước CoT bằng `<latent>`, theo dõi riêng `invalid_thinking`, `gsm_test`, `svamp`, `ood`, và tốc độ sinh token.
4. **Bước 3 — `v7c` Hard-Benchmark GRPO (`grpo.py`):**
   - Chạy probe nhỏ trên tập train/dev có độ khó đã đo (MATH train và synthetic, hoặc bài kiểu BBH có split độc lập) kiểm tra tỷ lệ `mixed groups` (`> 40%` nhóm có variance phần thưởng) trước khi chạy full `GROUPS = 256`.

---

### 4.3 Các cổng kiểm định Go / No-Go (`H10`, `H11`, `H12`)

Chỉ chuyển sang giai đoạn tiếp theo khi giai đoạn trước vượt qua ngưỡng định lượng sau (tính trên `3 seeds` với bootstrap 95% CI):

| Cổng | Giả thuyết kiểm chứng | Tiêu chí PASS (Go) | Phương án xử lý nếu FAIL (No-Go) |
| :--- | :--- | :--- | :--- |
| **`H10` (`v7a`)** | Cross-layer block recurrence (`[6 -> 8 -> 12 -> 16]`) mở khóa khả năng tính toán hợp thành đa bước và loại bỏ hồi quy latency trên text token. | (1) `OOD state:5,6` (metric `multi`, mod 11) đạt **> 40%** (so với `6.4% - 10.9%` ở `v4`); (2) `ood pointer:5, 6` không tụt dưới mức `v4` (`31.11%` / `19.78%`); (3) Text token `T=0` đạt `100%` `b0` parity và cận trên CI 95% của overhead median decode trên chuỗi toàn text không quá 5%. | Nếu `attention-only stack` mất thông tin từ `conv` layers ở `k >= 1`, chuyển sang phương án **snapshot/read-only `conv` state** trong vòng lặp hoặc mở rộng block sang `[4, 6, 8, 12, 16, 20]`. |
| **`H11` (`v7b`)** | Progressive CoT Internalization nén thinking tokens mà không cần phá cấu trúc `<think>` hay dùng KL triệt tiêu nén. | (1) Giảm **>= 30%** `text_thinking_tokens` so với `b0` trên `gsm_test` và `ood`; (2) `invalid_thinking = 0` trên toàn bộ rollouts; (3) Độ chính xác CoT **>= `b0`** trên `gsm_test`, `svamp` và vượt `b0` trên `ood`; (4) Wall-clock latency `both_correct` **nhanh hơn `b0` (`mean_sec_diff < 0`)**. | Giảm tỷ lệ bước CoT bị thay thế tối đa xuống `50%`, tăng `T_loop` hoặc số `<latent>` tokens mỗi bước bị thay, hoặc giữ loss distillation trên hidden state tầng cuối của đoạn CoT được giữ lại. |
| **`H12` (`v7c`)** | GRPO với tập khó + phần thưởng bất đối xứng giúp tự động điều phối `<latent>` để tăng độ sâu tư duy cho bài khó và rút gọn bài dễ. | (1) Tăng **>= +3% đến +5%** accuracy có ý nghĩa thống kê (`95% CI > 0`) trên **Bài train từ split train của MATH, độ khó đo bằng rollout** và **BBH** so với `b0`; (2) Giảm **>= 35%** `text_thinking_tokens` tổng thể; (3) Wall-clock latency thực tế cải thiện rõ rệt trên cả bài dễ lẫn bài trung bình. | Điều chỉnh tỷ lệ `lambda_text / lambda_lat`, bổ sung kiểm tra entropy/reward collapse trong nhóm GRPO, hoặc giới hạn `max_consecutive_latent` để tránh lặp `<latent>` vô tận làm chạm `ROLLOUT_CAP`. |

---

## 5. Rủi ro kỹ thuật & Biện pháp giảm thiểu

1. **Rủi ro 1 — Phân phối `<latent>` lệch khỏi không gian nhúng đóng băng của `LFM3-1.7B`:**
   - *Giảm thiểu:* Khởi tạo vector `<latent>` từ trung bình các token suy luận (ví dụ `"..."` hoặc `<think>`) hoặc truyền trực tiếp continuous last-hidden-state (kiểu Coconut) thay vì chỉ dựa vào 1 embedding tĩnh.
2. **Rủi ro 2 — Nhiễu trạng thái `conv` trong LFM3 khi nhảy cóc cross-layer (`[6 -> 8 -> 12 -> 16]`):**
   - *Giảm thiểu:* Bắt buộc qua unit test `H10` bước 0 để kiểm tra norm và cosine similarity của hidden state sau loop so với `b0` trước khi huấn luyện dài.
3. **Rủi ro 3 — Hiện tượng `reward hacking` trong GRPO (đóng `</think>` sớm hoặc spam `<latent>` giả):**
   - *Giảm thiểu:* Dùng tập bài khó (`30% - 70%` baseline acc) thay cho GSM8K; áp dụng `lambda_lat > 0` (dù nhỏ `0.05`) kết hợp phạt `invalid_format`; giám sát sát tỷ lệ `both_correct` và số `<latent>` trung bình qua từng batch rollout.
4. **Rủi ro 4 — Chi phí vòng lặp vượt lợi ích tiết kiệm token (`latency > b0`):**
   - *Giảm thiểu:* Đo prefill, decode và tổng thời gian ghép cặp trên cùng GPU. Mỗi vị trí latent vẫn chịu một forward cơ sở cộng chi phí extra loop. Điều kiện hòa vốn là thời gian decode text tiết kiệm được lớn hơn chi phí các bước latent và điều phối phát sinh. Đếm layer-pass giúp giải thích phép đo.
