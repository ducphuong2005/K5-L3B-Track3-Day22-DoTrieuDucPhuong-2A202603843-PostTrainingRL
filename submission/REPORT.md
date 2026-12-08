# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Đánh giá model | Kết quả dev và ngưỡng ở bên dưới. Bảng held-out và quyết định sẽ được bổ sung sau khi chạy pha held-out. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

## 4 · Dev và ngưỡng chấp nhận

Đánh giá trên 160 bài dev, gồm 40 bài mỗi họ. Mỗi checkpoint có 640 mẫu ngẫu nhiên để tính pass@k và 160 mẫu greedy bổ sung. Tỷ lệ đúng định dạng tính trên cả 800 completion của mỗi checkpoint. Số liệu lấy từ mục `coverage` và `checkpoints` trong `results/dev.json`.

| Checkpoint | Pass@1 | Pass@4 | Greedy accuracy | Đúng định dạng |
|---|---:|---:|---:|---:|
| Base | 55,47% | 81,25% | 54,38% | 99,38% |
| GRPO | 97,34% | 100,00% | 100,00% | 99,50% |
| DAPO | 100,00% | 100,00% | 100,00% | 100,00% |

So với Base, GRPO tăng 41,88 điểm phần trăm pass@1 với CI 95% từ 37,34 đến 46,41 điểm. DAPO tăng 44,53 điểm với CI 95% từ 40,16 đến 48,75 điểm. Cả hai tăng 18,75 điểm pass@4 với CI 95% từ 13,13 đến 24,38 điểm. Số liệu lấy từ mục `comparisons` trong `results/dev.json`. CI dùng 2.000 vòng bootstrap ghép cặp theo ID và phân tầng theo họ, với seed 2209.

| Ngưỡng trong `ACCEPTANCE.yaml` | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0.05 | Yêu cầu cải thiện tối thiểu 5 điểm phần trăm so với Base để việc đổi model có ý nghĩa. Hai model đều vượt ngưỡng này trên dev. |
| `min_ci_lower_pass_at_1` | 0.00 | Yêu cầu cận dưới CI 95% dương. Trên dev, cận dưới của GRPO và DAPO lần lượt là 37,34 và 40,16 điểm phần trăm. |
| `min_delta_pass_at_4` | 0.00 | Giữ ít nhất mức pass@4 của Base. Cả GRPO và DAPO đã chạm 100% trên dev. |
| `min_format_rate` | 0.99 | Yêu cầu ít nhất 99% completion đúng định dạng C1. Cả ba checkpoint đều đạt mức này trên dev. |
| `max_family_drop_pass_at_1` | 0.05 | Giới hạn mức giảm ở từng họ bài ở 5 điểm phần trăm để kết quả trung bình không che khuất suy giảm cục bộ. Trên dev, cả GRPO và DAPO đều tăng pass@1 ở cả bốn họ. |

Ở bài `pack_damage-0300`, mẫu ngẫu nhiên số 0 của Base tính sai phép nhân và trả `8971` thay vì `9571`. Completion này nằm ở mục `failures_by_family.pack_damage` trong `results/dev.json`.

CI phản ánh biến thiên khi lấy mẫu lại các ID trong những họ đã đánh giá với một run cho mỗi model. Kết quả CI trên dev chưa cho biết mức cải thiện khi sang họ bài mới hoặc đổi seed train. GRPO và DAPO khác nhau về dữ liệu train, Dynamic Sampling, clip, cách gộp loss, phạt độ dài và xử lý completion bị cắt. So sánh trực tiếp hai run chưa tách được đóng góp của từng thành phần.
