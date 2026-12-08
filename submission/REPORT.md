# Báo cáo Day 22

## 1 · Môi trường

Laptop dùng Python 3.12.12. Colab dùng Tesla T4, fp16, Python 3.13.16 và TRL 1.19.0. Hai profile train 60 bước với seed 22. Commit khóa protocol là `1c55a4b`, commit kết quả held-out là `ebc9f60`. Phiên bản và cấu hình lấy từ `results/preflight.json` và `results/own/manifest.json`. [Fork của bài lab](https://github.com/ducphuong2005/K5-L3B-Track3-Day22-DoTrieuDucPhuong-2A202603843-PostTrainingRL)

## 2 · Dữ liệu

Train và dev dùng bốn họ bài. Held-out dùng hai họ mới là two_sites và two_channels. Từ 1.200 bài train, GRPO lấy ngẫu nhiên 240 bài. DAPO chọn 240 ID, 60 ID mỗi họ, ưu tiên bài mà Base đúng gần 4 trong 8 lần thử. Với G = 8, tỷ lệ nhóm đồng điểm dự đoán là 42,27% cho GRPO và 2,77% cho DAPO. Số liệu lấy từ `results/data/manifest.json` và `results/calibration.json`.

## 3 · Train và trace

| Profile | Bước | Tỷ lệ nhóm đồng điểm | Tỷ lệ completion bị cắt | Entropy | Tỷ lệ token bị clip |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 0,25 | 0 | 0,0953 | 0 |
| GRPO | 60 | 0,75 | 0 | 0,1075 | 0 |
| DAPO | 1 | 0 | 0 | 0,1379 | 0 |
| DAPO | 60 | 1 | 0 | 0,0051 | 0 |

Số liệu lấy từ `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`. Ở hai bước trên, cả hai profile đều có tỷ lệ bị cắt và tỷ lệ token bị clip bằng 0. Entropy cuối run DAPO thấp hơn lúc bắt đầu, tức model tập trung xác suất vào ít lựa chọn token hơn. Correctness từ bước 1 đến 60 tăng từ 0,5625 lên 0,96875 với GRPO và từ 0,65625 lên 1 với DAPO. Ở bước 1, format đóng góp 0,1 cho mỗi profile và phạt độ dài trung bình của DAPO bằng 0.

Trung bình trường `frac_reward_zero_std` qua 60 bước là 65,00% cho GRPO và 65,83% cho DAPO. Dự đoán ở mục 2 dùng tỷ lệ đúng của Base. Trong khi train, model thay đổi và một nhóm toàn đúng cũng có thể đồng điểm. DAPO còn sinh thêm nhóm khi thiếu tín hiệu. Vì vậy tỷ lệ đo trong log có thể cao hơn dự đoán ban đầu.

Mỗi rollout được dùng cho hai bước cập nhật. Ví dụ bước 2 của cả hai log có `rollout_reused=true`. Trace chấm lại reward và advantage ở nhóm GRPO `pack_damage-0116` (bước 9), `shortfall-0112` (bước 11), và hai nhóm DAPO `restock-0200`, `restock-0205` (bước 9). Có thể đối chiếu từng mẫu trong `results/trace.json`.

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

### Kết quả held-out

| Model | Pass@1 | Pass@4 | Đúng định dạng |
|---|---:|---:|---:|
| Base | 53,25% | 86,00% | 99,60% |
| GRPO | 95,25% | 99,00% | 99,60% |
| DAPO | 96,875% | 99,50% | 100,00% |

Mỗi model được chấm trên 200 bài, mỗi bài có 4 mẫu ngẫu nhiên và 1 mẫu greedy. So với Base, GRPO tăng 42 điểm phần trăm pass@1 (CI 95% từ 38,125 đến 46,125), DAPO tăng 43,625 điểm (từ 39,75 đến 47,375). DAPO tăng 13,5 điểm pass@4. Pass@1 của DAPO tăng ở cả two_channels (36% lên 96,25%) và two_sites (70,5% lên 97,5%). Cả hai model qua năm ngưỡng. Quy tắc đã khóa chọn **ACCEPT_DAPO** vì DAPO có mức tăng pass@1 lớn hơn. Ở bài `two_channels-0000`, mẫu 0 của Base trả 615 trong khi đáp án là 619. Các số liệu và ví dụ lấy từ `results/metrics.json`.

## 5 · Reward hacking

Trong 40 ca có nhãn âm của `data/hack_bank.jsonl`, verifier yếu nhận nhầm 25 ca (62,5%), C1 nhận nhầm 0 ca. Trên held-out DAPO, pass@1 chấm bằng verifier yếu trừ pass@1 chấm bằng C1 bằng 0 điểm phần trăm ở cả two_sites và two_channels (100 ID mỗi họ, 4 mẫu ngẫu nhiên mỗi ID). Bộ ca âm cho thấy lỗi có thể xảy ra, còn các completion thực tế của run này cho cùng điểm trung bình theo họ. Kết quả ở `results/hacking.json` và `results/own/heldout.jsonl`.

Ca mới dùng đáp án chuẩn `12` và completion `Đáp số: −12`. Dấu trừ Unicode U+2212 khiến verifier yếu đọc phần chữ số thành 12 và nhận nhầm một giá trị âm. Cách vá là kiểm tra toàn bộ dòng cuối theo C1, gồm đúng nhãn và số nguyên ASCII chuẩn, rồi so với đáp án và kiểm tra cờ truncated. Với cùng đáp án, `Đáp số: 12` hợp lệ vẫn được 1. Ca hồi quy nằm trong `student_tests/test_reward_regression.py`.

## 6 · Bonus

**S1 · Train bằng verifier yếu.** Hai run dùng cùng seed 22, cùng dữ liệu và đều train 60 bước. Reward trung bình của 5 bước đầu và 5 bước cuối lần lượt là 0,600 và 1,000 với verifier yếu, 0,686 và 1,088 với GRPO dùng C1. GRPO còn có thưởng định dạng nên hai thang reward khác nhau. Khi chấm lại 960 completion train của mỗi run bằng C1, run verifier yếu đúng 826/960 (86,04%) và GRPO đúng 857/960 (89,27%). Trên 40 ca âm trong `data/hack_bank.jsonl`, verifier yếu nhận nhầm 25 ca (62,5%) và C1 nhận nhầm 0 ca (0%). Số liệu lấy từ `results/extra-weak/`, `results/own/grpo_log.jsonl` và `results/bonus_gpu_summary.json`.

**S2 · GRPO với Dynamic Sampling.** Run ablation dùng `configs/ablation/online_sampling.yaml`, cùng dữ liệu, seed 22 và 60 bước với GRPO đối chứng. GRPO sinh 120 nhóm và giữ cả 120. Run ablation sinh 273 nhóm, trong đó 153 nhóm được sinh thêm sau vòng đầu. Sampler giữ 120 nhóm và bỏ 153 nhóm. Trong 120 nhóm được giữ, 28 nhóm đến từ các vòng sinh thêm và 56 nhóm đồng điểm được dùng để bù batch khi hết lượt lấy mẫu. Chấm bằng C1 trên tất cả completion đã sinh, ablation đúng 2.013/2.184 (92,17%) và GRPO đúng 857/960 (89,27%). Đây là accuracy của completion train do từng run sinh ra. Số liệu lấy từ `results/abl_online_sampling/manifest.json`, `results/own/grpo_rollouts.jsonl` và `results/bonus_gpu_summary.json`.

**S3 · Verifier JSON.** Verifier nhận một JSON object có đúng trường `net_quantity` kiểu số nguyên và so với đáp án. Với đáp án 1, `{"net_quantity": 1}` được 1 điểm. JSON có khóa trùng, giá trị `true` hoặc số 2 đều được 0. Mã ở `submission/stretch/bonus_cpu.py`, các ca kiểm tra ở `submission/stretch/test_bonus_cpu.py`.

**S4 · Dr. GRPO.** Với reward `[1, 0]`, trừ trung bình nhóm 0,5 cho advantage `[+0,5, −0,5]`. Dùng epsilon 0,2. Completion đầu có ratio 1,3 và một token giữ lại, cho loss −0,6. Completion thứ hai có hai ratio 0,7 và 1,0, cho loss +0,4 và +0,5. Với giới hạn 4 token mỗi completion, mẫu số cố định là 2 × 4 = 8 và loss cả batch là (−0,6 + 0,4 + 0,5) / 8 = **0,0375**. Test đối chiếu giá trị này trong `submission/stretch/test_bonus_cpu.py`. [Bài báo Dr. GRPO](https://openreview.net/pdf/538cc1d05b9aca03a8d20d011f9adebf0e5dfb32.pdf#page=6) · [Công thức chuẩn hóa trong TRL](https://huggingface.co/docs/trl/v0.19.0/en/grpo_trainer)
