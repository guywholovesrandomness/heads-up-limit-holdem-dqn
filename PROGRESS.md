# Tiến độ Project 1

## Tuần 1

- Đã thiết lập Heads-up Limit Texas Hold'em bằng RLCard 1.2.0, kiểm tra thứ tự lượt, giới hạn cược và phần thưởng theo big blind.
- Đã triển khai ba đối thủ đối chứng `random`, `check_call` và `raise_first`. Cả 9 kiểm thử tự động đều đạt.
- Đã chạy 18.000 ván trên các seed 11, 29 và 47. Hai lần chạy cho cùng kết quả. Dữ liệu từng cặp và từng seed nằm trong `ket_qua_tuan_1.json`.
- Báo cáo nằm trong `Bao_cao_tuan_1_Ta_Dinh_Quoc.pdf` và `Bao_cao_tuan_1_Ta_Dinh_Quoc.docx`. Đã bỏ ghi chú tái lập ở cuối mục Kế hoạch tuần 2 trong cả hai bản.
- Kết quả hiện chỉ phản ánh ba tác tử đối chứng. Quan sát 72 phần tử của RLCard lưu số lần tăng cược theo vòng và các lá đã quan sát.

## Tuần 2 (hoàn thành nội dung kế hoạch tuần 2 và tuần 3)

- Đã triển khai tác tử DQN có lọc hành động hợp lệ ở cả chọn hành động và tính mục tiêu TD (`dqn_agent.py`), hỗ trợ cả DQN chuẩn và Double DQN trên PyTorch 2.15.0 (CPU). Đã bổ sung 8 ca kiểm thử trong `test_dqn.py`; toàn bộ 17 kiểm thử tự động (`python -m unittest -v`) đều đạt.
- Đã triển khai quy trình huấn luyện hai chế độ cùng ngân sách 100.000 ván (`train.py`) và bộ đánh giá theo lượt chia bài đối xứng có ghi nhận phân bố hành động (`evaluate_models.py`).
- Đã huấn luyện mô hình DQN cơ sở với đối thủ cố định (`models/dqn_fixed.pt`, nhật ký `logs/train_fixed.json`, 100.000 ván, seed `1001`, `lr=1e-4`, `target_update_every=2000`, Double DQN).
- Đã triển khai self-play với kho phiên bản đóng băng đã lưu (`models/selfplay_snapshots/`) và chạy thử nghiệm điều chỉnh 7 cấu hình tham số (`tune_selfplay.py`, 50.000 ván/cấu hình, seed `2001`, thẩm định trên tập seed riêng `[101, 203]`, dữ liệu lưu tại `logs/ket_qua_thu_nghiem_tham_so.json`). Cấu hình tốt nhất (`sp_mixed_5k_std_lr1e4`: `pool_mode=mixed`, `snapshot_interval=5000`, `lr=1e-4`, DQN chuẩn có lọc hành động hợp lệ) được huấn luyện đủ 100.000 ván thành `models/dqn_selfplay.pt` (20 snapshot đã lưu, nhật ký `logs/train_selfplay.json`).
- Đã đánh giá đối chứng 7 cặp đấu (6.000 ván/cặp, tổng 42.000 ván) trên tập seed kiểm thử `[11, 29, 47]` (`ket_qua_tuan_2.json`), xác minh khả năng tái lập chính xác và tương thích hoàn toàn với `evaluate.py` tuần 1:
  - `dqn_fixed`: `+231,08 ± 7,73` vs `random`, `+9,88 ± 8,12` vs `check_call`, `+2,28 ± 3,31` vs `raise_first` (BB/100).
  - `dqn_selfplay`: `+166,86 ± 6,35` vs `random`, `-12,14 ± 4,28` vs `check_call`, `+56,51 ± 27,00` vs `raise_first` (BB/100).
  - Đối đầu trực tiếp `dqn_selfplay` vs `dqn_fixed`: `+0,36 ± 9,30` BB/100.
- Đã xuất biểu đồ (`figures/duong_hoc_tuan_2.png`, `figures/so_sanh_mo_hinh_tuan_2.png`) và báo cáo ghi Tuần 2 tổng hợp đầy đủ công việc tuần 2 và tuần 3 tại `Bao_cao_tuan_2_Ta_Dinh_Quoc.docx` và `Bao_cao_tuan_2_Ta_Dinh_Quoc.pdf`.

## Tuần 4 (hoàn thành toàn bộ dự án)

- Đã thiết kế 5 đối thủ chưa từng gặp (`heldout_opponents.py`): `tight_passive`, `tight_aggressive`, `loose_passive`, `loose_aggressive`, `mixed_strength`, chỉ sử dụng thông tin hợp lệ trong `raw_obs` và không bao giờ bỏ bài khi `check` miễn phí.
- Đã chạy đánh giá khả năng tổng quát hóa (`evaluate_heldout.py`) trên tập seed giữ riêng `[307, 409, 521]` (1.000 lượt chia bài đối xứng × 2 ghế × 3 seed = 6.000 ván/cặp, tổng 156.000 ván gồm hai mô hình DQN, ba baseline đối chứng và cặp đối đầu trực tiếp; quy đổi `1 BB = 2 chip`, lưu tại `ket_qua_tuan_4.json`):
  - `dqn_fixed` vs 5 đối thủ held-out: trung bình `-1,13` BB/100 (dương 3/5: `+45,00 ± 2,79` vs `tight_passive`, `+17,62 ± 4,24` vs `tight_aggressive`, `+35,66 ± 2,05` vs `mixed_strength`; âm vs `loose_passive` `-28,93 ± 1,44` và `loose_aggressive` `-75,02 ± 8,92`).
  - `dqn_selfplay` vs 5 đối thủ held-out: trung bình `-8,18` BB/100 (dương 3/5: `+25,95 ± 1,20` vs `tight_passive`, `+9,20 ± 5,16` vs `tight_aggressive`, `+21,27 ± 3,88` vs `mixed_strength`; chống chịu tốt hơn trước `loose_passive` `-26,32 ± 4,66` và `loose_aggressive` `-71,00 ± 1,81` với độ lệch chuẩn thấp hơn gần 5 lần).
  - Đối chứng trên cùng 5 đối thủ held-out: `random` `-32,96` BB/100, `check_call` `-35,57` BB/100, `raise_first` `+13,19` BB/100.
  - Đối đầu trực tiếp `dqn_selfplay` vs `dqn_fixed` trên `[307, 409, 521]`: `+0,13 ± 7,29` BB/100 (nhất quán với tuần 2).
  - Chỉ số chẩn đoán Free-Fold cho thấy `dqn_selfplay` bỏ bài khi `check` miễn phí ở `8,95 %` lượt (so với `3,86 %` ở `dqn_fixed`).
- Đã xây dựng giao diện mô phỏng web tương tác không cần thư viện ngoài (`play_ui.py`), dùng trực tiếp `HeadsUpLimitHoldem`, ẩn bài đối thủ trước showdown và chỉ hiển thị phân tích Q-values sau khi ván kết thúc.
- Đã bổ sung 8 ca kiểm thử mới trong `test_week4.py`; toàn bộ 25/25 kiểm thử tự động (`python -m unittest -v`) đều đạt và `evaluate.py` tuần 1 khớp chính xác với `ket_qua_tuan_1.json`.
- Đã xuất biểu đồ tuần 4 (`figures/ket_qua_heldout_tuan_4.png`, `figures/phan_bo_hanh_dong_tuan_4.png`, `figures/giao_dien_poker.png`), tạo báo cáo tổng kết hoàn chỉnh (`Bao_cao_tong_ket_Project1_Ta_Dinh_Quoc.docx` và `Bao_cao_tong_ket_Project1_Ta_Dinh_Quoc.pdf` qua `generate_final_report.py`), cập nhật `README.md` và đẩy toàn bộ mã nguồn lên GitHub.
