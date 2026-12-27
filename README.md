# Heads-up Limit Texas Hold'em — DQN & Self-Play Agent

Dự án xây dựng và đánh giá agent học tăng cường (Deep Q-Network) chơi biến thể **Heads-up Limit Texas Hold'em** bằng chip ảo (`1 BB = 2 chip`) trên Python, RLCard 1.2.0 và PyTorch. Hệ thống so sánh chế độ huấn luyện với đối thủ cố định (`dqn_fixed`) và tự đấu với kho phiên bản đóng băng (`dqn_selfplay`) trong cùng ngân sách 100.000 ván, đánh giá khả năng tổng quát hóa trước 5 đối thủ chưa từng gặp, kèm giao diện web chơi thử trực tiếp.

## Cấu trúc mã nguồn

- `poker_env.py`: Lớp `HeadsUpLimitHoldem` tùy chỉnh trên RLCard 1.2.0 (đúng thứ tự lượt heads-up, đặt lại lịch sử tăng cược đầu ván và chặn hành động sai luật).
- `baselines.py`: Ba tác tử đối chứng cơ sở (`random`, `check_call`, `raise_first`).
- `dqn_agent.py`: Mạng MLP Q-network (`72 -> 256 -> 256 -> 4`), `ReplayBuffer` vòng và `DQNAgent` hỗ trợ Standard DQN / Double DQN có lọc hành động hợp lệ ở cả chọn hành động lẫn tính TD target.
- `train.py`: Huấn luyện hai chế độ `fixed` và `selfplay` cùng ngân sách 100.000 ván, lưu checkpoint và log JSON.
- `tune_selfplay.py`: Khảo sát song song 7 cấu hình tham số cho self-play (`50.000` ván/cấu hình, thẩm định trên tập seed `[101, 203]`).
- `heldout_opponents.py`: Năm đối thủ chưa từng gặp khi huấn luyện (`tight_passive`, `tight_aggressive`, `loose_passive`, `loose_aggressive`, `mixed_strength`), chỉ dùng thông tin quan sát hợp lệ và không tự bỏ bài khi có thể check.
- `evaluate.py`, `evaluate_models.py`, `evaluate_heldout.py`: Bộ đánh giá theo cơ chế đổi bài giữa 2 bên (`paired deals`), tính `BB/100`, độ lệch chuẩn mẫu, tỷ lệ thắng, phân bố hành động và tỷ lệ tự bỏ bài khi có thể check.
- `play_ui.py`: Giao diện web chạy nội bộ bằng thư viện chuẩn Python (`http.server` + HTML/CSS/JS) để người dùng chơi trực tiếp với `dqn_selfplay`, `dqn_fixed` hoặc các tác tử theo luật, hỗ trợ xem bảng Q-values sau khi kết thúc ván.
- `models/`: Hai mô hình đã huấn luyện sẵn (`dqn_fixed.pt`, `dqn_selfplay.pt`) dùng trực tiếp để đánh giá hoặc chơi thử.
- `logs/`, `ket_qua_tuan_*.json`: Nhật ký huấn luyện, kết quả chọn tham số và dữ liệu đánh giá tái lập được.
- `test_week1.py`, `test_dqn.py`, `test_week4.py`: Bộ 25 kiểm thử tự động (`unittest`).

## Cài đặt môi trường

Yêu cầu Python 3.10+ (khuyến nghị tạo môi trường ảo `.venv`):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Hướng dẫn chạy

### 1. Chơi thử trực tiếp trên giao diện web

```bash
python play_ui.py --host 127.0.0.1 --port 8000 --opponent dqn_selfplay
```

Sau khi chạy lệnh, mở trình duyệt tại `http://127.0.0.1:8000` để chơi trực tiếp với `dqn_selfplay`, `dqn_fixed` hoặc 8 đối thủ khác.  
Phím tắt nhanh: `F` (Fold), `X` (Check), `C` (Call), `R` (Raise), `N` (Ván mới).

### 2. Chạy bộ kiểm thử tự động

```bash
python -m unittest -v
```

### 3. Chạy lại các bộ đánh giá thực nghiệm

```bash
# Đánh giá 3 đối thủ cơ sở (seeds 11, 29, 47; tổng 18.000 ván)
python evaluate.py --hands-per-seat 1000 --seeds 11 29 47

# So sánh dqn_fixed và dqn_selfplay trước 3 đối thủ cơ sở + đối đầu trực tiếp (tổng 42.000 ván)
python evaluate_models.py --fixed-model models/dqn_fixed.pt --selfplay-model models/dqn_selfplay.pt --hands-per-seat 1000 --seeds 11 29 47 --output ket_qua_tuan_2.json

# Đánh giá tổng quát hóa trước 5 đối thủ chưa gặp (seeds 307, 409, 521; tổng 156.000 ván)
python evaluate_heldout.py --fixed-model models/dqn_fixed.pt --selfplay-model models/dqn_selfplay.pt --hands-per-seat 1000 --seeds 307 409 521 --output ket_qua_tuan_4.json
```

### 4. Huấn luyện lại mô hình từ đầu

```bash
# Huấn luyện mô hình với đối thủ cố định (100.000 ván, seed 1001)
python train.py --mode fixed --hands 100000 --seed 1001 --save-path models/dqn_fixed.pt --log-path logs/train_fixed.json

# Khảo sát 7 cấu hình tham số cho self-play (50.000 ván/cấu hình, seed 2001)
python tune_selfplay.py --hands 50000 --seed 2001 --val-seeds 101 203

# Huấn luyện mô hình self-play với cấu hình tốt nhất (100.000 ván, seed 1001)
python train.py --mode selfplay --hands 100000 --seed 1001 --standard-dqn --pool-mode mixed --snapshot-interval 5000 --save-path models/dqn_selfplay.pt --log-path logs/train_selfplay.json --snapshot-dir models/selfplay_snapshots
```

## Tóm tắt kết quả chính

Mọi cặp đấu đánh giá theo cơ chế đổi bài giữa 2 bên (`1.000` lượt chia bài × `2` chiều × `3` seed = `6.000` ván/cặp; quy đổi `1 BB = 2 chip`).

| Cặp đánh giá | Tập seed | `dqn_fixed` (BB/100) | `dqn_selfplay` (BB/100) |
| --- | --- | ---: | ---: |
| vs `random` | `[11, 29, 47]` | `+231.08 ± 7.73` | `+166.86 ± 6.35` |
| vs `check_call` | `[11, 29, 47]` | `+9.88 ± 8.12` | `-12.14 ± 4.28` |
| vs `raise_first` | `[11, 29, 47]` | `+2.28 ± 3.31` | `+56.51 ± 27.00` |
| vs `tight_passive` (chưa gặp) | `[307, 409, 521]` | `+45.00 ± 2.79` | `+25.95 ± 1.20` |
| vs `tight_aggressive` (chưa gặp) | `[307, 409, 521]` | `+17.62 ± 4.24` | `+9.20 ± 5.16` |
| vs `mixed_strength` (chưa gặp) | `[307, 409, 521]` | `+35.66 ± 2.05` | `+21.27 ± 3.88` |
| vs `loose_passive` (chưa gặp) | `[307, 409, 521]` | `-28.93 ± 1.44` | `-26.32 ± 4.66` |
| vs `loose_aggressive` (chưa gặp) | `[307, 409, 521]` | `-75.02 ± 8.92` | `-71.00 ± 1.81` |
| **Trung bình 5 đối thủ chưa gặp** | `[307, 409, 521]` | **`-1.13`** | **`-8.18`** |
| **Đối đầu trực tiếp (`selfplay` vs `fixed`)** | `[11, 29, 47]` / `[307, 409, 521]` | — | **`+0.36 ± 9.30` / `+0.13 ± 7.29`** |
