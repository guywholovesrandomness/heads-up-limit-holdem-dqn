# Project 1

- Sinh viên thực hiện là Tạ Đình Quốc. Giảng viên hướng dẫn là Ths. Vũ Đức Vượng.
- Đề tài ứng dụng học tăng cường để xây dựng tác tử chơi Heads-up Limit Texas Hold'em với chip ảo.
- Kế hoạch bốn tuần nằm trong `Đề_Xuất_Project1_Tạ_Đình_Quốc.pdf`. Python là ngôn ngữ triển khai, RLCard cung cấp môi trường chơi và PyTorch được dự kiến cho DQN từ tuần 2.
- `poker_env.py` bổ sung thứ tự lượt đi heads-up, đặt lại lịch sử tăng cược khi bắt đầu ván và chặn hành động không hợp lệ. `baselines.py` chứa ba tác tử đối chứng. `evaluate.py` chạy các cặp đối chứng và xuất JSON.
- Khi phát triển, chỉ dùng thông tin người chơi được phép quan sát và chỉ chọn hành động hợp lệ. Ghi seed, số ván và cách quy đổi chip khi báo cáo kết quả.
- Cài thư viện bằng `python -m pip install -r requirements.txt`. Chạy `python -m unittest -v` và `python evaluate.py --hands-per-seat 1000 --seeds 11 29 47` từ thư mục gốc.
- Đọc `PROGRESS.md` trước khi làm việc. Chạy kiểm thử và cập nhật trạng thái sau mỗi phần việc đã xác minh.
