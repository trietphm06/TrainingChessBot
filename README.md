# TrainingChestBot

Bot cờ vua theo kiến trúc **AlphaZero-mini** (MCTS + Mạng Neural Policy/Value bằng PyTorch + `python-chess`) có khả năng **tự học qua từng ván đấu** — cả khi tự đấu (self-play) lẫn ngay sau mỗi ván đấu với bạn.

## Tính năng chính

- **Học liên tục qua từng ván đấu**: Tự cập nhật trọng số mạng neural ngay sau mỗi ván đấu với người chơi hoặc mỗi ván self-play.
- **Lưu trữ & Reset trí nhớ**:
  - Trí nhớ của bot được lưu tự động vào thư mục `data/` (`checkpoints/latest.pt`, `replay_buffer.npz`, `metrics.json`) nên khi tắt/mở lại server bot vẫn giữ nguyên kiến thức đã học.
  - Có nút **Reset Trí Nhớ** ngay trên giao diện web (kèm hộp thoại xác nhận) để xóa toàn bộ dữ liệu đã học và đưa bot về lại `Gen 0`.
- **Web UI trực quan**: Bàn cờ kéo-thả/click, thanh đánh giá thế cờ, phân tích các nước đi MCTS đang cân nhắc, biểu đồ Loss / Elo, và xem lại PGN các ván đã học.

## Cài đặt từ đầu

```bash
git clone https://github.com/trietphm06/TrainingChessBot.git
cd TrainingChessBot

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Khởi chạy Web UI

```bash
.venv/bin/python run.py
```

Sau đó mở trình duyệt tại `http://127.0.0.1:8000`.

## Huấn luyện không cần giao diện (CLI)

```bash
.venv/bin/python -m chess_bot.train --games 20 --sims 48 --eval
```

## Chạy kiểm thử

```bash
.venv/bin/pytest -v
```
