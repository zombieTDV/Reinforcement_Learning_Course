# Lab 1 · Phase 1 · Random Agent

- **Motivation/Background**: Cần một mốc để so sánh các policy ở phase sau.
- **Purpose**: Trình bày mục 1–3 của đề Lab 1.
- **Overview Pipeline**: Chuẩn bị thư viện → khảo sát hai môi trường → đo điểm Random Agent.
- **Detailed Plan**: Mỗi mục có một câu trình bày và số liệu đi kèm.
- **References**: [Đề Lab 1](../../../docs/assignments/Lab1.pdf), [mã chạy Phase 1](../src/run_random.py).
- **Created**: 2026-12-11T15:39:00+07:00
- **Last Updated**: 2026-12-11T15:39:00+07:00

---

## Mục 1 · Chuẩn bị

“Em dùng Gymnasium để mô phỏng, NumPy để tính thống kê và Matplotlib để vẽ biểu đồ.” Lượt chạy tái lập dùng Python 3.12.13, Gymnasium 1.4.0, NumPy 2.5.5 và Matplotlib 3.11.2. Chạy từ thư mục gốc repo với `.venv` đã chuẩn bị.

```powershell
.\.venv\Scripts\python.exe -m labs.lab1_rl_foundations.src.run_random --env both --episodes 100 --seed 42
```

## Mục 2 · Khảo sát môi trường

“Em kiểm tra agent nhìn thấy gì, có thể làm gì, nhận bao nhiêu điểm và khi nào episode kết thúc.”

| Môi trường | Quan sát liên tục | Hành động rời rạc | Reward mỗi bước | Kết thúc |
|---|---|---|---|---|
| CartPole-v1 | 4 số gồm vị trí, vận tốc xe, góc cột, vận tốc góc | 2 hướng đẩy | +1 | `terminated` khi xe vượt ±2,4 hoặc cột vượt ±12°. `truncated` ở 500 bước |
| MountainCar-v0 | 2 số gồm vị trí và vận tốc | 3 lựa chọn gồm trái, thả trôi, phải | −1 | `terminated` khi vị trí ≥ 0,5 và vận tốc ≥ 0. `truncated` ở 200 bước |

Reward tính cả bước làm episode kết thúc. Trong episode CartPole đầu tiên, Random chọn hành động `0` (đẩy trái), vận tốc xe đổi từ −0,00611 thành −0,20173 và reward là +1. Cả hai cờ kết thúc đều tắt ở bước đó.

## Mục 3 · Random Agent và kết quả

“Em dùng `reset → sample → step`, cộng reward cho đến khi một trong hai cờ kết thúc bật. Ví dụ episode CartPole đầu chạy 30 bước nên được 30 điểm.”

**Giao thức 5W1H.** Nhóm Lab 1 với hỗ trợ Codex đo tổng reward và lý do kết thúc để tạo baseline. Chạy ngày 11/12/2026 trên CPU, seed 42, 100 episode mỗi môi trường. Đồ thị hiển thị điểm từng episode và trung bình trượt 10 episode. CLI in đường dẫn `summary.json` và lưu cả lịch sử, hai biểu đồ trong cùng lượt chạy.

| Môi trường | Return trung bình | 50 episode đầu → 50 episode sau | Kết thúc `terminated` / `truncated` |
|---|---:|---:|---:|
| CartPole | 25,22 | 27,32 → 23,12 | 100 / 0 |
| MountainCar | −200,00 | −200,00 → −200,00 | 0 / 100 |

**Trả lời khi trình.** Lượt chạy này chưa cho thấy điểm tăng theo thời gian. Random chọn đều và giữ nguyên policy ngay từ đầu, nên không có quá trình học để hội tụ. Đường trung bình trượt dao động theo các lượt chơi. Đường MountainCar nằm ở −200 vì cả 100 episode chạm giới hạn thời gian. Ta cần policy dùng trạng thái để chọn thời điểm đẩy giúp giữ cột hoặc tích lũy đà.
