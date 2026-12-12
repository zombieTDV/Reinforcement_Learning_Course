# Lab 1 · Phase 1 · Random Agent

- **Motivation/Background**: Cần một mốc để so sánh các policy ở phase sau.
- **Purpose**: Trình bày mục 1–3 của đề Lab 1.
- **Overview Pipeline**: Chuẩn bị thư viện → khảo sát hai môi trường → đo điểm Random Agent.
- **Detailed Plan**: Mỗi mục có một câu trình bày và số liệu đi kèm.
- **References**: [Đề Lab 1](../../../docs/assignments/Lab1.pdf), [mã chạy Phase 1](../src/run_random.py).
- **Created**: 2026-12-11T15:39:00+07:00
- **Last Updated**: 2026-12-13T02:47:00+07:00

---

## Mục 1 · Chuẩn bị

“Em dùng Gymnasium để mô phỏng, NumPy để tính số liệu và Matplotlib để vẽ đường return.” Đã chạy trọn Phase 1 trong một môi trường mới với Python 3.12.13, Gymnasium 1.4.0, NumPy 2.5.5 và Matplotlib 3.11.2. Chạy từ gốc repo sau khi [chuẩn bị môi trường](../README.md#6-implementation--reproduction).

```powershell
.\.venv\Scripts\python.exe -m labs.lab1_rl_foundations.src.run_random --env both --episodes 100 --seeds 42 1042 2042
```

## Mục 2 · Khảo sát môi trường

“Em kiểm tra agent nhìn thấy gì, có thể làm gì, nhận bao nhiêu điểm và khi nào phải dừng.”

| Môi trường | Quan sát trạng thái liên tục | Hành động rời rạc | Reward mỗi bước | Kết thúc |
|---|---|---|---|---|
| CartPole-v1 | `Box` có shape `(4,)`, gồm vị trí, vận tốc xe, góc cột, vận tốc góc | `Discrete(2)` gồm đẩy trái hoặc phải | +1 | `terminated` khi xe vượt ±2,4 hoặc cột vượt ±12°. `truncated` ở 500 bước |
| MountainCar-v0 | `Box` có shape `(2,)`, gồm vị trí và vận tốc | `Discrete(3)` gồm trái, thả trôi, phải | −1 | `terminated` khi vị trí ≥ 0,5 và vận tốc ≥ 0. `truncated` ở 200 bước |

**Ví dụ CartPole, seed 42.** Sau `reset`, Random chọn hành động `0` (đẩy trái), vận tốc đổi từ −0,00611 thành −0,20173 và reward là +1. Ở bước 30, góc cột đạt −12,33°, `terminated=True` và bước cuối vẫn nhận +1. Return của episode là 30. Trong episode MountainCar minh hoạ, xe chỉ tới vị trí −0,43975 so với đích 0,5 và dừng ở bước 200 do `truncated=True`. [Dữ liệu từng bước của hai episode](../experiments/random_baseline/results/first_episode_trace.json)

## Mục 3 · Random Agent và kết quả

“Em lặp `reset → sample → step`, cộng reward tới khi một trong hai cờ kết thúc bật. Em chạy thêm hai seed để xem điểm tăng hay giảm có lặp lại qua các lần chạy không.”

**Giao thức 5W1H.** Nhóm Lab 1 với hỗ trợ Codex đo tổng reward và lý do kết thúc để tạo baseline. Chạy ngày 13/12/2026 trên CPU, 100 episode mỗi seed và mỗi môi trường, tổng cộng 600. Các seed gốc 42, 1042 và 2042 dùng các dải reset khác nhau. Biểu đồ lấy trung bình ba seed tại cùng chỉ số episode rồi làm mượt bằng cửa sổ 10 episode. [Số liệu JSON](../experiments/random_baseline/results/phase1_summary.json) · [Biểu đồ CartPole](../experiments/random_baseline/plots/cartpole-v1_rewards.png) · [Biểu đồ MountainCar](../experiments/random_baseline/plots/mountaincar-v0_rewards.png)

| Seed | CartPole trung bình | CartPole 50 episode đầu → 50 episode sau | MountainCar trung bình |
|---:|---:|---:|---:|
| 42 | 25,22 | 27,32 → 23,12 | −200,00 |
| 1042 | 22,17 | 19,90 → 24,44 | −200,00 |
| 2042 | 20,31 | 20,78 → 19,84 | −200,00 |
| **Gộp** | **22,57** | **22,67 → 22,47** | **−200,00** |

**Vấn đáp theo đề**

- **Return trung bình bao nhiêu?** CartPole đạt 22,57 điểm và cả 300 episode chạm ngưỡng thất bại. MountainCar đạt −200 vì cả 300 episode dừng ở giới hạn 200 bước.
- **Điểm có tăng theo thời gian?** Nửa sau tăng ở một seed và giảm ở hai seed. Dữ liệu chưa cho thấy xu hướng tăng nhất quán.
- **Random có hội tụ không?** Policy chọn đều ngay từ đầu và giữ nguyên. Đường trung bình trượt chỉ phản ánh các lượt chơi gần đó.
- **Vì sao cần policy học được?** Policy có thể dựa vào vị trí và vận tốc để đẩy đúng lúc, giữ cột lâu hơn hoặc đổi hướng để lấy đà lên dốc.
