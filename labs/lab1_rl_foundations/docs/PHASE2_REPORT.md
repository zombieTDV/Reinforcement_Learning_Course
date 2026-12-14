# Lab 1 · Phase 2 · Xây dựng MDP cho CartPole từ dữ liệu mẫu

- **Motivation/Background**: Phase 1 đo tổng điểm của Random Agent. Phase 2 dùng từng bước tương tác để dự đoán điều gì xảy ra sau một hành động.
- **Purpose**: Xây dựng mô hình rời rạc cho CartPole-v1 để Phase 3 áp dụng Dynamic Programming (DP).
- **Overview Pipeline**: Mô tả MDP → rời rạc hóa → thu mẫu → ước lượng xác suất và phần thưởng → kiểm định.
- **Detailed Plan**: Mục 4.1 xác định các thành phần của MDP, mục 4.2 lập bảng chỉ số trạng thái, mục 4.3 xây dựng và đánh giá mô hình.
- **References**: [Đề Lab 1](../../../docs/assignments/Lab1.pdf), [Phase 1](PHASE1_REPORT.md), [cấu hình](../configs/config_lab1.yaml), [mã nguồn MDP](../src/discretized_mdp.py).
- **Created**: 2026-12-13T21:43:10+07:00
- **Last Updated**: 2026-12-13T21:51:12+07:00

---

## 4.1 · Mô hình hóa CartPole dưới dạng MDP

Mỗi bước, agent quan sát trạng thái $s$, chọn hành động $a$, rồi nhận phần thưởng $r$ và trạng thái kế tiếp $s'$. Mô hình quá trình quyết định Markov (MDP) mô tả mối quan hệ giữa các đại lượng này.

| Thành phần | CartPole-v1 |
|---|---|
| Trạng thái $S$ | Bốn biến liên tục gồm vị trí xe $x$, vận tốc xe $\dot{x}$, góc cột $\theta$ và vận tốc góc $\dot{\theta}$ |
| Hành động $A$ | `0` đẩy xe sang trái, `1` đẩy xe sang phải |
| Xác suất chuyển $P(s'\mid s,a)$ | Xác suất đến trạng thái $s'$ khi thực hiện $a$ tại $s$ |
| Phần thưởng $R$ | Gymnasium mặc định trả $+1$ mỗi bước, kể cả bước gây thất bại |
| Kết thúc episode | `terminated` khi xe vượt ±2,4 m hoặc cột nghiêng quá ±12°. `truncated` khi đạt giới hạn 500 bước |
| Hệ số chiết khấu $\gamma$ | Nhóm chọn 0,99 cho bước lập kế hoạch ở Phase 3 |

**Vì sao CartPole không phải MDP hữu hạn?** Chỉ riêng vị trí xe trong khoảng từ 0 đến 1 m đã có vô số giá trị. Vì thế, dù mỗi trạng thái chỉ cần bốn số để mô tả, tập trạng thái vẫn vô hạn.

**Vì sao chưa thể áp dụng trực tiếp DP dạng bảng?** Không thể lưu một giá trị cho từng trạng thái liên tục. Ngoài ra, mỗi lần gọi `step` chỉ cho một kết quả. Nhóm cần tạo tập trạng thái hữu hạn và ước lượng xác suất của các kết quả có thể xảy ra.

---

## 4.2 · Rời rạc hóa trạng thái

Nhóm [chia mỗi biến thành 10 khoảng bằng nhau](../src/discretized_mdp.py#L30-L54). Mỗi khoảng gọi là một bin, được đánh số từ 0 đến 9. Bốn chỉ số xác định một ô trên lưới.

**Ví dụ mã hóa.** Bảng dùng quan sát đầu bước 2 trong [episode CartPole đầu tiên của Phase 1](../experiments/random_baseline/results/first_episode_trace.json) do nhóm ghi trên CPU ngày 13/12/2026, seed 42. Giá trị hiển thị đã làm tròn.

| Biến | Khoảng chia | Độ rộng một bin | Giá trị quan sát | Chỉ số |
|---|---:|---:|---:|---:|
| Vị trí xe (m) | ±4,8 | 0,96 | 0,02727 | 5 |
| Vận tốc xe (m/s) | ±4 | 0,8 | −0,20173 | 4 |
| Góc cột (rad) | ±0,418 | 0,0836 | 0,03625 | 5 |
| Vận tốc góc (rad/s) | ±4 | 0,8 | 0,32351 | 5 |

Ví dụ, vận tốc −0,20173 m/s nằm trong khoảng từ −0,8 đến dưới 0 nên thuộc bin 4. Nhóm chọn giới hạn ±4 cho hai biến vận tốc và gán giá trị vượt biên vào bin ngoài cùng. Ngưỡng thất bại vẫn theo mục 4.1.

**Lập chỉ số.** Bộ chỉ số $(5,4,5,5)$ cho mã $5\times10^3+4\times10^2+5\times10+5=5455$. Toàn lưới có **10.000 trạng thái** từ 0 đến 9.999. Mỗi trạng thái có 2 hành động, tạo thành **20.000 cặp** $(s,a)$.

### Tăng số bin ảnh hưởng thế nào đến độ chính xác và chi phí?

Nhóm Lab 1 giữ nguyên dữ liệu của 2.000 episode Random mỗi seed và [thay số bin mỗi chiều](../experiments/lab1_foundations/plots/bin_sweep.png). Hai bảng so sánh dùng trung bình ba seed 42, 123, 2026 từ [33 lượt chạy trên CPU Windows ngày 10/12/2026](../experiments/lab1_foundations/results/study_summary.json).

| Bin mỗi chiều | Số trạng thái | Tỷ lệ cặp đã gặp trên toàn lưới | Dung lượng nếu lưu đầy đủ bảng $P$ |
|---:|---:|---:|---:|
| 6 | 1.296 | 4,75% | 26,87 MB |
| 10 | 10.000 | 1,645% | 1,60 GB |
| 18 | 104.976 | 0,49% | 176,32 GB |

Ô nhỏ hơn giúp phân biệt các tư thế gần nhau. Tuy nhiên, tăng từ 10 lên 18 bin làm số trạng thái tăng khoảng 10,5 lần. Với cùng lượng dữ liệu, nhiều cặp có ít mẫu nên xác suất ước lượng có thể kém tin cậy. Nhóm chỉ lưu các chuyển trạng thái đã gặp. Cột cuối tính chi phí lý thuyết nếu lưu mọi bộ $(s,a,s')$ bằng số 8 byte.

---

## 4.3 · Xây dựng Model-Based MDP từ mẫu

### Thu thập và đếm

[Mỗi bước của Random Agent](../src/discretized_mdp.py#L57-L87) tạo một mẫu $(s,a,r,s')$ cùng hai cờ kết thúc. Ở bước 2 của ví dụ trên, mẫu là $(5455,1,+1,5455)$. Sang bước 3, mẫu là $(5455,1,+1,5554)$. Cùng mã xuất phát và hành động vẫn có thể dẫn đến hai ô đích vì một ô chứa nhiều trạng thái vật lý khác nhau.

### Ước lượng xác suất chuyển và phần thưởng

Gọi $N(s,a)$ là số lần chọn $a$ tại $s$. Trong số đó, $N(s,a,s')$ lần dẫn đến $s'$. Với mỗi cặp đã gặp, nhóm tính

$$
\widehat P(s'\mid s,a)=\frac{N(s,a,s')}{N(s,a)},\qquad
\widehat R(s,a)=\frac{\sum_{t:\,(s_t,a_t)=(s,a)}r_t}{N(s,a)}.
$$

Trong 30 bước của [episode minh họa](../experiments/random_baseline/results/first_episode_trace.json), có **5 lần đẩy phải từ ô 5455**.

| Ô đích | Bước quan sát được | Xác suất ước lượng |
|---:|---|---:|
| 5455 | 2, 6, 8 | 3/5 = 60% |
| 5554 | 3 | 1/5 = 20% |
| 5465 | 11 | 1/5 = 20% |

Tổng xác suất bằng 1. Cả 5 lần đều nhận $+1$, nên $\widehat R(5455,1)=5/5=1$. Đây là phép tính trên một episode. Cặp chưa từng xuất hiện có $N(s,a)=0$ nên chưa thể ước lượng bằng tần suất.

**Xử lý bước cuối.** Bước 30 vẫn đóng góp vào xác suất chuyển và phần thưởng. Vì góc cột đạt −12,33°, vượt ngưỡng ±12°, nhóm loại bước này khỏi số lần được đi tiếp. Nếu chỉ hết thời gian, nhóm vẫn tính khả năng đi tiếp để mô hình hóa chuyển động của xe trước giới hạn 500 bước.

### Cần bao nhiêu mẫu?

Nhóm giữ 10 bin mỗi chiều, tăng số episode thu mẫu và [kiểm định](../src/discretized_mdp.py#L90-L133) trên 100 episode Random riêng cho mỗi seed. Một episode gồm nhiều bước, mỗi bước là một mẫu. [Bảng theo seed](../experiments/lab1_foundations/results/study_runs.csv) · [Biểu đồ số mẫu](../experiments/lab1_foundations/plots/sample_budget_sweep.png).

| Episode thu mẫu mỗi seed | Số mẫu trung bình (làm tròn) | Độ phủ kiểm định | Top-1 | Brier ↓ |
|---:|---:|---:|---:|---:|
| 250 | 5.533 | 98,59% | 52,73% | 0,619 |
| 1.000 | 22.415 | 99,62% | 53,96% | 0,602 |
| **2.000** | **44.832** | **99,83%** | **54,15%** | **0,598** |
| 8.000 | 177.880 | 99,93% | 54,14% | 0,596 |

**Mốc 2.000 episode** phù hợp để khảo sát các vùng Random Agent thường đi qua. Tăng lên 8.000 episode chỉ cải thiện độ phủ khoảng 0,10 điểm phần trăm. Số mẫu cần thiết còn phụ thuộc vào cách chia lưới và những trạng thái mà policy cần đánh giá thường gặp.

### Mô hình ước lượng chính xác đến đâu?

- **Độ phủ.** Trung bình nhóm gặp 329 trong 20.000 cặp trên toàn lưới (1,645%). Random Agent thường quay lại các cặp này nên chúng chiếm 99,83% số bước kiểm định.
- **Dự đoán trạng thái.** Trên các bước đã phủ, ô có xác suất cao nhất trùng ô đích thực tế ở 54,15% số bước (Top-1). Điểm Brier bằng 0,598, đo sai số bình phương của cả phân phối dự báo. Điểm càng thấp càng tốt.
- **Dự đoán phần thưởng.** Sai số tuyệt đối trung bình bằng 0 trên các bước đã phủ vì mỗi bước đều nhận $+1$.

**Kết quả Phase 2.** [Mô hình chuyển cho Phase 3](../src/discretized_mdp.py#L12-L27) gồm bảng đếm chuyển trạng thái, số lần được đi tiếp và phần thưởng trung bình cho từng cặp đã gặp. Độ phủ cao trên dữ liệu Random chưa cho biết mô hình dự đoán tốt đến đâu khi agent chọn hành động theo một policy khác.

---

<details>
<summary>Phụ lục · Kiểm tra lại 5 lần đẩy phải từ ô 5455 bằng PowerShell</summary>

Chạy từ thư mục gốc dự án với Python 3.11 và NumPy. Thay đường dẫn Python ở dòng đầu nếu dùng môi trường khác. Đoạn mã đọc lại episode đã lưu của Phase 1.

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -B -c @'
import json
from collections import Counter
from pathlib import Path
import numpy as np
from labs.lab1_rl_foundations.src.discretized_mdp import CartPoleDiscretizer

base = Path('labs/lab1_rl_foundations/experiments')
trace = json.loads((base / 'random_baseline/results/first_episode_trace.json').read_text(encoding='utf-8'))
grid = CartPoleDiscretizer(10)
visits = [t for t in trace['CartPole-v1']['transitions']
          if (grid.encode(np.array(t['observation'])), t['action']) == (5455, 1)]
counts = Counter(grid.encode(np.array(t['next_observation'])) for t in visits)
print('Steps', [t['step'] for t in visits])
print('Counts', dict(counts))
print('P', {s: n / len(visits) for s, n in counts.items()})
print('R', sum(t['reward'] for t in visits) / len(visits))
'@
```

Kết quả mong đợi gồm các bước `[2, 3, 6, 8, 11]`, số lần đến từng ô `{5455: 3, 5554: 1, 5465: 1}` và phần thưởng trung bình `1.0`.

</details>
