# Báo cáo Lab 1 — Nền tảng Reinforcement Learning

- **Motivation/Background**: So sánh hành động ngẫu nhiên với policy lập kế hoạch từ dữ liệu tương tác trên cùng một cấu hình thống nhất cho cả 3 phase.
- **Purpose**: Trả lời đầy đủ câu hỏi của Lab 1 và giải thích các kết quả thực nghiệm.
- **Overview Pipeline**: Khảo sát môi trường → baseline → rời rạc hóa theo biên mặc định Gymnasium → ước lượng MDP → VI/PI → đối chiếu số bins và ngân sách mẫu.
- **Detailed Plan**: Môi trường, Random Agent, MDP, chất lượng mô hình, so sánh bộ giải và tính khả thi.
- **References**: [Đề Lab 1](../../../../docs/assignments/Lab1.pdf), [cấu hình thống nhất](../../configs/config_lab1.yaml), [Gymnasium CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/), [Gymnasium MountainCar](https://gymnasium.farama.org/environments/classic_control/mountain_car/), [dữ liệu và cách chạy](../../experiments/lab1_foundations/results/README.md).
- **Created**: 2026-12-10T23:20:00+07:00
- **Last Updated**: 2026-12-15T08:33:00+07:00

---

## 1. State, action, reward và điều kiện kết thúc

| Môi trường | Quan sát và trạng thái | Hành động rời rạc | Reward mỗi bước | Kết thúc |
|---|---|---|---|---|
| CartPole-v1 | 4 biến liên tục: vị trí xe, vận tốc xe, góc cột, vận tốc góc (`observation_space`: `±4,8`, `±∞`, `±0,4189`, `±∞`) | 0 đẩy trái, 1 đẩy phải | +1, kể cả bước làm đổ cột | `terminated` khi xe vượt ±2,4 hoặc cột vượt ±12° (±0,20944 rad). `truncated` ở giới hạn 500 bước |
| MountainCar-v0 | 2 biến liên tục: vị trí và vận tốc xe | 0 tăng tốc trái, 1 thả trôi, 2 tăng tốc phải | −1, kể cả bước tới đích | `terminated` khi vị trí ≥ 0,5 và vận tốc ≥ 0 với cấu hình mặc định. `truncated` ở giới hạn 200 bước |

Khi gọi `reset`, agent nhận quan sát đầu tiên. Mỗi lần gọi `step` gửi một hành động và nhận quan sát mới, reward, cùng hai cờ kết thúc. Rollout dừng khi một trong hai cờ bật. Phần mô tả reward dùng Gymnasium mặc định, nên bao gồm cả bước làm episode kết thúc. Chạy [trình khảo sát môi trường](../../legacy/env_inspection.py) để in các không gian và giới hạn đang dùng.

## 2. Random Agent và độ ổn định

**5W1H.** **What** là return mỗi episode, tức tổng reward chưa chiết khấu. **Why** là đo baseline và mức cải thiện của DP. **When** là ngày `14/12/2026` với ba base seed thống nhất `[42, 10042, 20042]` từ [config_lab1.yaml](../../configs/config_lab1.yaml) (không giao nhau `reset_seed` ở mọi giai đoạn). **Where** là Gymnasium `1.4.0` trên CPU Windows (Python `3.13.14`). **Who** là nhóm Lab 1, cho bài thực hành của học phần. **How** là 100 episode mỗi policy và mỗi seed (`CartPole: base+300000`, `MountainCar: base+400000`). Mỗi cột số là trung bình của ba thống kê theo seed, cộng trừ SD mẫu giữa các seed ở cột return. Random, VI và PI dùng cùng reset seed CartPole và trùng khớp hoàn toàn với [PHASE1_REPORT.md](../phases/PHASE1_REPORT.md). [Số liệu theo seed](../../experiments/lab1_foundations/results/study_runs.csv)

| Môi trường và policy | Return trung bình ± SD giữa seed | SD giữa episode (trung bình theo seed) | Phân vị 10% của return |
|---|---:|---:|---:|
| CartPole Random | 23,17 ± 1,63 | 13,71 | 11,63 |
| CartPole VI | 178,13 ± 9,98 | 73,64 | 111,23 |
| CartPole PI | 178,13 ± 9,98 | 73,64 | 111,23 |
| MountainCar Random | −200,00 ± 0,00 | 0,00 | −200,00 |

Random Agent lấy mẫu đều trên tập hành động và giữ nguyên policy qua các episode. CartPole có trung bình `23,99` ở nửa đầu và `22,35` ở nửa sau (giảm nhẹ ở cả 3 seed). MountainCar chạm giới hạn ở cả 300 episode, nên đồ thị nằm ngang tại `−200`. Moving average dao động hoặc đứng yên theo dữ liệu và không thể hiện quá trình cập nhật policy. Cần một policy phụ thuộc trạng thái để chọn hướng giữ thăng bằng hoặc tích lũy động lượng đúng lúc.

Ở cấu hình tham chiếu `10` bins và `2.000` episode thu mẫu, cả hai policy DP tăng trung bình **`+154,96 ± 8,74`** điểm (`~7,69×` Random) trên cùng tập reset tương ứng. SD trong một seed của DP lớn hơn do nhiều episode kéo dài (tới mức trần `500` ở trung bình `2,67/100` episode mỗi seed), nhưng sàn phân vị 10% vẫn nhảy vọt từ `11,63` lên `111,23`. VI và PI đạt cùng return theo từng seed sau khi làm tròn và khớp `98,31%` hành động trên các trạng thái đã quan sát (`max|V_VI - V_PI| = 0,000995`). [Đồ thị Random CartPole](../../experiments/lab1_foundations/plots/cartpole_random.png) · [Đồ thị Random MountainCar](../../experiments/lab1_foundations/plots/mountaincar_random.png) · [So sánh CartPole](../../experiments/lab1_foundations/plots/cartpole_comparison.png)

## 3. MDP của CartPole và rời rạc hóa

- **Trạng thái $S$** gồm $(x, \dot{x}, \theta, \dot{\theta})$. **Hành động $A$** là $\{0,1\}$. **Chuyển trạng thái $P$** do động lực Gymnasium. **Reward $R$** là +1 mỗi bước. Khi xe hoặc cột vượt ngưỡng vật lý (`|x| > 2,4` hoặc `|θ| > 12°`) thì giá trị tiếp diễn bằng 0. TimeLimit là điều kiện dừng đánh giá, với thời gian còn lại không có trong vector quan sát. Mô hình lập kế hoạch dùng động lực CartPole trước TimeLimit.
- CartPole có vô hạn trạng thái. DP dạng bảng cần chỉ số hữu hạn để lưu $V(s)$ và tính tổng trên các successor. Sau khi chia đều thành $b$ bins mỗi chiều, chỉ số là $(((i_x b+i_{\dot x})b+i_\theta)b+i_{\dot\theta})$. Biên chia được cấu hình thống nhất trong [config_lab1.yaml](../../configs/config_lab1.yaml): vị trí xe `[-4,8; 4,8]` và góc cột `[-0,41888; 0,41888]` (`±24°`) lấy trực tiếp từ biên `observation_space` mặc định của Gymnasium `CartPole-v1`; hai chiều vận tốc có biên gốc `±∞` nên được chặn ở `[-4,0; 4,0]`. Quan sát ngoài biên được gán vào bin ngoài cùng. Với $b=10$ có `10.000` trạng thái và `20.000` cặp trạng thái–hành động — xem bảng chỉ số trạng thái rời rạc và mẫu đọc trực tiếp (`207` trạng thái thăm được + 2 đầu mút `0`/`9999` ở `seed=42`) tại [discrete_state_space_table.csv](../../experiments/lab1_foundations/results/discrete_state_space_table.csv) và [PHASE2_REPORT.md §4.2](../phases/PHASE2_REPORT.md#bảng-không-gian-trạng-thái-rời-rạc--bảng-chỉ-số-trạng-thái-0--9999).
- Tăng bins có thể giảm sai số lượng tử hóa nhưng làm số ô tăng theo $b^4$. Một bin vẫn gom nhiều trạng thái vật lý và quá trình trên bin chỉ xấp xỉ Markov. Khi $b$ quá lớn với cùng ngân sách mẫu, độ phủ giảm mạnh và ước lượng xác suất trở nên thưa mẫu, làm hiệu năng giảm ngược lại.

**5W1H.** Cùng CPU, ngày và ba seed `[42, 10042, 20042]` như mục 2. Giữ nguyên `2.000` episode thu mẫu ngẫu nhiên mỗi seed (`base+100000`), cùng reset khi đánh giá, chỉ thay số bins. Độ phủ lưới là số cặp từng gặp chia cho $2b^4$. Top-1 là tỷ lệ bin đích thực trùng với mode dự đoán trong dữ liệu giữ lại, chỉ tính các cặp đã gặp. VI và PI chạy riêng trên cùng mô hình để đo chi phí. [Số liệu và sai số giữa seed](../../experiments/lab1_foundations/results/study_summary.json) · [Đồ thị số bins](../../experiments/lab1_foundations/plots/bin_sweep.png)

| Bins/chiều | Trạng thái | Phủ lưới (%) | Top-1 (%) | Return VI (± SD) | Return PI (± SD) |
|---:|---:|---:|---:|---:|---:|
| 6 | 1.296 | 4,84 | 66,15 | 169,95 ± 3,98 | 169,95 ± 3,98 |
| 8 | 4.096 | 2,41 | 57,61 | 156,06 ± 0,96 | 156,06 ± 0,96 |
| **10** | **10.000** | **1,74** | **53,41** | **178,13 ± 9,98** | **178,13 ± 9,98** |
| 12 | 20.736 | 1,07 | 50,22 | 177,18 ± 4,40 | 177,18 ± 4,40 |
| 14 | 38.416 | 0,87 | 46,85 | 170,28 ± 3,66 | 169,29 ± 3,56 |
| 18 | 104.976 | 0,53 | 47,48 | 159,66 ± 11,59 | 159,63 ± 13,76 |

`10` và `12` bins đạt hiệu năng tốt nhất trong dải khảo sát (`178,13` và `177,18`). Tăng tiếp lên `14–18` bins làm tăng mạnh kích thước lưới và thời gian lập kế hoạch (`130,93 ms` VI / `191,26 ms` PI ở `18` bins), trong khi độ phủ lưới tụt xuống `0,53%` khiến return trung bình giảm ngược về `159,66`. Top-1 giữa các độ phân giải đo các bài toán phân lớp có số lớp khác nhau nên không thể dùng đơn lẻ để chọn số bin tối ưu.

## 4. Ước lượng mô hình và ngân sách mẫu

Mỗi bước thu $(s,a,r,s',\mathrm{terminated},\mathrm{truncated})$. Mô hình ước lượng $\hat P(s'|s,a)=N(s,a,s')/N(s,a)$ và $\hat R(s,a)=\sum r/N(s,a)$. Xác suất tiếp diễn dùng tử số chỉ đếm bước chưa thất bại và giữ nguyên mẫu số. Tổng xác suất chuyển là 1 cho mỗi cặp quan sát được. Khối xác suất kết thúc đóng góp giá trị tiếp diễn bằng 0. Cặp chưa quan sát có backup bằng 0. Khi tất cả hành động cùng điểm ở một trạng thái chưa quan sát, policy dùng hành động 0.

**5W1H.** Ngày, CPU, nhóm, seed `[42, 10042, 20042]` và reset như mục 2. Giữ `10` bins trên biên mặc định Gymnasium, tăng số episode thu mẫu từ `250` lên `8.000`. Với cùng seed, ngân sách nhỏ là tiền tố của ngân sách lớn. Kiểm định trên `100` rollout Random tách biệt mỗi seed (`base+200000`). Số chuyển là trung bình ba seed, làm tròn. Top-1 chỉ tính trong phần được phủ. Brier là trung bình $\sum_{s'}(\hat P(s'|s,a)-\mathbf{1}[s'=s'_{\mathrm{thật}}])^2$ trên cùng phần được phủ, càng nhỏ càng tốt. [Dữ liệu theo seed](../../experiments/lab1_foundations/results/study_runs.csv) · [Đồ thị ngân sách](../../experiments/lab1_foundations/plots/sample_budget_sweep.png)

| Episode thu mẫu | Số chuyển | Phủ cặp giữ lại (%) | Top-1 (%) | Brier | Return VI | Return PI |
|---:|---:|---:|---:|---:|---:|---:|
| 250 | 5.797 | 99,42 | 52,02 | 0,617 | 145,21 | 145,21 |
| 500 | 11.530 | 99,70 | 53,09 | 0,609 | 149,50 | 149,50 |
| 1.000 | 23.061 | 99,91 | 53,35 | 0,605 | 166,30 | 166,30 |
| **2.000** | **45.585** | **99,94** | **53,41** | **0,603** | **178,13** | **178,13** |
| 4.000 | 90.036 | 100,00 | 53,32 | 0,602 | 178,82 | 178,82 |
| 8.000 | 179.156 | 100,00 | 53,35 | 0,600 | 188,55 | 185,87 |

Không có một ngưỡng mẫu duy nhất đủ cho mọi mục tiêu. Ở cấu hình tham chiếu `2.000` episodes, khoảng `45.585` chuyển phủ trung bình `348/20.000` cặp của toàn lưới (`1,74%`) nhưng đã phủ `99,94%` các lần ghé thăm trong rollout Random giữ lại (và đạt `100,00%` từ `4.000` episodes trở lên). Reward MAE bằng `0` trên phần phủ vì reward CartPole cố định. Khi tăng số mẫu, Brier giảm đều (`0,617 → 0,600`) và return DP tăng ổn định từ `145,21` (250 ep) lên `178,13` (2.000 ep) và `188,55` (8.000 ep, VI).

## 5. Value Iteration và Policy Iteration

VI dùng $V_{k+1}(s)=\max_a[\hat R(s,a)+\gamma\sum_{s'}\hat P_{\mathrm{cont}}(s'|s,a)V_k(s')]$. PI lặp hai công đoạn. Policy Evaluation cập nhật $V$ với hành động $\pi(s)$ đang cố định. Policy Improvement chọn hành động có giá trị cao nhất, giữ hành động hiện tại khi bằng điểm trong sai số làm tròn (`1e-12`). VI dừng theo Bellman residual. PI kiểm tra policy ổn định và Bellman residual. Cờ hội tụ trong kết quả cho biết bộ giải có đạt tiêu chí trước giới hạn tính toán hay không.

**5W1H.** Bộ giải dùng cùng mô hình tham chiếu `10` bins, $\gamma=0,99$, tolerance $10^{-5}$ và CPU như mục 2. Số bên dưới là trung bình trên ba seed `[42, 10042, 20042]`. Một backup là cập nhật giá trị của một cặp trạng thái–hành động. Thời gian đo bằng `perf_counter`, từ dựng toán tử Bellman thưa tới xuất policy, không tính thu mẫu, đánh giá rollout và vẽ hình. [Vết hội tụ seed 42 và bảng theo seed](../../experiments/lab1_foundations/results/README.md)

| Thuật toán | Vòng ngoài | Lượt policy evaluation | Backups | Thời gian |
|---|---:|---:|---:|---:|
| VI | 1.146 | — | 443.507 | 83,92 ms |
| PI | 6,67 | 5.566 | 1.075.057 | 130,74 ms |

PI ổn định sau rất ít vòng ngoài (`6–7` vòng so với `1.146` vòng của VI). Tuy nhiên trong cài đặt policy evaluation lặp tuyến tính ở cấu hình tham chiếu này, VI thực hiện ít backup hơn (`~2,42×`) và nhanh hơn theo thời gian thực (`~1,56×`). Kết luận phụ thuộc cách cài đặt policy evaluation, độ thưa, tolerance và môi trường chạy. Cả hai hội tụ trên **33/33** lượt chạy của nghiên cứu. Hội tụ ở đây là hội tụ trên MDP ước lượng, trong khi chất lượng điều khiển được đo riêng bằng return trên Gymnasium thực.

## 6. DP có cần mô hình không và có mở rộng được không?

Bellman backup tính kỳ vọng trên các successor nên DP dạng bảng cần biết xác suất chuyển và reward, hoặc có một mô hình xác định cung cấp trực tiếp cùng thông tin. Khi chỉ có mẫu tương tác, cần ước lượng mô hình trước khi thực hiện backup theo kỳ vọng. Hai bộ giải có thể tái sử dụng cùng mô hình để lập kế hoạch nhiều lần, nhưng cũng kế thừa sai lệch do rời rạc hóa và do dữ liệu thu thập thiếu vùng trạng thái.

Tại `100.000` trạng thái với `2` hành động, một tensor xác suất dày float64 cần khoảng `160 GB` (thập phân), chưa tính reward và các mảng khác. Với `18` bins mỗi chiều, bài đo đã xử lý lưới `104.976` trạng thái nhờ biểu diễn thưa (`~40,4 KB` thay vì `176,32 GB`), vì trung bình chỉ có `1.114` cặp quan sát được. Bằng chứng này chỉ khả thi khi support rất thưa; không gian liên tục tổng quát hoặc bài toán nhiều chiều hơn sẽ bùng nổ theo số chiều (curse of dimensionality) và đòi hỏi xấp xỉ hàm (như TD/DQN ở Lab 3–4).

Giới hạn của báo cáo gồm ba seed, một quy tắc chia bin đều cố định theo biên `observation_space` của Gymnasium, chính sách thu mẫu Random và chất lượng dự đoán đo trên phân phối Random. Hai khảo sát thay từng yếu tố đơn biến, nên chưa đo tương tác chéo giữa ngân sách và độ phân giải.
