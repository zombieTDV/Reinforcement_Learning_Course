# Báo cáo Lab 1 — Nền tảng Reinforcement Learning

- **Motivation/Background**: So sánh hành động ngẫu nhiên với policy lập kế hoạch từ dữ liệu tương tác.
- **Purpose**: Trả lời đầy đủ câu hỏi của Lab 1 và giải thích các kết quả thực nghiệm.
- **Overview Pipeline**: Khảo sát môi trường → baseline → rời rạc hóa → ước lượng MDP → VI/PI → đối chiếu số bins và ngân sách mẫu.
- **Detailed Plan**: Môi trường, Random Agent, MDP, chất lượng mô hình, so sánh bộ giải và tính khả thi.
- **References**: [Đề Lab 1](../../../docs/assignments/Lab1.pdf), [Gymnasium CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/), [Gymnasium MountainCar](https://gymnasium.farama.org/environments/classic_control/mountain_car/), [dữ liệu và cách chạy](../experiments/lab1_foundations/results/README.md).
- **Created**: 2026-12-10T23:20:00+07:00
- **Last Updated**: 2026-12-10T23:31:00+07:00

---

## 1. State, action, reward và điều kiện kết thúc

| Môi trường | Quan sát và trạng thái | Hành động rời rạc | Reward mỗi bước | Kết thúc |
|---|---|---|---|---|
| CartPole-v1 | 4 biến liên tục: vị trí xe, vận tốc xe, góc cột, vận tốc góc | 0 đẩy trái, 1 đẩy phải | +1, kể cả bước làm đổ cột | `terminated` khi xe vượt ±2,4 hoặc cột vượt ±12°. `truncated` ở giới hạn 500 bước |
| MountainCar-v0 | 2 biến liên tục: vị trí và vận tốc xe | 0 tăng tốc trái, 1 thả trôi, 2 tăng tốc phải | −1, kể cả bước tới đích | `terminated` khi vị trí ≥ 0,5 và vận tốc ≥ 0 với cấu hình mặc định. `truncated` ở giới hạn 200 bước |

Khi gọi `reset`, agent nhận quan sát đầu tiên. Mỗi lần gọi `step` gửi một hành động và nhận quan sát mới, reward, cùng hai cờ kết thúc. Rollout dừng khi một trong hai cờ bật. Phần mô tả reward dùng Gymnasium mặc định, nên bao gồm cả bước làm episode kết thúc. Chạy [trình khảo sát môi trường](../src/env_inspection.py) để in các không gian và giới hạn đang dùng.

## 2. Random Agent và độ ổn định

**5W1H.** **What** là return mỗi episode, tức tổng reward chưa chiết khấu. **Why** là đo baseline và mức cải thiện của DP. **When** là ngày 10/12/2026 với ba seed 42, 123 và 2026. **Where** là Gymnasium trên CPU Windows. **Who** là nhóm Lab 1 với hỗ trợ Codex, cho bài thực hành của học phần. **How** là 100 episode mỗi policy và mỗi seed. Mỗi cột số là trung bình của ba thống kê theo seed, cộng trừ SD mẫu giữa các seed ở cột return. Random, VI và PI dùng cùng reset seed CartPole. [Số liệu theo seed](../experiments/lab1_foundations/results/study_runs.csv)

| Môi trường và policy | Return trung bình ± SD giữa seed | SD giữa episode (trung bình theo seed) | Phân vị 10% của return |
|---|---:|---:|---:|
| CartPole Random | 21,59 ± 0,97 | 11,15 | 10,97 |
| CartPole VI | 168,14 ± 3,41 | 66,47 | 113,80 |
| CartPole PI | 168,14 ± 3,41 | 66,47 | 113,80 |
| MountainCar Random | −200,00 ± 0,00 | 0,00 | −200,00 |

Random Agent lấy mẫu đều trên tập hành động và giữ nguyên policy qua các episode. CartPole có trung bình 22,61 ở nửa đầu và 20,58 ở nửa sau. MountainCar chạm giới hạn ở cả 300 episode, nên đồ thị nằm ngang tại −200. Moving average dao động hoặc đứng yên theo dữ liệu và không thể hiện quá trình cập nhật policy. Cần một policy phụ thuộc trạng thái để chọn hướng giữ thăng bằng hoặc tích lũy động lượng đúng lúc.

Ở cấu hình tham chiếu 10 bins và 2.000 episode thu mẫu, mỗi policy DP tăng trung bình 146,55 điểm so với Random trên các reset tương ứng. SD trong một seed của DP lớn hơn do nhiều episode kéo dài, nhưng mức phân vị 10% cũng tăng từ 10,97 lên 113,80. VI và PI có cùng return theo từng seed sau khi làm tròn tới hai chữ số và khớp khoảng 99,19% hành động trên các trạng thái đã quan sát. [Đồ thị Random CartPole](../experiments/lab1_foundations/plots/cartpole_random.png) · [Đồ thị Random MountainCar](../experiments/lab1_foundations/plots/mountaincar_random.png) · [So sánh CartPole](../experiments/lab1_foundations/plots/cartpole_comparison.png)

## 3. MDP của CartPole và rời rạc hóa

- **Trạng thái $S$** gồm $(x, \dot{x}, \theta, \dot{\theta})$. **Hành động $A$** là $\{0,1\}$. **Chuyển trạng thái $P$** do động lực Gymnasium. **Reward $R$** là +1 mỗi bước. Khi xe hoặc cột vượt ngưỡng vật lý thì giá trị tiếp diễn bằng 0. TimeLimit là điều kiện dừng đánh giá, với thời gian còn lại không có trong vector quan sát. Mô hình lập kế hoạch dùng động lực CartPole trước TimeLimit.
- CartPole có vô hạn trạng thái. DP dạng bảng cần chỉ số hữu hạn để lưu $V(s)$ và tính tổng trên các successor. Sau khi chia đều thành $b$ bins mỗi chiều, chỉ số là $(((i_x b+i_{\dot x})b+i_\theta)b+i_{\dot\theta})$. Hai chiều vận tốc được chặn trong khoảng chọn trước $[-4,4]$. Hai chiều còn lại dùng khoảng $[-4.8,4.8]$ và $[-0.418,0.418]$. Quan sát ngoài biên được gán vào bin ngoài cùng. Với $b=10$ có 10.000 trạng thái và 20.000 cặp trạng thái–hành động.
- Tăng bins có thể giảm sai số lượng tử hóa nhưng làm số ô tăng theo $b^4$. Một bin vẫn gom nhiều trạng thái vật lý và quá trình trên bin chỉ xấp xỉ Markov. Ít mẫu mỗi cặp hoặc nhiều cặp chưa quan sát làm xác suất chuyển khó ước lượng hơn.

**5W1H.** Cùng CPU, ngày và ba seed như mục 2. Giữ nguyên 2.000 episode thu mẫu ngẫu nhiên mỗi seed, cùng reset khi đánh giá, chỉ thay số bins. Độ phủ lưới là số cặp từng gặp chia cho $2b^4$. Top-1 là tỷ lệ bin đích thực trùng với mode dự đoán trong dữ liệu giữ lại, chỉ tính các cặp đã gặp. VI và PI chạy riêng trên cùng mô hình để đo chi phí. [Số liệu và sai số giữa seed](../experiments/lab1_foundations/results/study_summary.json) · [Đồ thị số bins](../experiments/lab1_foundations/plots/bin_sweep.png)

| Bins/chiều | Trạng thái | Phủ lưới (%) | Top-1 (%) | Return VI | Return PI |
|---:|---:|---:|---:|---:|---:|
| 6 | 1.296 | 4,75 | 64,93 | 169,26 | 169,26 |
| 8 | 4.096 | 2,52 | 57,18 | 159,22 | 159,22 |
| 10 | 10.000 | 1,65 | 54,15 | 168,14 | 168,14 |
| 12 | 20.736 | 1,06 | 49,74 | 184,37 | 184,37 |
| 14 | 38.416 | 0,82 | 46,69 | 176,82 | 176,88 |
| 18 | 104.976 | 0,49 | 47,33 | 175,35 | 176,16 |

12 bins có return trung bình cao nhất trong dải này. Tăng lên 18 bins làm tăng kích thước lưới và thời gian lập kế hoạch nhưng giảm return trung bình. Top-1 giữa các độ phân giải đo các bài toán phân lớp với số nhãn khác nhau, nên ưu thế của bin thô theo chỉ số này không trực tiếp đo độ chính xác trong không gian vật lý.

## 4. Ước lượng mô hình và ngân sách mẫu

Mỗi bước thu $(s,a,r,s',\mathrm{terminated},\mathrm{truncated})$. Mô hình ước lượng $\hat P(s'|s,a)=N(s,a,s')/N(s,a)$ và $\hat R(s,a)=\sum r/N(s,a)$. Xác suất tiếp diễn dùng tử số chỉ đếm bước chưa thất bại và giữ nguyên mẫu số. Tổng xác suất chuyển là 1 cho mỗi cặp quan sát được. Khối xác suất kết thúc đóng góp giá trị tiếp diễn bằng 0. Cặp chưa quan sát có backup bằng 0. Khi tất cả hành động cùng điểm ở một trạng thái chưa quan sát, policy dùng hành động 0.

**5W1H.** Ngày, CPU, nhóm, seed và reset như mục 2. Giữ 10 bins, tăng số episode thu mẫu từ 250 lên 8.000. Với cùng seed, ngân sách nhỏ là tiền tố của ngân sách lớn. Kiểm định trên 100 rollout Random tách biệt mỗi seed. Số chuyển là trung bình ba seed, làm tròn. Top-1 chỉ tính trong phần được phủ. Brier là trung bình $\sum_{s'}(\hat P(s'|s,a)-\mathbf{1}[s'=s'_{\mathrm{thật}}])^2$ trên cùng phần được phủ, càng nhỏ càng tốt. [Dữ liệu theo seed](../experiments/lab1_foundations/results/study_runs.csv) · [Đồ thị ngân sách](../experiments/lab1_foundations/plots/sample_budget_sweep.png)

| Episode thu mẫu | Số chuyển | Phủ cặp giữ lại (%) | Top-1 (%) | Brier | Return VI | Return PI |
|---:|---:|---:|---:|---:|---:|---:|
| 250 | 5.533 | 98,59 | 52,73 | 0,619 | 146,65 | 146,65 |
| 500 | 10.989 | 99,16 | 53,85 | 0,606 | 165,63 | 165,63 |
| 1.000 | 22.415 | 99,62 | 53,96 | 0,602 | 179,72 | 179,72 |
| 2.000 | 44.832 | 99,83 | 54,15 | 0,598 | 168,14 | 168,14 |
| 4.000 | 89.471 | 99,93 | 54,02 | 0,597 | 186,28 | 186,28 |
| 8.000 | 177.880 | 99,93 | 54,14 | 0,596 | 197,16 | 194,66 |

Không có một ngưỡng mẫu đủ cho mọi mục tiêu. Khoảng 44.832 chuyển ở cấu hình tham chiếu phủ trung bình 329/20.000 cặp của toàn lưới nhưng đã phủ 99,83% các lần ghé thăm trong rollout Random giữ lại. Rollout Random tập trung gần vùng khởi tạo, vì vậy hai tỷ lệ có mẫu số khác nhau. Reward MAE bằng 0 trên phần phủ vì reward CartPole cố định. Top-1 gần 54% cho thấy dự đoán bin tiếp theo còn bất định, kể cả khi xác suất ước lượng đủ hữu ích để lập kế hoạch. Nhiều mẫu làm Brier giảm nhẹ, nhưng return không tăng đều. Muốn chọn ngân sách cho ứng dụng khác cần xác định ngưỡng sai số và đo trên phân phối trạng thái mà policy đó thực sự thăm.

## 5. Value Iteration và Policy Iteration

VI dùng $V_{k+1}(s)=\max_a[\hat R(s,a)+\gamma\sum_{s'}\hat P_{\mathrm{cont}}(s'|s,a)V_k(s')]$. PI lặp hai công đoạn. Policy Evaluation cập nhật $V$ với hành động $\pi(s)$ đang cố định. Policy Improvement chọn hành động có giá trị cao nhất, giữ hành động hiện tại khi bằng điểm trong sai số làm tròn. VI dừng theo Bellman residual. PI kiểm tra policy ổn định và Bellman residual. Cờ hội tụ trong kết quả cho biết bộ giải có đạt tiêu chí trước giới hạn tính toán hay không.

**5W1H.** Bộ giải dùng cùng mô hình tham chiếu 10 bins, $\gamma=0.99$, tolerance $10^{-5}$ và CPU như mục 2. Số bên dưới là trung bình trên ba seed. Một backup là cập nhật giá trị của một cặp trạng thái–hành động. Thời gian đo bằng `perf_counter`, từ dựng toán tử Bellman thưa tới xuất policy, không tính thu mẫu, đánh giá rollout và vẽ hình. [Vết hội tụ seed 42 và bảng theo seed](../experiments/lab1_foundations/results/README.md)

| Thuật toán | Vòng ngoài | Lượt policy evaluation | Backups | Thời gian |
|---|---:|---:|---:|---:|
| VI | 1.146 | — | 417.508 | 20,11 ms |
| PI | 7 | 4.974 | 914.473 | 30,87 ms |

PI ổn định sau ít vòng ngoài hơn. Ở cấu hình tham chiếu, VI nhanh hơn khoảng 1,54 lần theo thời gian và thực hiện ít backup hơn. Kết luận phụ thuộc cách policy evaluation được triển khai, độ thưa, tolerance và môi trường chạy. Cả hai hội tụ trên 33 lượt chạy của nghiên cứu. Hội tụ ở đây là hội tụ trên MDP ước lượng, trong khi chất lượng điều khiển được đo riêng bằng return trên Gymnasium thực.

## 6. DP có cần mô hình không và có mở rộng được không?

Bellman backup tính kỳ vọng trên các successor nên DP dạng bảng cần biết xác suất chuyển và reward, hoặc có một mô hình xác định cung cấp trực tiếp cùng thông tin. Khi chỉ có mẫu tương tác, cần ước lượng mô hình trước khi thực hiện backup theo kỳ vọng. Hai bộ giải có thể tái sử dụng cùng mô hình để lập kế hoạch nhiều lần. Chúng cũng kế thừa sai lệch do rời rạc hóa và do dữ liệu thu thập thiếu vùng trạng thái.

Tại 100.000 trạng thái với 2 hành động, một tensor xác suất dày float64 cần khoảng 160 GB (thập phân), chưa tính reward và các mảng khác. Với 18 bins mỗi chiều, bài đo đã xử lý lưới 104.976 trạng thái nhờ chỉ duyệt các cạnh có mẫu. Bằng chứng này áp dụng cho mô hình có support thưa, trung bình chỉ 1.036 cặp quan sát ở cấu hình đó. Không gian liên tục tổng quát cần xấp xỉ trạng thái, xấp xỉ hàm hoặc giải bằng mô hình có cấu trúc. Biểu diễn và chi phí tăng mạnh theo số chiều.

Giới hạn của báo cáo gồm ba seed, một quy tắc chia bin cố định, chính sách thu mẫu Random và chất lượng dự đoán đo trên phân phối Random. Hai khảo sát thay từng yếu tố, nên chưa đo tương tác giữa ngân sách và độ phân giải.
