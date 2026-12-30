# LAB 1 — NỀN TẢNG REINFORCEMENT LEARNING

> Giảng viên: PhD Nguyễn Thị Khánh Tiên — tienntk@ut.edu.vn

## MỤC TIÊU

- Hiểu mô hình Agent–Environment
- Làm việc với thư viện Gymnasium
- Phân tích State – Action – Reward – Episode
- Xây dựng Random Agent
- Hiểu cách mô hình hóa bài toán thành MDP
- Áp dụng Dynamic Programming trên MDP rời rạc

---

## BÀI TẬP THỰC HÀNH

### 1. Cài đặt thư viện

Cài đặt các thư viện cần thiết: `gymnasium`, `numpy`, `matplotlib`.

### 2. Làm quen môi trường CartPole, MountainCar

Khởi tạo môi trường **CartPole** và **MountainCar**, in ra:

- Observation space
- Action space
- Reward
- Điều kiện kết thúc episode

**Trả lời các câu hỏi:**

- Observation có bao nhiêu chiều?
- State space là liên tục hay rời rạc?
- Action space là rời rạc hay liên tục?
- Reward được tính như thế nào?
- Khi nào episode kết thúc?

### 3. Tạo Random Agent & quy trình RL (CartPole và MountainCar)

- Viết Random Agent
- Chạy **≥ 100 episodes**
- Vẽ learning curve (reward trung bình theo episode)

**Trả lời các câu hỏi:**

- Reward trung bình của random agent là bao nhiêu?
- Có xu hướng tăng theo thời gian không?
- Random agent có hội tụ không?
- Vì sao cần một policy học được?

### 4. MDP & Dynamic Programming cho CartPole

#### 4.1. Mô hình hóa CartPole dưới dạng MDP

Xác định các thành phần của MDP:

| Thành phần | Nội dung |
|---|---|
| State $S$ | 4 biến liên tục |
| Action $A$ | $\{0, 1\}$ |
| Reward $R$ | $+1$ mỗi bước nếu chưa thất bại |
| Terminal condition | Điều kiện kết thúc episode |

**Câu hỏi:**

- Vì sao CartPole không phải MDP hữu hạn?
- Vì sao không thể áp dụng trực tiếp Dynamic Programming?

#### 4.2. Rời rạc hóa trạng thái (State Discretization)

Để áp dụng DP, cần:

- Chia mỗi chiều state thành các bins
- Tạo state space rời rạc
- Xây dựng bảng chỉ số trạng thái

**Ví dụ:**

- Cart position → 10 bins
- Cart velocity → 10 bins
- Pole angle → 10 bins
- Pole velocity → 10 bins

→ Tổng số state = $10^4 = 10{,}000$

**Câu hỏi:**

- Nếu tăng số bins thì điều gì xảy ra?
- Trade-off giữa độ chính xác và chi phí tính toán?

#### 4.3. Xây dựng Model-Based MDP từ Samples

Thu thập transitions: $(s, a, r, s')$

Ước lượng transition probability:

$$\hat{P}(s' \mid s, a) = \frac{\text{count}(s, a, s')}{\text{count}(s, a)}$$

Ước lượng reward: $\hat{R}(s, a)$

**Câu hỏi:**

- Cần bao nhiêu samples để ước lượng tốt?
- Model ước lượng có chính xác không?

#### 4.4. Áp dụng Dynamic Programming

**Value Iteration:**

$$V(s) = \max_a \sum_{s'} P(s' \mid s, a)\,\big[R(s, a) + \gamma V(s')\big]$$

**Policy Iteration:** gồm Policy Evaluation và Policy Improvement.

**So sánh:**

- Phương pháp nào hội tụ nhanh hơn?
- Phương pháp nào tốn tài nguyên hơn?

#### 4.5. Đánh giá và so sánh

So sánh Policy từ DP với Random Agent theo:

- Reward trung bình
- Tốc độ hội tụ
- Độ ổn định

### 5. Phân tích bản chất thuật toán

- Dynamic Programming (DP) có cần environment model không?
- Vì sao phải ước lượng transition probabilities trước khi áp dụng DP?
- Nếu state space rất lớn (ví dụ 100.000 trạng thái) thì DP còn khả thi không?
- Vì sao DP khó áp dụng trực tiếp cho môi trường continuous?
- Ưu điểm và nhược điểm lớn nhất của model-based DP là gì?

### 6. Phân chia 3-phase
Nhằm mục đích phân công làm việc. Mỗi phase được đảm bảo như sau:  

Mục tiêu
- Mỗi bước, quá trình mình làm nên có câu chuyện để trình bày, con số để chứng minh và trả lời câu hỏi

Tính theo mục lab 1
- phase 1: mục 1 đến 3
- phase 2: mục 4 đến ý "xây dựng Model-Based MDP từ Samples"
- phase 3: mục 4 từ ý "Áp dụng Dynamic Programming" đến hết.


AGENT viết các chỉ mục REPORT, các actifact, input các file, ouput là các file gì ra Reinforcement_Learning_Course\labs\lab1_rl_foundations\docs\FINAL_REPORT.md
