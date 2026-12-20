# Lab 1 — Tổng hợp câu trả lời theo đề bài

- **Motivation/Background**: Câu trả lời cho các câu hỏi của Lab 1 đang nằm rải rác ở [PHASE1_REPORT.md](PHASE1_REPORT.md), [PHASE2_REPORT.md](PHASE2_REPORT.md), [ANALYSIS_ANSWERS.md](ANALYSIS_ANSWERS.md) và [FINAL_REPORT.md](FINAL_REPORT.md).
- **Purpose**: Gom toàn bộ câu trả lời vào một file, xếp đúng thứ tự câu hỏi trong [đề Lab 1](../../../docs/assignments/Lab1.pdf).
- **Overview Pipeline**: Mục 1 Cài đặt → Mục 2 Khảo sát môi trường → Mục 3 Random Agent → Mục 4 MDP & DP cho CartPole → Mục 5 Bản chất thuật toán.
- **Detailed Plan**: Mỗi câu hỏi của đề được trả lời ngắn gọn, kèm số liệu và đường dẫn tới dữ liệu gốc.
- **References**: [Đề Lab 1](../../../docs/assignments/Lab1.pdf), [study_summary.json](../experiments/lab1_foundations/results/study_summary.json), [study_runs.csv](../experiments/lab1_foundations/results/study_runs.csv), [phase1_summary.json](../experiments/random_baseline/results/phase1_summary.json).
- **Created**: 2026-12-16T00:00:00+07:00
- **Last Updated**: 2026-12-16T00:00:00+07:00

---

## Mục 0 · Kiến thức nền cần nắm

### Bức tranh tổng thể: RL là gì?

Reinforcement Learning (RL, học tăng cường) là cách dạy máy **học qua thử và sai**, giống như dạy chó làm trò: làm đúng thì được thưởng, làm sai thì không được hoặc bị phạt. Không ai nói trước cho nó "phải làm gì". Nó tự thử, nhìn kết quả, và dần dần làm nhiều hơn những việc dẫn tới phần thưởng.

Vòng lặp cơ bản:

```
          hành động a
   ┌──────────────────────────┐
   │                          ▼
 Agent                  Environment
 (người chơi)           (trò chơi / thế giới)
   ▲                          │
   └──────────────────────────┘
     trạng thái mới s', reward r
```

1. Agent nhìn **trạng thái** hiện tại $s$.
2. Agent chọn **hành động** $a$.
3. Môi trường trả về **reward** $r$ và trạng thái mới $s'$.
4. Lặp lại cho tới khi episode kết thúc.

### Từ điển thuật ngữ

| Thuật ngữ                           | Nghĩa dễ hiểu                                                                                 | Ví dụ trong CartPole                                      |
| ------------------------------------- | ------------------------------------------------------------------------------------------------ | ----------------------------------------------------------- |
| **Agent**                       | Bên ra quyết định                                                                            | Chương trình điều khiển xe                            |
| **Environment** (môi trường) | Thế giới mà agent tương tác                                                                | Mô phỏng xe đẩy và cây cột                           |
| **State / Observation** $s$   | Những gì agent "nhìn thấy" lúc này                                                         | 4 số: vị trí xe, vận tốc xe, góc cột, vận tốc góc |
| **Action** $a$                | Việc agent có thể làm                                                                        | Đẩy trái (0) hoặc đẩy phải (1)                       |
| **Reward** $r$                | Điểm thưởng/phạt ngay sau một bước                                                       | +1 cho mỗi bước cột chưa đổ                          |
| **Episode**                     | Một lượt chơi trọn vẹn, từ `reset` tới khi kết thúc                                  | Từ lúc dựng cột tới lúc cột đổ                     |
| **Return**                      | Tổng reward của cả episode                                                                    | Giữ được 30 bước → return = 30                       |
| **Policy** $\pi$              | "Chiến lược": quy tắc chọn hành động theo trạng thái                                   | "Cột nghiêng phải thì đẩy xe sang phải"              |
| **Observation space**           | Tập mọi trạng thái có thể có, kèm kiểu dữ liệu                                        | `Box(4,)`: 4 số thực                                    |
| **Action space**                | Tập mọi hành động có thể có                                                              | `Discrete(2)`: 2 lựa chọn                               |
| **`terminated`**              | Episode kết thúc vì **chuyện thật** của bài toán (thua hoặc thắng)               | Cột đổ quá 12°                                         |
| **`truncated`**               | Episode bị **cắt ngang** vì hết giờ, không phải thua hay thắng                     | Đã chơi đủ 500 bước                                  |
| **Seed**                        | "Hạt giống" của bộ sinh số ngẫu nhiên. Cùng seed thì chạy lại ra đúng kết quả cũ | seed 42                                                     |

**Rời rạc và liên tục.** *Rời rạc* (discrete) là đếm được từng cái: 0, 1, 2. *Liên tục* (continuous) là số thực, có vô số giá trị ở giữa: 0,1; 0,11; 0,111; ...

### MDP: cách viết bài toán RL thành toán

**MDP** (Markov Decision Process, quá trình quyết định Markov) là "khung" toán học mô tả bài toán RL, gồm 5 thành phần $(S, A, P, R, \gamma)$:

- $S$: tập trạng thái.
- $A$: tập hành động.
- $P(s' \mid s, a)$: **xác suất chuyển**, tức là nếu đang ở $s$ và làm $a$ thì khả năng tới $s'$ là bao nhiêu. Đây chính là "luật chơi" hay "mô hình" (model) của môi trường.
- $R(s, a)$: reward trung bình khi làm $a$ ở $s$.
- $\gamma$ (gamma, hệ số chiết khấu, từ 0 tới 1): mức độ coi trọng phần thưởng tương lai. $\gamma = 0{,}99$ nghĩa là phần thưởng ở bước sau "đáng giá" bằng 99% phần thưởng bây giờ. Giống tiền gửi ngân hàng: 100 nghìn hôm nay đáng giá hơn 100 nghìn năm sau.

**Tính Markov** nghĩa là: *chỉ cần biết hiện tại là đủ để dự đoán tương lai*, không cần biết quá khứ. Trong CartPole, biết đủ 4 số (vị trí, vận tốc, góc, vận tốc góc) là đoán được bước tiếp theo, không cần biết xe đã đi thế nào trước đó.

**MDP hữu hạn** là MDP có số trạng thái và số hành động hữu hạn, đếm được.

### Hàm giá trị và phương trình Bellman

- $V(s)$ (**value**, giá trị trạng thái): "đứng ở $s$ thì từ giờ về sau kỳ vọng kiếm được tổng bao nhiêu điểm (đã chiết khấu)". Trong CartPole, trạng thái cột gần thẳng đứng có $V$ cao; cột sắp đổ có $V$ thấp.
- $Q(s, a)$ (**action-value**): như $V$ nhưng cố định hành động đầu tiên là $a$. Policy tốt nhất chỉ cần chọn $a$ có $Q(s,a)$ lớn nhất.

**Phương trình Bellman** nói một ý rất trực quan:

> *Giá trị của chỗ đang đứng = phần thưởng nhận ngay + (chiết khấu) giá trị trung bình của chỗ sẽ tới tiếp theo.*

$$
V(s) = \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s' \mid s,a)\, V(s') \Big]
$$

Đọc từng phần: thử từng hành động $a$; với mỗi $a$, lấy reward ngay $R(s,a)$, cộng với giá trị trung bình các trạng thái có thể tới ($\sum P \cdot V$), nhân chiết khấu $\gamma$; rồi chọn hành động cho tổng lớn nhất ($\max_a$).

### Dynamic Programming (DP, quy hoạch động)

DP giải phương trình Bellman bằng cách **lặp đi lặp lại** cho tới khi các giá trị $V$ không đổi nữa (gọi là **hội tụ**). Mỗi lần cập nhật giá trị một ô bằng công thức Bellman gọi là một **backup**.

Có hai cách chính:

- **Value Iteration (VI):** cập nhật $V$ bằng công thức Bellman cho tất cả trạng thái, lặp nhiều vòng tới khi $V$ ổn định, rồi mới đọc ra policy. Giống việc lan truyền dần thông tin "chỗ nào tốt" từ trạng thái này sang trạng thái khác.
- **Policy Iteration (PI):** bắt đầu với một policy bất kỳ, rồi lặp 2 bước:

  1. **Policy Evaluation (đánh giá):** "nếu cứ chơi theo policy này thì mỗi trạng thái đáng giá bao nhiêu?"
  2. **Policy Improvement (cải thiện):** "biết giá trị rồi, ở mỗi trạng thái đổi sang hành động tốt hơn".

  Dừng khi policy không đổi nữa.

**Điều kiện quan trọng nhất:** DP cần biết $P$ và $R$, tức là cần **mô hình** của môi trường. Đó là lý do bài lab phải ước lượng mô hình từ dữ liệu trước khi dùng DP.

**Model-based và model-free.** *Model-based* là có (hoặc tự xây) mô hình $P, R$ rồi lập kế hoạch trên đó, như DP trong lab này. *Model-free* là học trực tiếp từ trải nghiệm mà không cần mô hình, như Q-learning ở các lab sau.

---

## Mục 1 · Cài đặt thư viện

Dùng Gymnasium để mô phỏng, NumPy để tính toán và Matplotlib để vẽ đồ thị. Phiên bản đã chạy: Python 3.12.13, Gymnasium 1.4.0, NumPy 2.5.5, Matplotlib 3.11.2.

```powershell
.\.venv\Scripts\python.exe -m labs.lab1_rl_foundations.src.run_random --env both --episodes 100 --seeds 42 1042 2042
```

---

## Mục 2 · Làm quen môi trường CartPole và MountainCar

|                   | CartPole-v1                                                                              | MountainCar-v0                                                                     |
| ----------------- | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Observation space | `Box`, shape `(4,)`: vị trí xe, vận tốc xe, góc cột, vận tốc góc            | `Box`, shape `(2,)`: vị trí, vận tốc                                       |
| Action space      | `Discrete(2)`: 0 đẩy trái, 1 đẩy phải                                            | `Discrete(3)`: 0 tăng tốc trái, 1 thả trôi, 2 tăng tốc phải              |
| Reward            | +1 mỗi bước, kể cả bước làm đổ cột                                            | −1 mỗi bước, kể cả bước tới đích                                        |
| Kết thúc        | `terminated` khi xe vượt ±2,4 hoặc cột vượt ±12°. `truncated` ở 500 bước | `terminated` khi vị trí ≥ 0,5 và vận tốc ≥ 0. `truncated` ở 200 bước |

Mã in các thông tin trên: [env_inspection.py](../src/env_inspection.py).

> **Hiểu nhanh: hai trò chơi này là gì?**
>
> - **CartPole:** một cây cột dựng đứng trên chiếc xe đẩy. Agent chỉ được đẩy xe sang trái hoặc phải để giữ cột không đổ, giống trò giữ cây chổi thăng bằng trên lòng bàn tay. Giữ được càng lâu càng nhiều điểm.
> - **MountainCar:** một chiếc xe nằm dưới đáy thung lũng, cần lên tới lá cờ trên đỉnh dốc phải. Động cơ quá yếu để chạy thẳng lên, nên agent phải **lùi lên dốc trái trước để lấy đà** rồi mới lao sang phải, giống đánh đu. Mỗi bước bị trừ 1 điểm, nên tới đích càng nhanh thì càng ít bị trừ.
>
> **Đọc ký hiệu Gymnasium:** `Box(4,)` nghĩa là "một hộp gồm 4 số thực", tức trạng thái liên tục 4 chiều. `Discrete(2)` nghĩa là "chọn 1 trong 2 số nguyên 0 hoặc 1", tức hành động rời rạc.

**Observation có bao nhiêu chiều?** CartPole có 4 chiều, MountainCar có 2 chiều.

**State space liên tục hay rời rạc?** Liên tục ở cả hai môi trường, vì mỗi chiều là một số thực.

**Action space rời rạc hay liên tục?** Rời rạc ở cả hai: CartPole có 2 hành động, MountainCar có 3 hành động.

**Reward được tính như thế nào?** CartPole cho +1 mỗi bước cột còn đứng, nên càng giữ lâu càng nhiều điểm. MountainCar cho −1 mỗi bước, nên càng tới đích sớm thì tổng phạt càng nhỏ.

**Khi nào episode kết thúc?** Khi một trong hai cờ bật. `terminated` báo trạng thái kết thúc thật của bài toán: CartPole thất bại, MountainCar tới đích. `truncated` báo hết giới hạn thời gian: 500 bước với CartPole, 200 bước với MountainCar.

> **Hiểu nhanh: vì sao phải tách `terminated` và `truncated`?** Hãy tưởng tượng đang giữ cột rất tốt thì hết giờ. `terminated` nghĩa là "thua thật" (cột đổ), tương lai bằng 0. `truncated` chỉ là "trọng tài thổi còi hết giờ": nếu được chơi tiếp thì agent vẫn còn kiếm được điểm. Nếu nhầm hết giờ thành thua, thuật toán sẽ học sai rằng trạng thái tốt kia là trạng thái xấu.

**Ví dụ (CartPole, seed 42).** Ở bước 30, góc cột đạt −12,33°, `terminated=True`, return của episode là 30. Trong episode MountainCar minh họa, xe chỉ lên tới vị trí −0,43975 và dừng ở bước 200 vì `truncated=True`. [Dữ liệu từng bước](../experiments/random_baseline/results/first_episode_trace.json)

---

## Mục 3 · Random Agent và quy trình RL

> **Hiểu nhanh: Random Agent là gì và để làm gì?** Đó là agent "nhắm mắt bấm nút": mỗi bước chọn bừa một hành động, không thèm nhìn trạng thái. Nó không giỏi, nhưng là **mốc so sánh (baseline)**. Sau này một thuật toán được gọi là "học được" chỉ khi nó vượt rõ ràng mức điểm của Random. Giống như bài thi trắc nghiệm: đoán bừa cũng được khoảng 25%, phải cao hơn 25% mới chứng tỏ có hiểu bài.
>
> **Learning curve** là đồ thị return theo từng episode. Với một agent biết học, đường này đi lên dần. Đường **moving average** (trung bình trượt, cửa sổ 10 episode) làm mượt đồ thị để dễ nhìn xu hướng.
>
> **Vì sao chạy nhiều seed?** Kết quả ngẫu nhiên có thể "hên" hoặc "xui". Chạy 3 seed khác nhau rồi lấy trung bình để chắc rằng kết luận không phải do may rủi.

Vòng lặp là `reset → sample hành động → step`, cộng reward cho tới khi một trong hai cờ kết thúc bật.

```python
obs, info = env.reset(seed=42)          # bắt đầu episode
total = 0
while True:
    action = env.action_space.sample()  # chọn bừa một hành động
    obs, reward, terminated, truncated, info = env.step(action)
    total += reward                     # cộng dồn thành return
    if terminated or truncated:         # thua/thắng hoặc hết giờ
        break
```

 Mỗi môi trường chạy 100 episode cho mỗi seed 42, 1042 và 2042, tổng cộng 600 episode. [Số liệu](../experiments/random_baseline/results/phase1_summary.json) · [Learning curve CartPole](../experiments/random_baseline/plots/cartpole-v1_rewards.png) · [Learning curve MountainCar](../experiments/random_baseline/plots/mountaincar-v0_rewards.png)

|           Seed | CartPole trung bình | CartPole 50 ep đầu → 50 ep sau | MountainCar trung bình |
| -------------: | -------------------: | --------------------------------: | ----------------------: |
|             42 |                25,22 |                    27,32 → 23,12 |                −200,00 |
|           1042 |                22,17 |                    19,90 → 24,44 |                −200,00 |
|           2042 |                20,31 |                    20,78 → 19,84 |                −200,00 |
| **Gộp** |      **22,57** |          **22,67 → 22,47** |      **−200,00** |

> **Hiểu nhanh: đọc bảng thế nào?** Cột "50 ep đầu → 50 ep sau" dùng để kiểm tra agent có giỏi lên theo thời gian không. Nếu đang học thì nửa sau phải cao hơn rõ rệt. Ở đây hai con số gần như bằng nhau, nghĩa là không có tiến bộ.

**Reward trung bình của Random Agent là bao nhiêu?** CartPole đạt khoảng 22,57 và cả 300 episode đều kết thúc vì thất bại. MountainCar đạt −200 vì cả 300 episode đều hết 200 bước mà chưa tới đích.

**Có xu hướng tăng theo thời gian không?** Không. Nửa sau cao hơn nửa đầu ở một seed và thấp hơn ở hai seed, trung bình gộp gần như không đổi (22,67 → 22,47). Đồ thị MountainCar là một đường nằm ngang tại −200.

**Random Agent có hội tụ không?** Không có gì để hội tụ. Agent chọn hành động đều ngẫu nhiên ngay từ đầu và không bao giờ cập nhật policy. Đường trung bình trượt chỉ dao động quanh một mức cố định.

> **Hiểu nhanh: "hội tụ" nghĩa là gì?** Một thuật toán học sẽ thay đổi policy qua thời gian; khi policy (hoặc điểm số) ngừng thay đổi và ổn định ở một mức tốt thì gọi là hội tụ. Random Agent không có bước "học", nên không có quá trình tiến tới đâu cả. Điểm của nó dao động quanh một mức trung bình chỉ vì may rủi.

**Vì sao cần một policy học được?** Random Agent bỏ qua trạng thái. Một policy học được dùng vị trí và vận tốc để quyết định: đẩy đúng hướng để giữ cột thẳng, hoặc đổi chiều để lấy đà lên dốc. Ở Mục 4.5, policy từ DP đạt khoảng 168 điểm trên CartPole, gấp gần 7,8 lần Random.

> **Hiểu nhanh: MountainCar khó hơn CartPole ở chỗ nào?** Trong CartPole, Random vẫn ăn được khoảng 22 điểm vì mỗi bước sống sót là +1. Trong MountainCar, phần thưởng là **thưa (sparse reward)**: chưa tới đích thì mọi bước đều −1 như nhau, agent không nhận được tín hiệu nào cho biết mình "đang gần hơn". Bấm bừa thì gần như không bao giờ lấy đủ đà để tới đỉnh, nên luôn hết 200 bước với −200 điểm.

---

## Mục 4 · MDP và Dynamic Programming cho CartPole

> **Hiểu nhanh: Mục 4 đang làm gì?** Mục tiêu là dùng DP để tìm ra một policy giỏi cho CartPole. Nhưng DP có hai đòi hỏi mà CartPole không đáp ứng sẵn: (1) số trạng thái phải hữu hạn, (2) phải biết "luật chơi" $P$. Nên lab đi theo 4 bước:
>
> ```
> 4.1 Viết CartPole thành MDP  →  thấy vướng: trạng thái vô hạn, không có P
> 4.2 Rời rạc hóa              →  gỡ vướng (1): chia lưới thành 10.000 ô
> 4.3 Ước lượng P, R từ mẫu    →  gỡ vướng (2): chơi thử nhiều lần rồi đếm
> 4.4 Chạy VI / PI             →  tìm policy tốt nhất trên mô hình vừa xây
> 4.5 Đem policy ra chơi thật  →  so điểm với Random Agent
> ```

### 4.1 · Mô hình hóa CartPole dưới dạng MDP

| Thành phần                             | CartPole-v1                                                                                                                                                     |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Trạng thái $S$                       | $(x, \dot{x}, \theta, \dot{\theta})$, 4 biến liên tục                                                                                                      |
| Hành động $A$                       | $\{0, 1\}$: đẩy trái, đẩy phải                                                                                                                          |
| Chuyển trạng thái $P(s' \mid s, a)$ | Do động lực học của Gymnasium quyết định                                                                                                                |
| Reward $R$                             | +1 mỗi bước khi chưa thất bại (Gymnasium cũng cho +1 ở bước gây thất bại)                                                                          |
| Terminal                                 | Xe vượt ±2,4 hoặc cột vượt ±12°, giá trị tiếp diễn bằng 0. Giới hạn 500 bước là `truncated`, không phải trạng thái kết thúc của MDP |
| $\gamma$                               | 0,99                                                                                                                                                            |

**Vì sao CartPole không phải MDP hữu hạn?** Bốn biến trạng thái đều là số thực. Chỉ riêng vị trí xe trong khoảng 0–1 m đã có vô số giá trị, nên tập trạng thái là vô hạn.

**Vì sao không thể áp dụng trực tiếp Dynamic Programming?** DP dạng bảng cần lưu một giá trị $V(s)$ cho từng trạng thái và tính tổng $\sum_{s'} P(s' \mid s,a)\,V(s')$ trên mọi trạng thái kế tiếp. Với không gian liên tục thì không lưu được bảng, và cũng không có sẵn bảng $P$: mỗi lần gọi `step` chỉ trả về một kết quả. Vì vậy cần rời rạc hóa trạng thái và ước lượng $P$ từ dữ liệu.

> **Hiểu nhanh:** DP giống việc điền một **bảng tính**: mỗi dòng là một trạng thái, mỗi ô chứa giá trị $V$ của trạng thái đó. Bảng tính phải có số dòng hữu hạn. CartPole có vô số trạng thái, nên không có bảng tính nào đủ lớn. Thêm nữa, để điền mỗi ô, DP cần biết "từ dòng này làm hành động kia thì sang dòng nào, với xác suất bao nhiêu", mà Gymnasium không cung cấp bảng đó; nó chỉ cho chơi thử từng bước.

### 4.2 · Rời rạc hóa trạng thái

> **Hiểu nhanh: rời rạc hóa là gì?** Là **chia không gian liên tục thành các ô**, giống làm tròn số hoặc chia bản đồ thành ô cờ. Thay vì nhớ chính xác "góc cột = 0,03625 rad", ta chỉ nhớ "góc cột nằm ở ô số 5 trong 10 ô". Mỗi chiều chia thành $b$ khoảng (gọi là **bin**). CartPole có 4 chiều nên tổng số ô là $b \times b \times b \times b = b^4$. Mỗi ô coi như một trạng thái của MDP hữu hạn mới.
>
> Cách đánh số ô giống đọc số nhiều chữ số: bộ chỉ số $(5,4,5,5)$ ghép lại thành số 5455, giống như hàng nghìn–trăm–chục–đơn vị.

Mỗi chiều được chia đều thành $b$ bin. Khoảng chia: vị trí ±4,8, vận tốc xe ±4, góc ±0,418 rad, vận tốc góc ±4. Giá trị vượt biên được gán vào bin ngoài cùng. Chỉ số trạng thái là $(((i_x b + i_{\dot x})b + i_\theta)b + i_{\dot\theta})$.

Với $b = 10$ có $10^4 = 10.000$ trạng thái và 20.000 cặp $(s, a)$. Đề ghi "10!", nhưng đúng phải là $10^4$. Ví dụ, quan sát $(0{,}027;\ -0{,}202;\ 0{,}036;\ 0{,}324)$ cho bộ chỉ số $(5,4,5,5)$, tức trạng thái 5455. [Mã nguồn](../src/discretized_mdp.py)

Khảo sát số bin, giữ cố định 2.000 episode thu mẫu, trung bình 3 seed. [Đồ thị](../experiments/lab1_foundations/plots/bin_sweep.png)

> **Đọc các cột:**
>
> - **Phủ lưới:** bao nhiêu phần trăm số cặp (ô, hành động) trên toàn lưới đã từng gặp ít nhất một lần trong dữ liệu. Càng thấp thì càng nhiều ô "trắng thông tin".
> - **Top-1:** khi đưa (ô, hành động) vào mô hình, ô kế tiếp có khả năng cao nhất mà mô hình đoán có trùng với ô thật không. Giống độ chính xác của một bài đoán trắc nghiệm.
> - **Return VI / PI:** điểm thực tế khi đem policy tìm được ra chơi CartPole thật. Đây là con số quan trọng nhất.

| Bin/chiều | Số trạng thái | Phủ lưới (%) | Top-1 (%) |        Return VI |        Return PI | Bộ nhớ nếu lưu đầy đủ $P$ |
| ---------: | ---------------: | --------------: | --------: | ---------------: | ---------------: | ----------------------------------: |
|          6 |            1.296 |            4,75 |     64,93 |           169,26 |           169,26 |                            26,87 MB |
|          8 |            4.096 |            2,52 |     57,18 |           159,22 |           159,22 |                                  — |
|         10 |           10.000 |            1,65 |     54,15 |           168,14 |           168,14 |                             1,60 GB |
|         12 |           20.736 |            1,06 |     49,74 | **184,37** | **184,37** |                                  — |
|         14 |           38.416 |            0,82 |     46,69 |           176,82 |           176,88 |                                  — |
|         18 |          104.976 |            0,49 |     47,33 |           175,35 |           176,16 |                           176,32 GB |

**Nếu tăng số bin thì điều gì xảy ra?** Mỗi ô nhỏ hơn, nên sai số lượng tử hóa giảm và các tư thế gần nhau được phân biệt tốt hơn. Đổi lại, số trạng thái tăng theo $b^4$: từ 10 lên 18 bin, số trạng thái tăng khoảng 10,5 lần. Với cùng lượng dữ liệu, mỗi cặp $(s,a)$ có ít mẫu hơn, độ phủ giảm (1,65% → 0,49%) và $\hat P$ kém tin cậy hơn. Return tốt nhất ở 12 bin, còn 18 bin cho return thấp hơn dù tốn nhiều chi phí hơn.

**Trade-off giữa độ chính xác và chi phí tính toán?** Lưới mịn biểu diễn trạng thái chính xác hơn, nhưng tốn bộ nhớ, thời gian lập kế hoạch và cần nhiều mẫu hơn hẳn để ước lượng mô hình. Lưới thô rẻ và ít mẫu cũng ước lượng được, nhưng một ô gom nhiều trạng thái vật lý khác nhau, nên quá trình chỉ còn xấp xỉ Markov. Cần chọn độ phân giải ở giữa, trong thí nghiệm này là khoảng 10–12 bin.

> **Hiểu nhanh: ví dụ ảnh chụp.** Rời rạc hóa giống chọn độ phân giải ảnh. Ảnh 6×6 pixel (bin thô) rất nhẹ nhưng mờ, không phân biệt được "cột hơi nghiêng" và "cột nghiêng nhiều". Ảnh cực nét (bin mịn) thì rõ, nhưng nặng, và nếu chỉ có ít dữ liệu thì phần lớn pixel vẫn để trống vì chưa từng chụp được. Thêm bin không phải lúc nào cũng tốt hơn: bảng ở trên cho thấy 18 bin còn kém 12 bin.
>
> **"Xấp xỉ Markov" là sao?** Một ô gom nhiều trạng thái thật khác nhau. Chỉ biết "đang ở ô 5455" thì chưa đủ để đoán chính xác bước sau, vì bên trong ô đó xe có thể đang ở vị trí hơi khác. Tính Markov (chỉ cần hiện tại là đủ) không còn đúng hoàn toàn nữa.

### 4.3 · Xây dựng Model-Based MDP từ samples

> **Hiểu nhanh: "model-based từ samples" là gì?** Không ai đưa sẵn luật chơi $P$, nên ta **tự đoán luật chơi bằng cách quan sát**. Giống như muốn biết xúc xắc có cân hay không: tung 600 lần, đếm được mặt 6 xuất hiện 100 lần thì ước lượng $P(6) \approx 100/600$. Ở đây cũng vậy: cho Random Agent chơi thật nhiều, ghi lại mọi bước "đang ở ô nào, làm gì, được bao nhiêu điểm, sang ô nào", rồi đếm.

Mỗi bước của Random Agent cho một mẫu $(s, a, r, s')$ kèm hai cờ kết thúc. Mô hình được ước lượng bằng tần suất:

$$
\hat P(s' \mid s, a) = \frac{N(s,a,s')}{N(s,a)}, \qquad \hat R(s,a) = \frac{\sum r}{N(s,a)}.
$$

Bước thất bại vẫn được đếm vào $N(s,a)$ nhưng không được tính là đi tiếp, nên giá trị tiếp diễn bằng 0. Cặp chưa từng gặp có backup bằng 0.

**Ví dụ.** Trong một episode, ô 5455 với hành động 1 xuất hiện 5 lần: 3 lần ở lại ô 5455, 1 lần sang 5554, 1 lần sang 5465. Vậy $\hat P$ = 60% / 20% / 20%, và $\hat R(5455, 1) = 1$.

> **Đọc công thức:** $N(s,a)$ là "số lần đã làm $a$ ở $s$" (ở ví dụ là 5). $N(s,a,s')$ là "trong số đó, bao nhiêu lần sang $s'$" (3, 1, 1). Chia ra là được xác suất. Dấu mũ $\hat{\ }$ trên $P$ và $R$ nghĩa là "giá trị ước lượng", không phải giá trị thật.
>
> **Vì sao cùng ô, cùng hành động mà lại sang các ô khác nhau?** Môi trường CartPole thật không ngẫu nhiên, nhưng mỗi ô gom nhiều trạng thái thật khác nhau một chút, nên kết quả trông như ngẫu nhiên. Đây chính là cái giá của việc rời rạc hóa.

Khảo sát ngân sách mẫu, giữ cố định 10 bin, kiểm định trên 100 episode Random riêng cho mỗi seed. [Đồ thị](../experiments/lab1_foundations/plots/sample_budget_sweep.png)

> **Đọc các cột:**
>
> - **Phủ khi kiểm định:** cho Random chơi thêm 100 episode mới (dữ liệu chưa dùng để xây mô hình), đếm bao nhiêu phần trăm số bước rơi vào các cặp (ô, hành động) mà mô hình đã biết.
> - **Brier:** đo sai số của **cả phân phối xác suất** dự đoán, không chỉ đáp án được đoán nhiều nhất. 0 là hoàn hảo, càng nhỏ càng tốt.

| Episode thu mẫu | Số chuyển | Phủ khi kiểm định (%) | Top-1 (%) | Brier ↓ | Return VI | Return PI |
| ---------------: | ----------: | ------------------------: | --------: | -------: | --------: | --------: |
|              250 |       5.533 |                     98,59 |     52,73 |    0,619 |    146,65 |    146,65 |
|              500 |      10.989 |                     99,16 |     53,85 |    0,606 |    165,63 |    165,63 |
|            1.000 |      22.415 |                     99,62 |     53,96 |    0,602 |    179,72 |    179,72 |
|            2.000 |      44.832 |                     99,83 |     54,15 |    0,598 |    168,14 |    168,14 |
|            4.000 |      89.471 |                     99,93 |     54,02 |    0,597 |    186,28 |    186,28 |
|            8.000 |     177.880 |                     99,93 |     54,14 |    0,596 |    197,16 |    194,66 |

**Cần bao nhiêu samples để ước lượng tốt?** Không có một con số đúng cho mọi trường hợp. Với 10 bin, khoảng 2.000 episode (khoảng 45.000 chuyển) đã phủ 99,83% các bước Random Agent đi qua khi kiểm định. Tăng lên 8.000 episode chỉ thêm khoảng 0,1 điểm phần trăm độ phủ và giảm Brier rất ít. Số mẫu cần thiết tăng theo số bin, và phụ thuộc vào những vùng trạng thái mà policy cần đánh giá thực sự đi qua.

**Model ước lượng có chính xác không?** Chỉ chính xác một phần:

- **Reward:** sai số bằng 0 trên phần đã phủ, vì CartPole luôn cho +1.
- **Chuyển trạng thái:** Top-1 chỉ khoảng 54% và Brier khoảng 0,6, vì một ô chứa nhiều trạng thái vật lý nên cùng $(s,a)$ có thể dẫn tới nhiều ô khác nhau.
- **Độ phủ:** chỉ 329/20.000 cặp (1,65%) của lưới từng được gặp. Random Agent chủ yếu quanh quẩn gần vùng khởi tạo, nên mô hình có thể sai ở những vùng mà policy tốt mới đi tới.

Dù vậy, mô hình vẫn đủ tốt để lập kế hoạch: policy DP tăng return từ khoảng 22 lên khoảng 168.

> **Hiểu nhanh: vì sao phủ 99,83% mà chỉ biết 1,65% lưới?** Hai con số đo hai thứ khác nhau. Random Agent luôn bắt đầu gần trạng thái cột thẳng và đổ nhanh, nên nó **cứ đi lại mãi một vùng nhỏ**. Vùng nhỏ đó thì mô hình biết rất rõ (99,83%), nhưng phần lớn bản đồ còn lại (gần 98%) chưa từng được ghé thăm. Giống như người chỉ đi lại giữa nhà và trường: thuộc đường quanh đó, nhưng không biết gì về phần còn lại của thành phố.

### 4.4 · Áp dụng Dynamic Programming

**Value Iteration:**

$$
V_{k+1}(s) = \max_a \sum_{s'} \hat P(s' \mid s, a)\big[\hat R(s,a) + \gamma V_k(s')\big]
$$

VI dừng khi Bellman residual ≤ $10^{-5}$.

**Policy Iteration** lặp hai bước:

- **Policy Evaluation:** tính $V^\pi$ với policy $\pi$ đang giữ cố định.
- **Policy Improvement:** chọn $\pi(s) = \arg\max_a Q(s,a)$, giữ hành động cũ khi hai hành động bằng điểm.

PI dừng khi policy không đổi nữa.

> **Hiểu nhanh: VI và PI khác nhau thế nào?** Ví dụ tìm đường đi học nhanh nhất:
>
> - **VI** giống việc mỗi ngày cập nhật lại một chút ước tính "từ mỗi ngã tư tới trường mất bao lâu", cứ thế lan dần thông tin. Mỗi vòng rất rẻ, nhưng cần **rất nhiều vòng** (1.146 vòng).
> - **PI** giống việc chọn hẳn một lộ trình, đi thử và **tính kỹ** lộ trình đó mất bao lâu (Policy Evaluation), rồi sửa những chỗ rẽ chưa tối ưu (Policy Improvement). Chỉ cần **ít vòng** (7 vòng), nhưng mỗi vòng tốn công vì bước "tính kỹ" bên trong lại gồm nhiều lượt lặp.
>
> Cả hai cuối cùng cho cùng một đáp án; chỉ khác đường đi tới đáp án.
>
> **Bellman residual** là độ chênh lệch lớn nhất của $V$ giữa hai vòng liên tiếp. Khi nó nhỏ hơn $10^{-5}$ thì coi như $V$ đã đứng yên, tức là hội tụ.

Cấu hình tham chiếu: 10 bin, 2.000 episode, $\gamma = 0{,}99$, trung bình 3 seed. Thời gian đo bằng `perf_counter` và chỉ tính phần lập kế hoạch. [Mã nguồn](../src/dynamic_programming.py) · [Đồ thị hội tụ](../experiments/lab1_foundations/plots/dp_convergence.png)

| Thuật toán | Hội tụ | Vòng lặp ngoài | Lượt policy evaluation | Tổng backup |        Thời gian |
| ------------ | :------: | ----------------: | -----------------------: | -----------: | ----------------: |
| VI           |  33/33  |             1.146 |                       — |      417.508 | **20,1 ms** |
| PI           |  33/33  |       **7** |                    4.974 |      914.473 |           30,9 ms |

VI và PI cho cùng hành động ở 99,19% trạng thái, và $\max|V_{VI} - V_{PI}| \approx 0{,}001$.

**Phương pháp nào hội tụ nhanh hơn?** Tính theo số vòng lặp ngoài thì PI nhanh hơn hẳn: 7 vòng so với 1.146 vòng. Tính theo thời gian thực thì VI nhanh hơn khoảng 1,54 lần, vì mỗi vòng của PI chứa cả một lần policy evaluation gồm nhiều lượt quét.

**Phương pháp nào tốn tài nguyên hơn?** Trong cài đặt này, PI tốn hơn: gấp khoảng 2,19 lần số backup và 1,54 lần thời gian. PI còn phải lưu thêm policy, nhưng phần bộ nhớ thêm này nhỏ so với mô hình. Kết luận phụ thuộc cách cài policy evaluation, độ thưa của mô hình và tolerance.

### 4.5 · Đánh giá và so sánh DP với Random Agent

> **Hiểu nhanh: tách "lập kế hoạch" và "chơi thật".** DP chạy trên **mô hình ước lượng** (một bản đồ tự vẽ), không chạm vào trò chơi thật. Sau khi có policy, phải đem policy đó **ra chơi CartPole thật** để chấm điểm. Bản đồ vẽ sai thì kế hoạch tối ưu trên giấy vẫn có thể chơi dở ngoài đời. Vì vậy phần đánh giá dưới đây là điểm trên Gymnasium thật.
>
> **"Cùng reset seed"** nghĩa là ba policy được chơi trên đúng cùng các ván khởi đầu, giống ba thí sinh làm cùng một đề thi, để so sánh công bằng.

Random, VI và PI được đánh giá trên cùng 100 reset seed của `CartPole-v1` cho mỗi seed 42, 123 và 2026. [Đồ thị so sánh](../experiments/lab1_foundations/plots/cartpole_comparison.png)

| Policy | Return TB ± SD giữa seed |    Mức tăng so với Random | SD giữa episode |    Phân vị 10% |           Max | Số episode chạm 500 |
| ------ | -------------------------: | ---------------------------: | ---------------: | ---------------: | ------------: | --------------------: |
| Random |              21,59 ± 0,97 |                           — |            11,15 |            10,97 |         67,33 |                 0/100 |
| VI     |   **168,14 ± 3,41** | **+146,55 (≈ 7,8×)** |            66,47 | **113,80** | **500** |                 2/100 |
| PI     |   **168,14 ± 3,41** | **+146,55 (≈ 7,8×)** |            66,47 | **113,80** | **500** |                 2/100 |

**Reward trung bình:** policy DP đạt khoảng 168, gấp khoảng 7,8 lần Random (khoảng 21,6). VI và PI cho kết quả trùng nhau.

**Tốc độ hội tụ:** Random Agent không học nên không hội tụ. DP hội tụ trên MDP ước lượng chỉ trong khoảng 20–30 ms: VI sau 1.146 vòng, PI sau 7 vòng. Đây là hội tụ của bước lập kế hoạch offline. Chất lượng điều khiển được đo riêng bằng return trên môi trường thật.

**Độ ổn định:** Giữa các seed, cả hai đều ổn định (SD 0,97 với Random và 3,41 với DP). Giữa các episode, DP dao động lớn hơn (SD 66 so với 11), vì có episode trụ được tới 500 bước còn có episode đổ sớm. Dù vậy, trường hợp xấu của DP vẫn tốt hơn nhiều: phân vị 10% tăng từ 11 lên 114.

> **Đọc các chỉ số:**
>
> - **SD** (độ lệch chuẩn): điểm dao động nhiều hay ít quanh trung bình. "SD giữa seed" nhỏ nghĩa là chạy lại nhiều lần vẫn ra kết quả giống nhau.
> - **Phân vị 10%:** 10% số episode tệ nhất có điểm dưới mức này. Đây là thước đo "lúc xui nhất thì được bao nhiêu".
> - **Số episode chạm 500:** số ván giữ được cột tới hết giờ, tức điểm tối đa.
>
> **Vì sao DP chưa đạt 500 điểm mọi ván?** Vì mô hình chỉ là xấp xỉ (bin thô, dữ liệu chỉ từ Random). Đây là giới hạn của model-based DP, và là lý do các lab sau dùng phương pháp học trực tiếp.

---

## Mục 5 · Phân tích bản chất thuật toán

> **Hiểu nhanh: ý chính của cả mục.** DP là một **người lập kế hoạch giỏi nhưng cần bản đồ**. Có bản đồ chính xác thì DP tìm ra đường đi tối ưu. Nhưng DP không tự đi khám phá; bản đồ sai thì kế hoạch sai; và bản đồ quá lớn thì không vẽ, không lưu nổi.

**DP có cần environment model không?** Có. Bellman backup tính kỳ vọng trên mọi trạng thái kế tiếp, nên cần biết $P(s' \mid s,a)$ và $R(s,a)$, hoặc có một mô hình cung cấp trực tiếp các thông tin này. DP là phương pháp lập kế hoạch, không học từ tương tác.

**Vì sao phải ước lượng transition probabilities trước khi áp dụng DP?** Gymnasium không cho sẵn bảng $P$. Mỗi lần gọi `step` chỉ trả về một kết quả mẫu. Muốn tính kỳ vọng trong phương trình Bellman thì phải ước lượng $\hat P$ và $\hat R$ từ dữ liệu trước. Sau khi có mô hình, VI và PI có thể dùng lại nó nhiều lần mà không cần tương tác thêm.

**Nếu state space rất lớn (ví dụ 100.000 trạng thái) thì DP còn khả thi không?** Với bảng $P$ dày, hầu như không khả thi: 100.000 trạng thái × 2 hành động × 100.000 trạng thái kế tiếp × 8 byte ≈ 160 GB, mà mỗi vòng lặp lại phải quét toàn bộ. Nếu mô hình thưa thì vẫn làm được. Thí nghiệm với 18 bin (104.976 trạng thái) vẫn chạy được vì chỉ lưu các cạnh từng gặp, trung bình khoảng 1.036 cặp. Điều này chỉ đúng khi dữ liệu thưa. Nếu muốn phủ cả không gian, số mẫu và chi phí sẽ tăng vọt.

**Vì sao DP khó áp dụng trực tiếp cho môi trường continuous?** Có ba lý do:

1. Có vô hạn trạng thái, nên không thể lưu bảng $V(s)$ hay tính tổng trên mọi $s'$.
2. Rời rạc hóa gây sai số lượng tử hóa, làm mất tính Markov, và kích thước tăng theo hàm mũ của số chiều ($b^d$).
3. Lưới càng mịn thì càng cần nhiều mẫu để ước lượng $P$.

Với không gian liên tục, cần dùng xấp xỉ hàm hoặc mô hình có cấu trúc.

> **Hiểu nhanh: "lời nguyền số chiều" (curse of dimensionality).** Mỗi lần thêm một chiều thì số ô nhân lên $b$ lần. Với 10 bin: 1 chiều có 10 ô, 2 chiều có 100 ô, 4 chiều có 10.000 ô, 10 chiều có 10 tỷ ô. Số ô tăng theo hàm mũ, nhanh hơn nhiều so với khả năng lưu trữ và thu dữ liệu.
>
> **"Xấp xỉ hàm" là gì?** Thay vì lưu bảng $V$ cho từng ô, ta dùng một công thức hoặc mạng nơ-ron nhận vào 4 số liên tục và trả ra giá trị. Nó "tổng quát hóa": học được ở trạng thái này thì cũng đoán được cho các trạng thái gần đó. Đây là ý tưởng nền của Deep RL (ví dụ DQN) ở các lab sau.

**Ưu điểm và nhược điểm lớn nhất của model-based DP là gì?**

- **Ưu điểm:** Có mô hình rồi thì DP tìm policy tối ưu cho MDP đó một cách chính xác và có đảm bảo hội tụ. DP cũng rất tiết kiệm mẫu: chỉ cần thu dữ liệu một lần, sau đó lập kế hoạch nhiều lần offline với chi phí thấp (khoảng 20 ms ở đây).
- **Nhược điểm:** Policy chỉ tốt bằng mô hình. Sai số do rời rạc hóa và do dữ liệu thiếu vùng trạng thái (ở đây chỉ phủ 1,65% lưới) truyền thẳng vào policy. Cách làm này cũng không mở rộng được cho không gian lớn hoặc liên tục, vì gặp "lời nguyền số chiều".

---

## Tóm tắt một trang (để ôn trước khi vấn đáp)

1. **RL** = agent thử hành động, nhận reward, học cách tối đa tổng reward (return).
2. **CartPole:** 4 chiều liên tục, 2 hành động, +1 mỗi bước. **MountainCar:** 2 chiều liên tục, 3 hành động, −1 mỗi bước.
3. **Random Agent** không học, không hội tụ: CartPole khoảng 22 điểm, MountainCar luôn −200. Nó chỉ là mốc so sánh.
4. **MDP** = $(S, A, P, R, \gamma)$. CartPole không phải MDP hữu hạn vì trạng thái liên tục.
5. **DP** cần mô hình $P, R$ và số trạng thái hữu hạn, nên phải **rời rạc hóa** (10⁴ ô) rồi **ước lượng $P$ bằng cách đếm**.
6. **Nhiều bin hơn:** chính xác hơn nhưng tốn bộ nhớ hơn và cần nhiều mẫu hơn. Tốt nhất khoảng 10–12 bin.
7. **VI:** nhiều vòng rẻ (1.146 vòng, khoảng 20 ms). **PI:** ít vòng đắt (7 vòng, khoảng 31 ms). Cùng ra một policy.
8. **Policy DP** đạt khoảng 168 điểm, gấp khoảng 7,8 lần Random.
9. **Điểm yếu của DP:** phụ thuộc mô hình và không mở rộng được cho không gian lớn hoặc liên tục (lời nguyền số chiều).

---

## Giới hạn

- Chỉ dùng 3 seed và một cách chia bin đều cố định.
- Dữ liệu được thu bằng Random Agent, nên chất lượng mô hình được đo trên phân phối trạng thái của Random.
- Hai khảo sát (số bin và ngân sách mẫu) thay đổi từng yếu tố riêng, nên chưa đo tương tác giữa hai yếu tố.
