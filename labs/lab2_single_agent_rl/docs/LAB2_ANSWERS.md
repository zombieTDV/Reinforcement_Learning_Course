# Lab 2 — Kết quả thực hành và câu trả lời theo đề bài

- **Motivation/Background**: [Đề Lab 2](../../../docs/assignments/Lab2.pdf) yêu cầu cài Q-learning (Bài 1), SARSA (Bài 2), so sánh hai thuật toán và trả lời 5 câu hỏi ở phần C.
- **Purpose**: Gom kết quả thí nghiệm và câu trả lời vào một file, xếp đúng thứ tự của đề, mọi con số đều trỏ về dữ liệu gốc.
- **Overview Pipeline**: Chạy [run_lab2.py](../src/run_lab2.py) với 5 seed (EXP 1–5) → lấy số liệu từ [summary.json](../exp/lab2_td_control/results/summary.json) và hình trong [plots/](../exp/lab2_td_control/plots/) → viết phân tích.
- **Detailed Plan**: Mục 0 Cách đọc kết quả; Mục 1 Bài 1 (Q-learning); Mục 2 Bài 2 (SARSA, so sánh, epsilon decay, an toàn); Mục 3 Trả lời câu hỏi phần C; Mục 4 Hạn chế.
- **References**: [Đề Lab 2](../../../docs/assignments/Lab2.pdf), [README Lab 2](../README.md), [q_learning.py](../src/q_learning.py), [sarsa.py](../src/sarsa.py), [summary.json](../exp/lab2_td_control/results/summary.json), Gymnasium `FrozenLake-v1` / `CliffWalking-v0`, Sutton & Barto (2018) §6.4–6.5.
- **Created**: 2026-12-20T20:50:00+07:00
- **Last Updated**: 2026-12-29T11:45:00+07:00

[STATUS: COMPLETED]

---

## Mục 0 · Cách đọc kết quả

> **5W1H — Kết quả Lab 2**
> - **What**: Q-learning và SARSA dạng bảng trên `FrozenLake-v1` (4x4 và 8x8, `is_slippery` False/True) và `CliffWalking-v0`.
> - **Why**: Kiểm tra agent có học được đường đi tối ưu, Q-table có hội tụ, và khác biệt giữa off-policy và on-policy.
> - **When**: Chạy ngày 2026-12-20, thư mục chạy `runs/20261220_202827_lab2_seeds5`, seeds 0–4. Riêng EXP 5 (8x8) chạy lại ngày 2026-12-29, thư mục `runs/20261229_113211_lab2_seeds5_8x8`.
> - **Where**: CPU (macOS, Python 3.9, gymnasium 1.1.1, numpy 2.0.2). Hình ở [docs/exp/lab2_td_control/plots/](../exp/lab2_td_control/plots/), số liệu ở [summary.json](../exp/lab2_td_control/results/summary.json).
> - **Who**: Nhóm Lab 2, cho giảng viên và các thành viên trong nhóm.
> - **How**: Siêu tham số FrozenLake 4x4: `episodes=20000, α=0.1, γ=0.99, ε: 1.0 → 0.01, decay=0.9995/episode`. Mỗi con số là trung bình ± độ lệch chuẩn qua 5 seed.

Ý nghĩa các chỉ số:

| Chỉ số | Ý nghĩa và cách tính |
|---|---|
| **greedy win** | Sau khi train xong, chạy chính sách greedy (`argmax Q`, không khám phá) trong 1000 episode và đếm tỉ lệ tới được GOAL. Đây là chất lượng **chính sách cuối cùng**. |
| **train win (1k)** | Tỉ lệ thắng trong 1000 episode train cuối cùng, khi agent **vẫn đang ε-greedy**. Đây là hiệu quả **trong lúc học**. |
| **falls/run** | Tổng số lần rơi hố (hoặc rơi vực) trong toàn bộ quá trình train của một seed. |
| **len** | Số bước trung bình mỗi episode của chính sách greedy. |
| **\|V−V\*\|** | `mean_s |max_a Q(s,a) − V*(s)|`, trong đó V* là đáp án chính xác tính bằng Value Iteration ([value_iteration.py](../src/value_iteration.py)). Gần 0 nghĩa là Q-table đã **hội tụ** về giá trị tối ưu. |

---

## Mục 1 · Bài 1: Q-learning với FrozenLake

Code: [q_learning.py](../src/q_learning.py). Hình: [exp1_q_learning.png](../exp/lab2_td_control/plots/exp1_q_learning.png).

![EXP 1](../exp/lab2_td_control/plots/exp1_q_learning.png)

Q-table của Q-learning trên FrozenLake 4×4 không trơn (cách chọn hành động `a* = argmax_a Q(s, a)`):

![Q-table Q-learning 4x4 không trơn](../exp/lab2_td_control/plots/q_table_q_learning_4x4_dry.jpg)

Đối chiếu với 3 yêu cầu "Kết quả cần đạt được" của đề:

| Yêu cầu của đề | Bằng chứng |
|---|---|
| **Agent học được đường đi tối ưu** | `is_slippery=False`: đường đi greedy là `0 → 1 → 2 → 6 → 10 → 14 → 15`, đúng **6 bước**, bằng số bước tối thiểu. Win rate greedy = **1.000** ở cả 5 seed. `is_slippery=True`: win rate greedy = **0.751 ± 0.001**, gần như ngang nhau ở mọi seed (0.750–0.753). |
| **Q-table hội tụ** | Sai số so với V* giảm từ ~0.29–0.35 xuống **0.001** (không trơn) và **0.022** (trơn), rồi nằm ngang (cột 3 của hình). |
| **Tỉ lệ thắng tăng dần theo episode** | Learning curve (cột 1) đi lên khi ε giảm (nét đứt), sau đó ổn định ở ~0.99 (không trơn) và ~0.68 (trơn, vì vẫn còn ε = 0.01 và bị trượt). |

Vì sao ở map trơn trượt, sai số không về đúng 0? Vì α = 0.1 **cố định**. Mỗi bước cập nhật đều kéo Q về một mẫu ngẫu nhiên, nên Q dao động quanh Q* chứ không đứng yên. Muốn hội tụ tuyệt đối thì α phải giảm dần, theo điều kiện Robbins–Monro: Σα = ∞, Σα² < ∞.

Chính sách học được ở map trơn trượt (cột 4) trông có vẻ "lạ": ở ô START, agent chọn **←**, tức là đi vào tường. Thực ra đây là lựa chọn rất khôn. Khi bị trượt thì agent chỉ bị đẩy lên hoặc xuống, không bao giờ bị đẩy sang phải về phía hố. Agent tự phát hiện ra điều này mà không cần ai cho biết mô hình của môi trường.

---

## Mục 2 · Bài 2: SARSA với FrozenLake

Code: [sarsa.py](../src/sarsa.py). Cấu trúc giống hệt [q_learning.py](../src/q_learning.py), ba chỗ khác nhau được đánh dấu `[KHÁC 1..3]` trong code.

### 2.1 Learning curve của Q-learning và SARSA trên cùng biểu đồ, với `is_slippery` False và True

![EXP 2](../exp/lab2_td_control/plots/exp2_qlearning_vs_sarsa.png)

So sánh Q-table của SARSA trên FrozenLake 4×4 không trơn (chọn `a* = argmax_a Q(s, a)`):

![Q-table SARSA 4x4 không trơn](../exp/lab2_td_control/plots/q_table_sarsa_4x4_dry.jpg)

| FrozenLake 4x4 | Thuật toán | greedy win | train win (1k) | falls/run | len | \|V−V\*\| |
|---|---|---|---|---|---|---|
| `is_slippery=False` | Q-learning | 1.000 ± 0.000 | 0.991 | 2380 | 6.0 | 0.001 |
| `is_slippery=False` | SARSA | 1.000 ± 0.000 | 0.988 | 2389 | 6.0 | 0.038 |
| `is_slippery=True` | Q-learning | 0.751 ± 0.001 | 0.679 | 7852 | 45.6 | 0.022 |
| `is_slippery=True` | SARSA | 0.752 ± 0.001 | 0.678 | 8169 | 45.7 | 0.034 |

Nhận xét:

1. **Trơn trượt làm bài toán khó hơn rất nhiều.** Win rate giảm từ 1.0 xuống ~0.75, đường đi dài gấp ~7 lần (6 → 45 bước), và số lần rơi hố khi train tăng ~3.3 lần. Ngay cả chính sách tối ưu cũng chỉ thắng được khoảng 75% số lần, vì không có cách nào tránh hoàn toàn việc bị trượt.
2. **Trên FrozenLake 4x4, hai thuật toán gần như hòa.** Learning curve chồng lên nhau, và chính sách cuối cùng giống hệt nhau ([exp2_policies_slippery.png](../exp/lab2_td_control/plots/exp2_policies_slippery.png)). Có hai lý do:
   - Rơi hố **không bị phạt** (reward = 0, chỉ là mất cơ hội nhận +1), nên SARSA không có động lực mạnh để né xa hố.
   - ε giảm tới 0.01. Khi ε → 0, a' của SARSA gần như luôn là `argmax`, nên SARSA tiến về Q-learning.
3. **Q-learning hội tụ về V\* nhanh hơn** (cột 4: chỉ ~2500 episode, so với ~15000 của SARSA). Lý do: target `max Q(s',·)` lan truyền giá trị tốt về ngay lập tức, còn target của SARSA phải đợi chính sách ε-greedy tự đi qua những hành động tốt.
4. Ở map không trơn, win rate greedy của SARSA thỉnh thoảng tụt xuống trong lúc train (cột 2, hàng trên). Nguyên nhân là Q của SARSA bị kéo xuống bởi các bước khám phá ngẫu nhiên, nên `argmax` có lúc chọn sai tạm thời. Q-learning không bị hiện tượng này.

### 2.2 Thay đổi epsilon decay và phân tích

![EXP 3](../exp/lab2_td_control/plots/exp3_epsilon_decay.png)

FrozenLake 4x4, `is_slippery=True`, 20 000 episode, ε bắt đầu từ 1.0, `ε ← max(0.01, ε × decay)` sau mỗi episode.

| decay | ε chạm 0.01 sau | ε cuối | Thuật toán | greedy win | train win (1k) | falls/run | \|V−V\*\| |
|---|---|---|---|---|---|---|---|
| 0.99 | ~460 ep | 0.01 | Q-learning | 0.727 ± 0.025 | 0.676 | 8286 | 0.042 |
| 0.99 | | | SARSA | 0.731 ± 0.006 | 0.659 | 8725 | 0.062 |
| 0.999 | ~4 600 ep | 0.01 | Q-learning | 0.745 ± 0.006 | 0.681 | 6635 | 0.038 |
| 0.999 | | | SARSA | 0.709 ± 0.087 | 0.689 | 6700 | 0.034 |
| 0.9995 | ~9 200 ep | 0.01 | Q-learning | 0.751 ± 0.001 | 0.679 | 7852 | 0.022 |
| 0.9995 | | | SARSA | 0.752 ± 0.001 | 0.678 | 8169 | 0.034 |
| 0.9999 | ~46 000 ep | 0.135 | Q-learning | 0.752 ± 0.001 | 0.308 | 17337 | 0.024 |
| 0.9999 | | | SARSA | 0.686 ± 0.105 | 0.286 | 17601 | 0.160 |

Phân tích:

- **Decay quá nhanh (0.99): khám phá chưa đủ.** ε về 0.01 chỉ sau ~460 episode, khi Q-table còn gần như trống. Agent chốt sớm vào đường đi đầu tiên tìm được. Learning curve có dải phương sai rất rộng: có seed học được nhanh, có seed bị kẹt tới ~12 000 episode. Chính sách cuối cùng kém nhất trong bảng (Q-learning: 0.727 ± 0.025; một seed chỉ đạt 0.676).
- **Decay vừa (0.999, 0.9995): tốt nhất.** 0.999 học nhanh nhất (learning curve lên ~0.68 chỉ sau ~5 000 episode) và ít rơi hố nhất khi train (6635). 0.9995 chậm hơn nhưng ổn định nhất: 5 seed cho kết quả gần như trùng nhau (± 0.001) và Q-table sát V* nhất.
- **Decay quá chậm (0.9999): khám phá quá nhiều.** Hết 20 000 episode mà ε vẫn còn 0.135. Agent vẫn hành động ngẫu nhiên nhiều, nên tỉ lệ thắng **khi train** chỉ 0.29–0.31 và số lần rơi hố gấp đôi (~17 400).
  - **Q-learning vẫn học ra chính sách greedy tối ưu (0.752).** Đây là bằng chứng trực tiếp cho tính **off-policy**: hành động thì rất ngẫu nhiên, nhưng target `max Q` vẫn học đúng chính sách greedy.
  - **SARSA thì kém hơn và không ổn định (0.686 ± 0.105, sai số so với V* = 0.160).** SARSA học giá trị của chính chính sách ε-greedy với ε lớn, chứ không phải giá trị của chính sách greedy. Đây là bằng chứng trực tiếp cho tính **on-policy**.

### 2.3 Vì sao SARSA thường "an toàn" hơn Q-learning

FrozenLake không phạt việc rơi hố, nên khác biệt khó thấy (Mục 2.1). Để thấy rõ, mình chạy thêm **CliffWalking**. Đây là môi trường kinh điển mà hình minh họa trong đề đang dùng (trục y là "Sum of rewards", từ −100 đến 0): mỗi bước bị −1, rơi xuống vực bị −100 và bị đưa về START. ε giữ cố định = 0.1, α = 0.5, 500 episode, 5 seed.

![EXP 4](../exp/lab2_td_control/plots/exp4_cliffwalking_safety.png)

| CliffWalking | Đường đi greedy | Reward TB 100 ep cuối khi train | Số lần rơi vực / seed |
|---|---|---|---|
| Q-learning | **13 bước**, đi sát mép vực (ngắn nhất) | **−45.1** | **174.4** |
| SARSA | **17 bước**, đi vòng sát mép trên (xa vực) | **−32.8** | **51.4** |

- **Q-learning học được đường ngắn nhất**, nhưng khi đi sát mép vực với ε = 0.1, cứ thỉnh thoảng một bước ngẫu nhiên lại làm nó rơi xuống. Kết quả là nó rơi vực nhiều gấp ~3.4 lần và reward trong lúc học thấp hơn.
- **SARSA chọn đường dài hơn nhưng an toàn.** Q-values của nó đã "tính sẵn" rủi ro: đi sát vực thì thỉnh thoảng bước ngẫu nhiên sẽ rơi và bị −100. Vì vậy reward trong lúc học cao hơn.
- Lưu ý: nếu so **chính sách greedy cuối cùng** (ε = 0) thì đường của Q-learning lại tốt hơn (13 so với 17 bước). "An toàn" ở đây là an toàn **trong lúc vẫn còn khám phá**.

---

## Mục 3 · Trả lời câu hỏi phần C

### Câu 1. Nguyên lý hoạt động của Q-learning? Vì sao gọi là off-policy?

**Nguyên lý.** Q-learning học bảng `Q(s, a)` = "tổng phần thưởng (có chiết khấu) kỳ vọng nếu ở trạng thái s, làm hành động a, rồi sau đó luôn hành động tối ưu". Nó dùng **Temporal Difference (TD)**: không cần đợi hết episode, cũng không cần biết mô hình môi trường. Sau **mỗi bước** `(s, a, r, s')`, nó cập nhật:

```
Q(s, a) ← Q(s, a) + α · [ r + γ · max_a' Q(s', a') − Q(s, a) ]
                          └──────── TD target ────────┘
                          └──────────── TD error δ ───────────────┘
```

- **TD target** là ước lượng mới, "tốt hơn một chút": phần thưởng thật r cộng với giá trị ước lượng của bước sau. Kỹ thuật dùng ước lượng để cập nhật ước lượng này gọi là **bootstrapping**.
- **α** quyết định mỗi lần cập nhật kéo Q về target bao nhiêu. **γ** quyết định mức coi trọng tương lai.
- Hành động được chọn bằng **ε-greedy** để vừa khám phá, vừa khai thác.
- Lặp đủ nhiều thì Q hội tụ về Q\*, và chính sách tối ưu là `π*(s) = argmax_a Q*(s, a)`. EXP 1 cho thấy điều này: sai số so với V\* giảm về 0.001 (không trơn) và 0.022 (trơn).

**Vì sao off-policy.** Có **hai chính sách khác nhau**:
- **Behavior policy** (dùng để hành động, thu dữ liệu): ε-greedy, có khám phá ngẫu nhiên.
- **Target policy** (chính sách đang được học): greedy. Trong công thức, `max_a' Q(s', a')` giả định bước sau agent sẽ làm hành động tốt nhất, **bất kể bước sau nó có thực sự làm vậy không**.

Học về một chính sách trong khi hành động theo chính sách khác thì gọi là off-policy. Bằng chứng từ EXP 3: với decay = 0.9999, agent vẫn hành động ngẫu nhiên tới ε = 0.135 và chỉ thắng ~31% khi train, nhưng chính sách greedy nó học được vẫn tối ưu (0.752). Cũng nhờ off-policy mà Q-learning có thể học từ dữ liệu cũ hoặc dữ liệu của chính sách khác (replay buffer). Đây là nền tảng của Deep Q-Learning, như sơ đồ trang 3 của đề minh họa.

### Câu 2. So sánh công thức cập nhật của Q-learning và SARSA. Ảnh hưởng tới chiến lược học?

| | Q-learning | SARSA |
|---|---|---|
| Công thức | `Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') − Q(s,a)]` | `Q(s,a) ← Q(s,a) + α[r + γ·Q(s',a') − Q(s,a)]` |
| Bước sau dùng | hành động **tốt nhất giả định** ở s' | hành động **a' thực tế** sẽ làm (chọn bằng ε-greedy) |
| Loại | Off-policy | On-policy |
| Hội tụ về | Q\* (giá trị của chính sách tối ưu) | Q^π của chính sách ε-greedy đang dùng (→ Q\* nếu ε → 0) |
| Thứ tự trong code | chọn a → làm a → cập nhật | chọn a' **trước** khi cập nhật, rồi `a ← a'` |

Khác nhau đúng **một số hạng** trong target, nhưng ảnh hưởng tới chiến lược học là:

- **Q-learning lạc quan.** Nó đánh giá mỗi trạng thái như thể từ đó trở đi sẽ không bao giờ lỡ bước. Vì vậy nó học được đường **tối ưu nhất** (CliffWalking: 13 bước, đi sát vực) và lan truyền giá trị nhanh (EXP 2: hội tụ về V\* sau ~2500 episode, SARSA cần ~15000). Đổi lại, nó **bỏ qua cái giá của việc khám phá**: trong lúc train vẫn rơi vực 174 lần mỗi seed.
- **SARSA thực tế.** Giá trị của nó đã bao gồm cả các bước ngẫu nhiên. Trạng thái nằm cạnh chỗ nguy hiểm sẽ bị đánh giá thấp, nên nó chọn đường **an toàn hơn** (CliffWalking: 17 bước, chỉ rơi 51 lần, reward khi train −32.8 so với −45.1). Đổi lại, nó phụ thuộc vào ε: ε lớn thì chính sách cuối cùng bị lệch khỏi tối ưu (EXP 3, decay = 0.9999: 0.686 so với 0.752).

### Câu 3. Vai trò của ε-greedy? ε quá lớn / quá nhỏ thì sao?

**Vai trò.** ε-greedy giải quyết **thế cân bằng khám phá–khai thác** (exploration–exploitation):
- Với xác suất ε: làm hành động ngẫu nhiên, để thử những hành động chưa biết và tìm ra đường tốt hơn.
- Với xác suất 1−ε: làm hành động tốt nhất theo Q hiện tại, để tận dụng điều đã học.

Trong **Q-learning**, ε-greedy chỉ quyết định **dữ liệu nào được thu thập**. Nó không xuất hiện trong target, nên không làm lệch giá trị đang học. Trong **SARSA**, ε-greedy **còn xuất hiện trong target** (a' được chọn bằng ε-greedy), nên ε trực tiếp quyết định SARSA học ra giá trị của chính sách nào.

Trong code ([exploration.py](../src/exploration.py)), lúc Q toàn 0 thì `argmax` được chọn ngẫu nhiên giữa các hành động bằng nhau. Nếu dùng thẳng `np.argmax`, agent sẽ luôn đi LEFT.

**ε quá lớn** (hoặc giảm quá chậm, ví dụ decay = 0.9999 trong EXP 3):
- Agent gần như đi ngẫu nhiên, không khai thác được điều đã học. Tỉ lệ thắng khi train chỉ 0.29–0.31 (so với ~0.68), số lần rơi hố gấp đôi (~17 400 so với ~7 800).
- Học chậm và tốn tài nguyên.
- Với SARSA: chính sách cuối cùng bị lệch và không ổn định (0.686 ± 0.105).

**ε quá nhỏ** (hoặc giảm quá nhanh, ví dụ decay = 0.99 trong EXP 3):
- Khám phá chưa đủ. Agent chốt sớm vào đường đi đầu tiên tìm được, có thể là đường kém, và không bao giờ phát hiện đường tốt hơn.
- Bỏ lỡ nhiều cặp (s, a), nên Q-table của chúng không được học (sai số so với V\* lớn nhất bảng: 0.042 và 0.062).
- Kết quả phụ thuộc nhiều vào may rủi. Dải phương sai giữa các seed rất rộng, có seed kẹt tới ~12 000 episode. Q-learning greedy chỉ đạt 0.727 ± 0.025.
- Trường hợp cực đoan ε = 0 với Q khởi tạo bằng 0 trong FrozenLake: reward chỉ có khi tới GOAL, nên agent có thể không bao giờ tới được GOAL và không bao giờ học được gì.

**Cách làm tốt:** bắt đầu với ε = 1.0 rồi giảm dần (decay theo episode), giữ một ngưỡng nhỏ ε_min. Ở EXP 3, decay 0.999–0.9995 cho kết quả tốt và ổn định nhất.

### Câu 4. Môi trường rủi ro cao: Q-learning hay SARSA học an toàn hơn? Vì sao?

**SARSA học an toàn hơn** (khi agent vẫn còn khám phá, tức là ε > 0).

**Vì sao:**
- SARSA là on-policy: target `r + γ·Q(s', a')` dùng hành động a' thực sự được chọn bằng ε-greedy. Nếu s' nằm cạnh trạng thái nguy hiểm, thì thỉnh thoảng a' sẽ là bước ngẫu nhiên rơi vào đó, và Q(s', a') nhỏ kéo Q(s, a) xuống theo. Kết quả là **các trạng thái gần chỗ nguy hiểm bị đánh giá thấp**, và agent học cách tránh xa chúng.
- Q-learning dùng `max_a' Q(s', a')`, tức là giả định bước sau luôn đi đúng. Nó **không bao giờ "thấy"** rủi ro do chính việc khám phá gây ra, nên chọn đường sát nguy hiểm nhất miễn là ngắn nhất. Khi hành động thật với ε > 0, nó trả giá bằng việc rơi thường xuyên.

**Bằng chứng (EXP 4, CliffWalking, ε = 0.1):** SARSA đi đường xa vực (17 bước), chỉ rơi **51.4 lần** mỗi seed, reward khi train **−32.8**. Q-learning đi sát vực (13 bước), rơi **174.4 lần**, reward **−45.1**. Đây chính là hiện tượng trong hình minh họa của đề: đường SARSA nằm trên đường Q-learning.

**Lưu ý khi áp dụng:**
- Mức độ khác biệt phụ thuộc vào việc môi trường có **phạt** khi gặp nguy hiểm hay không. FrozenLake không phạt rơi hố (chỉ kết thúc với reward 0), nên trên FrozenLake 4x4 khác biệt rất nhỏ (Mục 2.1).
- Nếu ε → 0 thì SARSA tiến về Q-learning, và hai thuật toán sẽ ra cùng một chính sách.
- Trong thực tế (robot, xe tự lái), nơi **mỗi lần thất bại trong lúc học đều tốn kém**, tính chất này của SARSA rất có giá trị.

### Câu 5. Đồ thị reward dao động mạnh / không tăng: ba nguyên nhân và cách khắc phục

| # | Nguyên nhân | Dấu hiệu | Cách khắc phục |
|---|---|---|---|
| 1 | **Khám phá không hợp lý.** ε quá lớn hoặc giảm quá chậm thì agent cứ đi ngẫu nhiên. ε quá nhỏ hoặc giảm quá nhanh thì agent kẹt ở chính sách kém. | Decay = 0.9999: curve đi lên rất chậm, train win chỉ ~0.3. Decay = 0.99: curve chững lại rất lâu, các seed khác nhau nhiều (EXP 3). | Bắt đầu ε = 1.0 rồi giảm dần; chọn decay sao cho ε chạm ε_min ở khoảng 30–50% tổng số episode; giữ ε_min nhỏ (0.01). Khi đánh giá thì đặt ε = 0. |
| 2 | **Learning rate α không phù hợp.** α quá lớn thì Q bị kéo qua lại theo từng mẫu ngẫu nhiên. α quá nhỏ thì học rất chậm, curve như không tăng. | CliffWalking với α = 0.5: curve dao động mạnh. Một seed của SARSA còn có Q bị dao động đến mức chính sách greedy đi vòng lặp giữa 2 ô và không tới được GOAL (greedy win của SARSA = 0.8 ± 0.4). | Giảm α (ví dụ 0.1), hoặc giảm α dần theo thời gian hoặc theo số lần thăm (s, a), ví dụ `α = 1/N(s,a)`. Kiểm tra hội tụ bằng sai số so với V\* hoặc mức thay đổi của Q. |
| 3 | **Môi trường ngẫu nhiên và reward thưa.** Với `is_slippery=True`, cùng một chính sách cũng lúc thắng lúc thua, và reward mỗi episode chỉ là 0 hoặc 1. | Curve thô của FrozenLake nhảy giữa 0 và 1. Chính sách tối ưu cũng chỉ thắng ~75% (map 4x4 trơn). | Vẽ **trung bình trượt** (500 episode) thay vì reward thô; chạy **nhiều seed** và vẽ trung bình ± độ lệch chuẩn; tách riêng **đánh giá greedy** khỏi reward lúc train; tăng số episode; với map lớn (8x8) thì tăng giới hạn bước và giảm ε chậm hơn. |

Thêm một số nguyên nhân khác hay gặp khi tự code:
- **Lỗi xử lý trạng thái kết thúc.** Nếu vẫn cộng `γ·max Q(s')` khi đã `terminated` thì giá trị sẽ sai. Ngược lại, nếu coi `truncated` (hết giờ) là kết thúc thì cũng sai.
- **Lỗi SARSA:** chọn lại hành động mới ở đầu vòng lặp thay vì dùng a' đã chọn.
- **`argmax` không tie-break ngẫu nhiên**, khiến agent lúc đầu luôn đi một hướng.
- **γ quá nhỏ**, nên phần thưởng ở xa (GOAL) gần như không lan truyền về START.

Ba lỗi đầu đều có unit test riêng trong [test_td_agents.py](../tests/test_td_agents.py).

---

## Mục 4 · Mở rộng và hạn chế

- **FrozenLake 8x8** (EXP 5, [exp5_frozenlake_8x8.png](../exp/lab2_td_control/plots/exp5_frozenlake_8x8.png), 100 000 episode, giới hạn 200 bước, 5 seed): Q-learning đạt **0.891 ± 0.002**, SARSA đạt **0.886 ± 0.008**. So với bản chạy đầu tiên, chỉ đổi hai siêu tham số:

  | Cấu hình 8x8 | Q-learning | SARSA | Thắng tối đa của chính sách tối ưu theo γ |
  |---|---|---|---|
  | Cũ: γ = 0.99, α = 0.1 cố định | 0.838 ± 0.067 | 0.820 ± 0.039 | 0.863 |
  | Mới: γ = 0.995, α giảm 0.1 → 0.005 | **0.891 ± 0.002** | **0.886 ± 0.008** | 0.894 |

  - **γ = 0.995**: đường đi trên 8x8 dài (~100 bước), nên γ = 0.99 ưu tiên đi nhanh hơn là đi chắc. Cột cuối tính chính xác từ mô hình môi trường, trong giới hạn 200 bước.
  - **α giảm dần**: Q bớt dao động theo mẫu ngẫu nhiên ở cuối quá trình train, nên không còn seed nào bị tụt (trước đây có seed chỉ đạt 0.705).
  - Siêu tham số được chọn trên các seed riêng (100–106), không dùng seed báo cáo 0–4 làm tập dò.
- **Q-table chưa hội tụ tuyệt đối** khi α cố định trong môi trường ngẫu nhiên (Mục 1). Đây là đặc tính của cách cài đặt, không phải lỗi.
- **CliffWalking với α = 0.5** cho thấy SARSA có thể ra chính sách greedy bị lặp khi Q còn dao động (1/5 seed). Mình giữ nguyên kết quả này để minh họa Câu 5, không chỉnh siêu tham số để làm đẹp số liệu.
- Kết luận dựa trên 5 seed. Những chênh lệch nhỏ hơn độ lệch chuẩn (ví dụ 0.751 so với 0.752 ở Mục 2.1) không nên coi là khác biệt thật.

**Tái tạo kết quả:**

```bash
python -m labs.lab2_single_agent_rl.src.run_lab2 --with-8x8
python -m pytest labs/lab2_single_agent_rl/tests -q
```
