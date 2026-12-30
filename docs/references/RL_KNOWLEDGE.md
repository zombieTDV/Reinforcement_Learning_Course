# Tổng quan Kiến thức Reinforcement Learning (`RL_KNOWLEDGE.md`)

- **Motivation/Background**: Người mới chuyển từ Machine Learning / Deep Learning truyền thống sang Reinforcement Learning (RL) thường nhầm lẫn giữa dữ liệu tĩnh có nhãn với tương tác tuần tự không dừng, giữa planning trên mô hình với học từ tương tác, và dễ bỏ sót các chi tiết kỹ thuật khi huấn luyện hoặc suy luận (seed, tiền xử lý, `terminated` vs `truncated`, checkpoint).
- **Purpose**: Cung cấp tài liệu tham chiếu độc lập, ngắn gọn về kiến thức tổng quan toàn ngành Reinforcement Learning — từ thuật ngữ cốt lõi, khác biệt với Deep Learning, Dynamic Programming đến vòng đời dự án, pipeline huấn luyện/inference và các lưu ý triển khai dùng chung cho toàn học phần.
- **Overview Pipeline**: Hệ thống hóa các nền tảng chung của RL thành 8 mục tra cứu nhanh, áp dụng xuyên suốt mọi hướng bài toán (DP, Tabular TD, DQN, Policy Gradient, Offline RL) và các track lab trong repository.
- **Detailed Plan**: §1 Thuật ngữ RL; §2 RL khác Deep Learning pipeline ở đâu; §3 Dynamic Programming (model-based planning); §4 Vòng đời dự án RL; §5 Pipeline huấn luyện; §6 Pipeline inference; §7 Evaluation (Đánh giá trong RL); §8 Vấn đề kỹ thuật dễ quên & cấu trúc code gợi ý.
- **References**: [docs/README.md](../README.md), [docs/references/README.md](README.md), [docs/DEFINE.md](../DEFINE.md), [docs/DESIGN.md](../DESIGN.md), [LOGGING_CHECKPOINT_RULES.md](../../agents/rules/LOGGING_CHECKPOINT_RULES.md), [RESULTS_REPORTING.md](../../agents/rules/RESULTS_REPORTING.md), [MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md), [Gymnasium Docs](https://gymnasium.farama.org/).
- **Created**: 2026-12-21T11:40:00+07:00
- **Last Updated**: 2026-12-29T16:51:05+07:00

`[STATUS: ACTIVE]`

---

## Table of Contents

- [1. Thuật ngữ RL](#1-thuật-ngữ-rl)
- [2. RL khác Deep Learning pipeline ở đâu](#2-rl-khác-deep-learning-pipeline-ở-đâu)
- [3. Dynamic Programming (model-based planning)](#3-dynamic-programming-model-based-planning)
- [4. Vòng đời dự án RL](#4-vòng-đời-dự-án-rl)
- [5. Pipeline huấn luyện](#5-pipeline-huấn-luyện)
- [6. Pipeline inference](#6-pipeline-inference)
- [7. Evaluation (Đánh giá trong RL)](#7-evaluation-đánh-giá-trong-rl)
- [8. Vấn đề nhỏ nhưng quan trọng](#8-vấn-đề-nhỏ-nhưng-quan-trọng)

---

## 1. Thuật ngữ RL

### Khung bài toán

| Thuật ngữ | Ý nghĩa |
| :--- | :--- |
| Agent / Environment | Bộ ra quyết định / thế giới phản hồi |
| State $s$, Action $a$, Reward $r$ | Trạng thái, hành động, phần thưởng tức thời |
| Transition $P(s' \mid s,a)$ | Xác suất sang trạng thái kế tiếp |
| Episode | Một lượt chơi từ đầu đến khi kết thúc |
| Terminated / Truncated | Kết thúc thật (thất bại / đạt đích) / bị cắt do hết giới hạn bước |
| MDP $(S,A,P,R,\gamma)$ | Khung toán học của bài toán |
| Discount $\gamma$ | Hệ số giảm giá trị thưởng tương lai |
| Random Agent | Tác nhân chọn hành động ngẫu nhiên đều (trong Gymnasium là `env.action_space.sample()`), bỏ qua hoàn toàn state & reward, không học — dùng làm mốc chuẩn tối thiểu (baseline) |

### Mục tiêu

| Thuật ngữ | Ý nghĩa |
| :--- | :--- |
| Return $G_t=\sum_k \gamma^k r_{t+k}$ | Tổng thưởng chiết khấu |
| Policy $\pi(a \mid s)$ | Quy tắc chọn action (thứ cần học) |
| Value $V^\pi(s)$ | Return kỳ vọng từ $s$ khi theo $\pi$ |
| Q-value $Q^\pi(s,a)$ | Như trên nhưng bắt buộc làm $a$ trước |
| Optimal $V^*, Q^*, \pi^*$ | Bản tốt nhất có thể |

### Phương trình

- **Bellman expectation / optimality:** $V$ của state này biểu diễn qua $V$ của state kế.
- **Backup:** cập nhật giá trị của **một** state.
- **Sweep:** một lượt duyệt **toàn bộ** state (mỗi state backup một lần).
- **Contraction:** tính chất khiến lặp Bellman luôn hội tụ (hệ số $\gamma$).

### Phân loại thuật toán

- **Model-Based vs Model-Free:**
  - **Model-Based:** Biết trước hoặc ước lượng được **luật chuyển & phần thưởng $(P, R)$** của môi trường → có thể tự mô phỏng/lập kế hoạch (*planning*) trước khi chơi (VD: DP, Dyna, MuZero).
  - **Model-Free:** **Không cần $(P, R)$** — coi môi trường như hộp đen, tương tác thử–sai trực tiếp để học thẳng $V, Q$ hoặc $\pi$ từ trải nghiệm $(s, a, r, s')$ (VD: MC, Q-Learning, DQN, PPO).
- **Planning / Learning:** Tính tối ưu trên model đã có / Học trực tiếp từ tương tác thật.
- **Prediction / Control:** Chấm điểm một policy cho trước ($V^\pi$) / Tìm policy tối ưu ($\pi^*$).
- **On-policy / Off-policy:** Học từ chính policy đang chạy (SARSA, PPO) / Học từ dữ liệu của policy khác hoặc replay buffer (Q-Learning, DQN, SAC).

#### 3 cách học / tính giá trị cốt lõi: DP vs MC vs TD

| Phương pháp | Cần model $(P, R)$? | Cách cập nhật | Đặc trưng ngắn gọn |
| :--- | :---: | :--- | :--- |
| **DP** *(Dynamic Programming)* | **Có** | Quét toàn bộ nhánh $s'$ bằng công thức Bellman | Tính toán *offline* (planning), hội tụ chuẩn nhưng cần biết $(P, R)$ và state rời rạc |
| **MC** *(Monte Carlo)* | Không | Chơi **hết trọn 1 episode** rồi cập nhật theo tổng thưởng thật $G_t$ | Không lệch (unbiased), nhưng dao động cao và chỉ dùng cho bài toán có điểm kết thúc |
| **TD** *(Temporal Difference)* | Không | Đi **1 bước** cập nhật ngay bằng $r + \gamma V(s')$ *(bootstrapping)* | Lai ưu điểm của MC & DP: không cần $(P, R)$, học ngay từng bước (VD: SARSA, Q-Learning) |

#### Ước lượng (Estimate) & Bootstrap

- **Ước lượng (Estimate):** Con số tính từ dữ liệu hoặc từ dự đoán, **không phải giá trị thật** (vì giá trị thật không biết được). Dấu mũ ($\hat{P}$) nghĩa là *"ước lượng của"*, và ước lượng tốt dần lên khi có thêm dữ liệu hoặc thêm vòng lặp:

| Giá trị thật (không biết) | Ước lượng (thứ ta có) |
| :--- | :--- |
| $P(s' \mid s,a)$ | $\hat{P}$ (đếm tần suất từ dữ liệu mẫu) |
| $V^\pi(s)$ | Bảng/hàm $V$ đang cập nhật |
| $Q^*(s,a)$ | Bảng/hàm $Q$ đang cập nhật |

- **Bootstrap:** Cập nhật **một ước lượng bằng một ước lượng khác** (chưa phải kết quả thật cuối cùng — nghĩa đen *"tự kéo mình lên bằng dây giày"*). Ví dụ khi cập nhật $V(s)$:
  - **Không bootstrap (MC):** Chờ chơi hết episode, lấy return thật (VD sống 30 bước → $G \approx 26$), đẩy $V(s)$ về phía đó.
  - **Bootstrap (TD, DP):** Không chờ hết ván — dùng ngay $r + \gamma V(s')$, trong đó $V(s')$ cũng chỉ là ước lượng hiện tại.

#### Tabular vs Function Approximation

| Cách biểu diễn | Bản chất | Dùng khi nào | Ưu / Nhược điểm |
| :--- | :--- | :--- | :--- |
| **Tabular** *(Dạng bảng)* | Lưu giá trị từng state/action vào bảng tra cứu $V[s], Q[s,a]$ | State rời rạc, số lượng nhỏ | Chính xác, dễ hội tụ; nhưng **nổ bảng** khi state liên tục/nhiều chiều |
| **Function Approximation** *(Xấp xỉ hàm)* | Dùng hàm có tham số (tuyến tính, Tile Coding, mạng neural) dự đoán $V_\theta, Q_\theta, \pi_\theta$ | State liên tục hoặc cực lớn (ảnh, robot...) | **Tổng quát hóa** được sang state chưa gặp; nhưng khó chỉnh và dễ mất ổn định |

### Khám phá

- **Exploration vs Exploitation:** thử cái mới / dùng cái đã biết tốt.
- **$\varepsilon$-greedy:** xác suất $\varepsilon$ chọn action ngẫu nhiên, xác suất $1-\varepsilon$ chọn action tối ưu hiện tại.

---

## 2. RL khác Deep Learning pipeline ở đâu

| Tiêu chí | Deep Learning | Reinforcement Learning |
| :--- | :--- | :--- |
| Dữ liệu | Dataset cố định, có nhãn | Tự sinh từ tương tác, không có nhãn đúng |
| Tín hiệu học | Loss so với label | Reward (thưa, trễ) |
| Phân phối dữ liệu | Cố định (i.i.d.) | Đổi theo policy (non-stationary) |
| Vấn đề cốt lõi | Overfit / generalize | Credit assignment, exploration |
| Đánh giá | Accuracy trên test set | Return trung bình trên nhiều episode |
| Hội tụ | Loss giảm | Return tăng, thường dao động mạnh |

**Ánh xạ nhanh:** Dataset → Environment (replay buffer nếu off-policy) · Model $f_\theta(x)$ → Policy $\pi_\theta(s)$ hoặc $Q_\theta(s,a)$ · Epoch → Episode · Loss → TD/Bellman error · Test accuracy → Average return.

---

## 3. Dynamic Programming (model-based planning)

> DP không dùng samples trực tiếp và không có episode: nó chạy trên model $(\hat{P},\hat{R})$ đã có.

**Value Iteration (VI)**

$$V_{k+1}(s)=\max_a\sum_{s'}\hat{P}(s' \mid s,a)\big[\hat{R}(s,a)+\gamma V_k(s')\big]$$

$$\pi(s)=\arg\max_a\sum_{s'}\hat{P}(s' \mid s,a)\big[\hat{R}(s,a)+\gamma V(s')\big]$$

Dừng khi $\max_s|V_{k+1}(s)-V_k(s)|<\varepsilon$.

**Policy Evaluation (PE)**

$$V_{k+1}(s)=\sum_{s'}\hat{P}(s' \mid s,\pi(s))\big[\hat{R}(s,\pi(s))+\gamma V_k(s')\big]$$

$$V^\pi=R_\pi+\gamma P_\pi V^\pi\;\Rightarrow\;V^\pi=(I-\gamma P_\pi)^{-1}R_\pi$$

**Policy Iteration (PI):** lặp Evaluation (tính $V^\pi$) rồi Improvement ($\pi'=\arg\max_a\sum_{s'}\hat{P}[\hat{R}+\gamma V^\pi]$), dừng khi $\pi'=\pi$.

| Tiêu chí | VI | PI |
| :--- | :--- | :--- |
| Số vòng ngoài | Nhiều | Ít |
| Chi phí mỗi vòng | 1 sweep, $O(\lvert A\rvert\cdot\text{nnz})$ | PE đầy đủ (nhiều sweep hoặc $O(S^3)$ nếu giải trực tiếp) |
| Hội tụ | Tiệm cận | Chính xác, hữu hạn bước |

VI là trường hợp riêng của PI khi PE chỉ chạy 1 sweep (modified policy iteration).

---

## 4. Vòng đời dự án RL

Vòng lõi: quan sát $s_t$ → chọn $a_t=\pi(s_t)$ → env trả $r_t,s_{t+1}$ → cập nhật → lặp.

1. **Định nghĩa MDP** ($S,A,R,\gamma$, terminal/truncated). Reward sai thì agent học sai.
2. **Dựng môi trường** (`gymnasium`, seed, wrapper).
3. **Chọn hướng giải**

| Tình huống | Chọn |
| :--- | :--- |
| Có/ước lượng được model, state rời rạc nhỏ | DP: VI, PI |
| Không có model, state rời rạc | Q-learning, SARSA |
| State liên tục, action rời rạc | DQN |
| Action liên tục | PPO, SAC, DDPG |
| Chỉ có log cũ | Offline RL |

4. **Thu thập kinh nghiệm** (random/behavior policy hoặc policy đang học với exploration; replay buffer nếu off-policy).
5. **Học** (planning trên model hoặc learning từ tương tác).
6. **Đánh giá** (tắt exploration, ≥100 episodes, nhiều seed, so baseline Random).
7. **Tinh chỉnh và triển khai** ($\gamma$, lr, reward shaping, kiến trúc; đóng gói `obs → action`).

**Thư viện phổ biến:** `gymnasium`, `stable-baselines3`, `CleanRL`, `PyTorch`, `TensorBoard`/`wandb`, `numpy`, `scipy.sparse`.

Khác DL: không có bước "chuẩn bị dataset" riêng — dữ liệu sinh ra trong lúc học nên các bước 4, 5, 6 lặp xen kẽ.

---

## 5. Pipeline huấn luyện

```text
config → seed → tạo env → khởi tạo agent
→ [ rollout → lưu buffer → update → log ]  (lặp)
→ eval định kỳ (tắt exploration) → checkpoint → chọn best model
```

| Bước | Việc làm |
| :--- | :--- |
| Config | Gom hyperparameter ($\gamma$, lr, $\varepsilon$, batch, bins...) vào 1 file YAML/dict |
| Seed | `random`, `numpy`, `torch`, `env.reset(seed=)` |
| Env | `gymnasium`, wrapper, vectorized env nếu cần |
| Rollout | Agent tương tác, có exploration |
| Update | Tabular: cập nhật bảng. DQN/PPO: gradient step |
| Eval | Env riêng, ≥10–100 episodes, deterministic |
| Checkpoint | Lưu định kỳ và lưu riêng bản best theo eval return |

**Thư viện hỗ trợ:** `stable-baselines3` (`EvalCallback`, `CheckpointCallback`), `TensorBoard`/`wandb`, `PyYAML`. Trong repository này, mọi vòng huấn luyện phải chạy bằng script có checkpoint phục hồi đầy đủ theo [LOGGING_CHECKPOINT_RULES.md](../../agents/rules/LOGGING_CHECKPOINT_RULES.md).

---

## 6. Pipeline inference

```text
load model + (config, preprocessing) → env.reset
→ lặp: obs → tiền xử lý → policy → action → env.step
```

- Dùng **đúng tiền xử lý lúc train** (discretizer, normalize). Sai chỗ này là lỗi phổ biến nhất.
- Tắt exploration: $\arg\max$ (tabular) hoặc `deterministic=True` (SB3).
- Triển khai: đóng gói `act(obs) -> action`, export ONNX/TorchScript nếu dùng mạng, log return khi chạy thật.

---

## 7. Evaluation (Đánh giá trong RL)

### 7.1. Khác biệt cốt lõi: Model-Based DP vs Model-Free RL

| Nhánh thuật toán | Có Reward Learning Curve theo episode? | Biểu đồ hội tụ chính | Cách đánh giá kết quả cuối |
| :--- | :---: | :--- | :--- |
| **Model-Free** *(MC, SARSA, Q-Learning, DQN, PPO)* | **Có** — agent tương tác và học qua từng episode | Return trung bình (moving average) tăng dần theo episode/step | Tắt exploration, đánh giá trên nhiều episode & nhiều seed |
| **Model-Based DP** *(VI, PI)* | **Không** — giải hoàn toàn *offline* trên $(\hat{P}, \hat{R})$, không chơi ván thật nào trong lúc giải | **Bellman residual** $\max_s\lvert\Delta V\rvert$ giảm dần về $0$ theo vòng lặp | Cố định $\pi^*$, đánh giá phân phối return trên môi trường thật |

### 7.2. Đánh giá Model-Based MDP + DP theo 3 tầng

1. **Tầng 1 — Đánh giá Mô hình ước lượng $(\hat{P}, \hat{R})$ *(trước khi chạy DP)*:**
   - **Độ phủ dữ liệu:** tỉ lệ cặp $(s, a)$ đã có mẫu (`coverage`) và số mẫu nhỏ nhất (`n_min`) để phát hiện lỗ hổng/thưa mẫu.
   - **Độ sát động lực học (Model vs Real):** chạy rollout cùng một policy (VD Random) trong mô hình $\hat{P}$ và trên môi trường thật, so phân phối độ dài/return (khoảng cách **Wasserstein / KS**) và tỉ lệ dừng sớm do gặp cặp chưa từng thấy (`unseen_stop`).
2. **Tầng 2 — Đánh giá Quá trình giải DP *(VI vs PI)*:**
   - **Đường hội tụ:** $\max_s \lvert V_{k+1}(s) - V_k(s) \rvert < \varepsilon$ (VI) hoặc policy ổn định $\pi' = \pi$ (PI).
   - **Chi phí tính toán & tính nhất quán:** số vòng ngoài, tổng lượt sweep, wall-clock time, RAM đỉnh và độ khớp hành động giữa $\pi_{\text{VI}}$ và $\pi_{\text{PI}}$.
3. **Tầng 3 — Đánh giá Policy cuối $\pi^*$ trên môi trường thật *(sau khi giải xong)*:**
   - Cố định bảng $\pi^*$ (không học thêm), chạy $\ge 100$ episodes thật (khuyến nghị ghép cặp `reset_seed` với **Random Agent** baseline).
   - Xem **phân phối return** (Boxplot / Histogram): `mean ± std`, `min`, phân vị thấp (`p10`), tỉ lệ thất bại (`terminated`) và tỉ lệ đạt mục tiêu (`truncated` / thắng).
   - **Kiểm tra trực giác vật lý:** trực quan hóa **heatmap $V^*(s)$ và $\pi^*(s)$** để xác nhận policy hành xử hợp lý chứ không chỉ ăn may điểm số.

### 7.3. Nguyên tắc đánh giá chung cho mọi bài RL

- **Tắt exploration khi đánh giá:** dùng $\arg\max_a Q(s, a)$ hoặc `deterministic=True`, không lấy return lúc đang khám phá làm kết quả cuối.
- **So với baseline & nhiều seed:** luôn đối chiếu với mốc tối thiểu (Random Agent), chạy nhiều seed và báo `mean ± std` kèm đầy đủ ngữ cảnh 5W1H theo [RESULTS_REPORTING.md](../../agents/rules/RESULTS_REPORTING.md).

---

## 8. Vấn đề nhỏ nhưng quan trọng

### Resume / checkpoint

- Lưu đầy đủ: trọng số, optimizer, bước hiện tại, replay buffer (off-policy), RNG state (chi tiết định dạng tại [LOGGING_CHECKPOINT_RULES.md](../../agents/rules/LOGGING_CHECKPOINT_RULES.md)).
- SB3: `model.save()`, `model.save_replay_buffer()`, load rồi `learn(..., reset_num_timesteps=False)`.
- Tabular: lưu `V`, `π`, bảng đếm bằng `np.save`/`.npz`.

### Dễ quên nhưng quan trọng

- Lưu thống kê normalize (`VecNormalize`, bounds của discretizer) cùng model.
- Reproducibility: ghi version thư viện, seed, git commit.
- Chạy 3–5 seed, báo `mean ± std` kèm bối cảnh 5W1H theo [RESULTS_REPORTING.md](../../agents/rules/RESULTS_REPORTING.md).
- Best model ≠ model cuối (return có thể tụt trong RL).
- Eval tách khỏi train, không kết luận từ return lúc exploration.
- Early stopping khi eval return đạt ngưỡng.
- Log đủ: return, độ dài episode, loss, $\varepsilon$, $\max|\Delta V|$.
- Reward scaling/clipping nếu reward có biên độ lớn.
- `Truncated ≠ Terminated`: chỉ đặt $V=0$ khi `terminated` thật.

### Cấu trúc code gợi ý

Tách `train.py` (có `--resume`), `evaluate.py`, `infer.py` dùng chung 1 file config và 1 module tiền xử lý. Viết sẵn hàm `evaluate(policy_fn, env, n_episodes, seed)` dùng chung cho mọi thuật toán và baseline.
