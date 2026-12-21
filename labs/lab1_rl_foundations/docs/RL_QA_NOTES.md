# Ghi chú Hỏi–Đáp nhanh RL & MDP — Phiên 17/12/2026 (`RL_QA_NOTES.md`)

- **Motivation/Background**: Trong phiên trao đổi ngày `2026-12-17` với Antigravity, có 5 thắc mắc nền tảng hay gây nhầm nhất khi làm Lab 1 (điều kiện `terminated`/`truncated`, bản chất $P(s' \mid s, a)$, tính tất định vs ngẫu nhiên khi chia bin, nghĩa của từ "Model" trong RL, và lý do phải kiểm định Model trước khi chạy DP).
- **Purpose**: Tổng hợp lại 5 câu hỏi và câu trả lời bằng ngôn ngữ tự nhiên, ngắn gọn, dễ nhớ, gắn đúng đường dẫn mã nguồn trong repository hiện tại kèm phần lưu ý cuối trang để ôn nhanh trước khi vấn đáp.
- **Overview Pipeline**: Trích xuất toàn bộ 5 lượt hỏi–đáp từ phiên `2026-12-17` → viết gọn lại theo văn giải thích tự nhiên → ánh xạ liên kết chéo sang mã nguồn và báo cáo thực nghiệm của Lab 1 → đúc kết bảng lưu ý dễ nhầm.
- **Detailed Plan**: §1 Q1 (`terminated` vs `truncated` ở `CartPole-v1`); §2 Q2 ($P(s' \mid s, a)$ là gì — What/Why/When/Which); §3 Q3 (Transition tất định hay ngẫu nhiên); §4 Q4 ("Model" trong Mục 4.3 là gì & có chính xác không); §5 Q5 (Tại sao phải kiểm định Model trước DP); §6 Lưu ý nhanh dễ nhầm khi vấn đáp.
- **References**: [LAB1_KNOWLEDGE.md](LAB1_KNOWLEDGE.md), [QUESTIONS.md](QUESTIONS.md), [PHASE2_REPORT.md](PHASE2_REPORT.md), [PHASE3_REPORT.md](PHASE3_REPORT.md), [FINAL_REPORT.md](FINAL_REPORT.md), [model_audit.py](../src/model_audit.py), [run_phase2_audit.py](../src/run_phase2_audit.py), [phase3_dp_core.py](../src/phase3_dp_core.py), [nb_10/metrics.json](../experiments/phase3_dp/results/nb_10/metrics.json), [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T14:07:00+07:00
- **Last Updated**: 2026-12-21T14:07:00+07:00

`[STATUS: ACTIVE]`

---

## Table of Contents

- [Q1. CartPole có phải `terminated` khi `±2.4` / `±12°`, còn `truncated` khi đạt 500 reward?](#q1-cartpole-có-phải-terminated-khi-24--12-còn-truncated-khi-đạt-500-reward)
- [Q2. Trong MDP, `P(s' | s, a)` là gì? (What / Why / When / Which)](#q2-trong-mdp-ps--s-a-là-gì-what--why--when--which)
- [Q3. Transition trong bài MDP Lab 1 là `deterministic` hay `non-deterministic`?](#q3-transition-trong-bài-mdp-lab-1-là-deterministic-hay-non-deterministic)
- [Q4. "Model" trong câu *"Model ước lượng có chính xác không?"* là môi trường hay là Agent?](#q4-model-trong-câu-model-ước-lượng-có-chính-xác-không-là-môi-trường-hay-là-agent)
- [Q5. Tại sao cần kiểm tra Model ước lượng có chính xác không? (What / Why / When / Which)](#q5-tại-sao-cần-kiểm-tra-model-ước-lượng-có-chính-xác-không-what--why--when--which)
- [Lưu ý nhanh dễ nhầm khi vấn đáp](#lưu-ý-nhanh-dễ-nhầm-khi-vấn-đáp)

---

## Q1. CartPole có phải `terminated` khi `±2.4` / `±12°`, còn `truncated` khi đạt 500 reward?

- **`terminated = True` khi $|x| > 2.4$ hoặc $|\theta| > 12^\circ$ ($\approx 0.2095$ rad):** **Đúng.** Đây là điều kiện thua tự nhiên theo luật vật lý game.
- **`truncated = True` khi đạt 500 reward:** **Chưa đúng về bản chất — đúng phải là đủ `500` bước.**
  - Cờ `truncated` do wrapper `TimeLimit` đếm số bước (`max_episode_steps = 500`), **không** nhìn vào tổng reward.
  - Hai con số chỉ tình cờ bằng nhau vì `CartPole-v1` mặc định cộng `+1` mỗi bước. Nếu bạn đổi cách tính thưởng (reward shaping), game vẫn chỉ `truncated` khi chạm đúng bước thứ `500`.

---

## Q2. Trong MDP, `P(s' | s, a)` là gì? (What / Why / When / Which)

- **What (Là gì):** Xác suất chuyển trạng thái — *"đang ở trạng thái $s$, bấm hành động $a$, thì khả năng bước kế tiếp rơi vào $s'$ là bao nhiêu?"* Mọi hàng phải có tổng $\sum_{s'} P(s' \mid s, a) = 1$. Khi ước lượng từ dữ liệu mẫu, ta đếm tần suất: $\hat{P}(s' \mid s, a) = N(s, a, s') / N(s, a)$.
- **Why (Tại sao cần):**
  1. Để DP tính kỳ vọng phần thưởng tương lai trong công thức Bellman mà không cần chơi lại game thật: `R[:, a] + gamma * (P[a] @ V)`.
  2. Để chạy mô phỏng ảo (model rollout) kiểm tra xem mô hình rời rạc có giống game thật không.
- **When (Khi nào dùng):** Cần dựng bảng $P$ khi làm **Model-Based RL / Dynamic Programming** (Lab 1). Không cần dựng $P$ khi làm **Model-Free RL** (Q-Learning, DQN, PPO) vì Agent học trực tiếp từ trải nghiệm `env.step(a)`.
- **Which (Ở code nào):**
  - Ước lượng CSR $\hat{P}$ & mô phỏng rollout kiểm chứng: `build_empirical_model_audit` ([model_audit.py](../src/model_audit.py#L514)) và `simulate_random_episodes_in_model` ([model_audit.py](../src/model_audit.py#L658)).
  - Kiểm tra tổng hàng $= 1$, nạp $\hat{P}$ và tính `P[a] @ V` trong VI/PI: `validate_dp_model` ([phase3_dp_core.py](../src/phase3_dp_core.py#L91)), `load_phase2_dp_model` ([phase3_dp_core.py](../src/phase3_dp_core.py#L153)), `compute_q_matrix` ([phase3_dp_core.py](../src/phase3_dp_core.py#L224)).

---

## Q3. Transition trong bài MDP Lab 1 là `deterministic` hay `non-deterministic`?

Cần tách rõ **2 tầng**:

1. **Game `CartPole-v1` gốc (trạng thái liên tục): `Deterministic` (Tất định).** Cùng một vector 4 số thực $(x, \dot{x}, \theta, \dot{\theta})$ và cùng một nút bấm $a$, công thức vật lý luôn ra duy nhất 1 trạng thái kế tiếp *(chỉ bước `reset()` khởi tạo vị trí ban đầu mới ngẫu nhiên)*.
2. **MDP đã chia bin trong Lab 1 ($\hat{P}$): `Non-deterministic` (Ngẫu nhiên / Stochastic).** Vì nhiều điểm liên tục khác nhau bị gộp chung vào 1 ô bin (*aliasing*), nên cùng 1 ô `(s, a)` có thể nhảy sang nhiều ô đích khác nhau.
   - **Bằng chứng thực tế ở `NB = 10`** ([nb_10/metrics.json](../experiments/phase3_dp/results/nb_10/metrics.json)): `20,000` cặp `(s, a)` nhưng ma trận $\hat{P}$ có tới **`134,006` phần tử khác 0** (trung bình mỗi cặp rẽ ra `~6.7` đích khác nhau; riêng state `5595`, `a = 0` rẽ sang 5 đích gồm cả `TERM`).

---

## Q4. "Model" trong câu *"Model ước lượng có chính xác không?"* là môi trường hay là Agent?

- Trong Model-Based RL (Phase 2), **"Model" là bản sao ảo của MÔI TRƯỜNG** — tức cặp bảng $(\hat{P}, \hat{R})$ thống kê từ dữ liệu mẫu — **tuyệt đối không phải là Agent**.
  - **Environment thật:** `CartPole-v1` trong Gymnasium.
  - **Model (Phase 2):** bảng $(\hat{P}, \hat{R})$ học cách mô phỏng lại môi trường.
  - **Agent / Policy $\pi^*$ (Phase 3):** bộ chọn nút bấm tối ưu được DP giải ra *dựa trên* Model đó.
- **Trả lời câu *"Model ước lượng có chính xác không?"*:** **Chỉ là xấp xỉ, không tuyệt đối.**
  - $\hat{R}$ chính xác 100% (vì CartPole luôn thưởng `+1`).
  - $\hat{P}$ bị lệch bởi 2 phía: **chia ít bin** (`NB = 4..10`) thì ô thô nên gộp điểm sai (*aliasing*, mô phỏng chết sớm hơn thật `22.3` bước); **chia quá nhiều bin** (`NB = 18` với `500k` mẫu) thì thiếu dữ liệu nên `81.8%` ván dừng sớm do đụng ô chưa từng gặp (`unseen`).

---

## Q5. Tại sao cần kiểm tra Model ước lượng có chính xác không? (What / Why / When / Which)

- **What:** Kiểm tra xem "bản đồ ảo" $(\hat{P}, \hat{R})$ có đủ dữ liệu (`Coverage`, `n_min`) và mô phỏng hành vi có sát `CartPole-v1` thật hay không (so phân phối 10k ván Random trong Model vs 10k ván thật).
- **Why:**
  1. **Tránh "rác vào → rác ra" (Model Bias):** Phase 3 DP chỉ nhìn vào bảng $(\hat{P}, \hat{R})$ để tính $\pi^*$; bản đồ sai thì chiến lược tối ưu trên giấy vẫn thua khi chơi thật.
  2. **Chọn đúng độ mịn lưới (`NB`) & số mẫu (`N`):** Nhờ bước kiểm định mới chốt được `NB = 10` (an toàn) và `NB = 14` (đối chiếu), loại ngay `NB = 18`.
  3. **Khoanh vùng khi debug:** Nếu sang Phase 3 Agent chơi kém, biết ngay lỗi do Model bị lệch hay do code DP sai.
- **When:** Làm **ngay sau khi dựng $(\hat{P}, \hat{R})$ và trước khi chạy DP** (cuối Phase 2), và lặp lại mỗi khi đổi `NB`, `N`, `bounds` hay kiểu lấy mẫu.
- **Which:** [run_phase2_audit.py](../src/run_phase2_audit.py), [model_audit.py](../src/model_audit.py#L514), và kết quả tổng hợp tại [PHASE2_REPORT.md](PHASE2_REPORT.md).
- **Kết luận 1 câu:** Kiểm định Model giống như **kiểm tra bản đồ trước khi tìm đường** — bản đồ đúng thì tìm đường (DP) mới có giá trị.

---

## Lưu ý nhanh dễ nhầm khi vấn đáp

1. **`truncated` là 500 bước, không phải 500 điểm:** Đừng trả lời "đạt 500 reward thì truncate" — hãy nói rõ là giới hạn bước của `TimeLimit`, chỉ trùng số 500 vì mặc định mỗi bước `+1`.
2. **Đừng nhầm biên `observation_space` với biên thua thật của CartPole:** Gymnasium khai báo `Box` rộng `±4.8` và `±24°`, nhưng ngưỡng cắt `terminated` thực tế hẹp bằng một nửa: **`±2.4` và `±12°`**.
3. **Nhớ tách 2 tầng khi hỏi Deterministic vs Stochastic:** Vật lý gốc `CartPole-v1` là **tất định**, nhưng **MDP chia bin** ở Phase 2–3 là **xác suất (non-deterministic)** vì hiệu ứng gộp ô (*aliasing*).
4. **Đừng đánh đồng từ "Model" giữa Deep Learning và RL:** Bên DL, "model" là mạng neural (Agent); còn trong **Model-Based RL**, "Model" là **mô hình mô phỏng môi trường $(\hat{P}, \hat{R})$**.
5. **Phân biệt rõ vai trò lấy mẫu (`uniform`) vs kiểm định (`Random Policy`):** Ở Phase 2 chuẩn hóa, ta thu `500k` mẫu đều (`uniform`) để phủ kín hộp 4D dựng Model, sau đó mới thả cùng `Random Policy` chạy song song trên Env thật và Model ảo để chấm độ sát — không dùng `Random Policy` đi thu mẫu vì sẽ bỏ trống hơn 90% không gian.
