# Lab 1 — Sổ Soi Biến Luồng Code (`SCRIPT_DATA_FLOW.md`)

- **Motivation/Background**: Đọc docstring giúp hiểu ý tưởng, nhưng khi debug code RL cần thấy trực tiếp `shape`, `dtype` và giá trị thật của từng biến khi đi qua từng class/hàm.
- **Purpose**: Cung cấp ảnh chụp kiểu cửa sổ **Debugger Watch** xuyên suốt toàn bộ 7 file trong `labs/lab1_rl_foundations/src/` trên đúng 1 lần chạy cố định (`bins = 10`, `samples = 500,000`, `seed = 42`, bám theo trạng thái ví dụ `s = 5595`).
- **Overview Pipeline**: `config_lab1_csr.yaml` → `describe_environment` / `RandomAgent` → `StateDiscretizer` → `TransitionSampler` (`Transitions`) → `EmpiricalModel` (`MDP`) → `ValueIteration` / `PolicyIteration` (`Solution`) → `PolicyAgent` / `play_episodes` → `plots` & `summary.json`.
- **Detailed Plan**: §0 Mạch dữ liệu tổng · §1 `agents.py` (Phase 1 Random) · §2 `discretizer.py` · §3 `empirical_model.py` · §4 `mdp.py` · §5 `dynamic_programming.py` · §6 `agents.py` (Phase 3 Eval) & `plots.py` · §7 `main.py` (`Lab1Pipeline`).
- **References**: [src/README.md](../src/README.md), [config_lab1_csr.yaml](../configs/config_lab1_csr.yaml), [main.py](../src/main.py), [discretizer.py](../src/discretizer.py), [empirical_model.py](../src/empirical_model.py), [mdp.py](../src/mdp.py), [dynamic_programming.py](../src/dynamic_programming.py), [agents.py](../src/agents.py), [plots.py](../src/plots.py), [summary.json](../experiments/lab1_core/results/summary.json), [test_core.py](../tests/test_core.py), [SCRIPT_DATA_FLOW Infographic](infographic/SCRIPT_DATA_FLOW/CONTENT.md).
- **Created**: 2026-12-23T16:35:00+07:00
- **Last Updated**: 2026-12-23T17:13:00+07:00

`[STATUS: ACTIVE]`

---

## Table of Contents

- [0. Mạch biến tổng & Config đầu vào](#0-mạch-biến-tổng--config-đầu-vào)
- [1. `agents.py` — Khảo sát Env & Random Agent](#1-agentspy--khảo-sát-env--random-agent)
- [2. `discretizer.py` — `StateDiscretizer`](#2-discretizerpy--statediscretizer)
- [3. `empirical_model.py` — `Transitions`, `TransitionSampler`, `EmpiricalModel`](#3-empirical_modelpy--transitions-transitionsampler-empiricalmodel)
- [4. `mdp.py` — `MDP`](#4-mdppy--mdp)
- [5. `dynamic_programming.py` — `Solution`, `DPSolver`, `ValueIteration`, `PolicyIteration`](#5-dynamic_programmingpy--solution-dpsolver-valueiteration-policyiteration)
- [6. Inference (`PolicyAgent`), Evaluation (`self.evaluate`) & `plots.py`](#6-inference-policyagent-evaluation-selfevaluate--plotspy)
- [7. `main.py` — `Lab1Pipeline` (Ghép toàn bộ luồng)](#7-mainpy--lab1pipeline-ghép-toàn-bộ-luồng)

---

## 0. Mạch biến tổng & Config đầu vào

```text
config_lab1_csr.yaml  (dict)
  └─► StateDiscretizer(10, bounds)             -> shape=(10,10,10,10), n_states=10001
  └─► TransitionSampler(bounds).sample(500k)   -> Transitions(obs, action, reward, next_obs, terminated)
  └─► EmpiricalModel(disc).fit(data, 0.99)     -> MDP(P=(csr 10001×10001, csr 10001×10001), R=(10001,2))
  └─► ValueIteration / PolicyIteration.solve() -> Solution(V=(10001,), Q=(10001,2), policy=(10001,))
  └─► PolicyAgent(disc, policy) + play_episodes-> returns=(100,) -> mean=329.22 ± 114.09
```

```python
# Giá trị thực nạp từ configs/config_lab1_csr.yaml (main.py:156)
seed      = 42
bins      = 10
n_samples = 500_000
bounds    = [[-2.4, 2.4], [-3.0, 3.0], [-0.20943951, 0.20943951], [-3.0, 3.0]]  # x, v, θ (±12°), θ̇
gamma     = 0.99
eps       = 1e-6       # ngưỡng dừng Value Iteration
eps_eval  = 1e-7       # ngưỡng dừng Policy Evaluation (PI-iter)
```

---

## 1. `agents.py` — Khảo sát Env & Random Agent

### `describe_environment(env)` — [agents.py:48](../src/agents.py#L48)
- **Used by:** `main.py:81`

```python
IN:
  env = gym.make("CartPole-v1")

OUT (dict[str, str]):
  {
    "observation": "Box([-4.8 -inf -0.41887903 -inf], [4.8 inf 0.41887903 inf], (4,), float32)",
    "action":      "Discrete(2)",
    "reward":      "+1 mỗi bước",
    "terminated":  "|x| > 2.4 hoặc |θ| > 12°",
    "truncated":   "đủ 500 bước",
  }
```

### `RandomAgent` — [agents.py:27](../src/agents.py#L27)
- **Used by:** `main.py:83`, `main.py:144`, `test_core.py`

```python
# __init__(action_space, seed)
IN:   action_space = Discrete(2),  seed = 42
VARS: self.action_space = Discrete(2)  # đã gọi action_space.seed(42)

# act(obs)
IN:   obs = array([ 0.0274, -0.0061,  0.0359,  0.0197], dtype=float32)  # shape (4,) — bị bỏ qua
OUT:  0                                                                 # int ∈ {0, 1}
```

### `play_episodes(env, agent, episodes, seed)` — [agents.py:67](../src/agents.py#L67)
- **Used by:** `main.py:84`, `main.py:146`, `test_core.py`

```python
IN:
  env      = gym.make("CartPole-v1")
  agent    = RandomAgent(...)
  episodes = 200
  seed     = 42                 # ván i gọi env.reset(seed = 42 + i)

VARS (trong vòng lặp 1 ván):
  obs        = (4,) float32     # ví dụ ván 0: [ 0.0274, -0.0061, 0.0359, 0.0197]
  reward     = 1.0              # cộng dồn vào returns[i]
  done       = terminated or truncated

OUT:
  returns    = array([30., 46., 30., 24., 28., ...])  # shape (200,), float64
  # mean = 23.765, std = 14.054 (MountainCar-v0: toàn -200.0)
```

---

## 2. `discretizer.py` — `StateDiscretizer`

### `StateDiscretizer` — [discretizer.py:18](../src/discretizer.py#L18)
- **Used by:** `main.py:55`, `empirical_model.py:63`, `agents.py:41`, `test_core.py`

```python
# __init__(bins, bounds)
IN:
  bins   = 10
  bounds = [[-2.4, 2.4], [-3.0, 3.0], [-0.20943951, 0.20943951], [-3.0, 3.0]]

VARS (sinh ra trên self & properties):
  self.bins     = 10
  self.bounds   = array([[-2.4, 2.4], [-3.0, 3.0], [-0.2094, 0.2094], [-3.0, 3.0]])  # (4, 2) float64
  self.shape    = (10, 10, 10, 10)
  self.edges    = [                                                    # list 4 mảng, mỗi mảng 9 vạch (B - 1)
      array([-1.92,   -1.44,   -0.96,   -0.48,   0.0, 0.48,   0.96,   1.44,   1.92  ]),  # x  (bước 0.48)
      array([-2.40,   -1.80,   -1.20,   -0.60,   0.0, 0.60,   1.20,   1.80,   2.40  ]),  # v  (bước 0.60)
      array([-0.1676, -0.1257, -0.0838, -0.0419, 0.0, 0.0419, 0.0838, 0.1257, 0.1676]),  # θ  (bước 2.4°)
      array([-2.40,   -1.80,   -1.20,   -0.60,   0.0, 0.60,   1.20,   1.80,   2.40  ]),  # θ̇  (bước 0.60)
  ]
  self.n_cells  = 10000          # 10^4 ô bình thường: 0 .. 9999
  self.terminal = 10000          # mã riêng của TERM
  self.n_states = 10001          # |S| = n_cells + 1

# encode(observations)  [dùng ở empirical_model.py:69-70, agents.py:45]
IN (1 obs):   observations = array([0.10, 0.20, 0.18, 0.15])     # shape (4,)
VARS:         b            = [5, 5, 9, 5]                        # searchsorted từng chiều
OUT:          np.int64(5595)                                     # 5*1000 + 5*100 + 9*10 + 5

IN (cả lô):   observations = array(...)                          # shape (500000, 4)
OUT:          array([7486, ..., 5595, ...])                      # shape (500000,), int64, giá trị 0..9999

# decode(state)  [dùng ở main.py:136]
IN:           state = 5595
OUT:          (5, 5, 9, 5)                                       # tuple[int, ...]
```

---

## 3. `empirical_model.py` — `Transitions`, `TransitionSampler`, `EmpiricalModel`

### `TransitionSampler.sample(n_samples, seed)` — [empirical_model.py:36](../src/empirical_model.py#L36)
- **Used by:** `main.py:100`, `test_core.py`

```python
# __init__(bounds, env_id="CartPole-v1")
IN:   bounds = (4, 2) float64,  env_id = "CartPole-v1"
VARS: self.bounds = (4, 2) float64,  self.env_id = "CartPole-v1"

# sample(n_samples=500_000, seed=42)
VARS (mẫu k = 0):
  obs[0]        = array([ 1.3150, -0.3667,  0.1502,  1.1842])    # đặt thẳng vào cartpole.state
  action[0]     = 0                                              # chọn ngẫu nhiên đều ∈ {0, 1}
  next_obs[0]   = array([ 1.3077, -0.5634,  0.1739,  1.5200])    # kết quả sau đúng 1 lần step(0)
  reward[0]     = 1.0
  terminated[0] = False

OUT (NamedTuple Transitions):
  data.obs        = shape (500000, 4), float32
  data.action     = shape (500000,),   int64    # [249,741 lần a=0 ; 250,259 lần a=1]
  data.reward     = shape (500000,),   float64  # min = 1.0, max = 1.0
  data.next_obs   = shape (500000, 4), float64
  data.terminated = shape (500000,),   bool     # 38,599 mẫu True (7.72%)
```

### `EmpiricalModel.fit(data, gamma)` — [empirical_model.py:60](../src/empirical_model.py#L60)
- **Used by:** `main.py:101-103`, `test_core.py`

```python
# __init__(discretizer, n_actions=2)
VARS: self.N_sa = zeros((10000, 2), dtype=int64)

# fit(data, gamma=0.99) -> gọi _estimate(a, ...) cho a = 0 và a = 1
VARS:
  s          = (500000,) int64           # 0..9999
  s_next     = (500000,) int64           # 0..9999, riêng 38,599 mẫu terminated=True -> 10000 (TERM)
  self.N_sa  = (10000, 2) int64          # min = 9, mean = 25.0, max = 45
             # ví dụ self.N_sa[5595] = [24, 21]  (24 mẫu đẩy trái, 21 mẫu đẩy phải)
  self.coverage = 1.0                    # 100% cặp (s, a) đều có >= 1 mẫu
  empty      = array([10000])            # ở 10 bins chỉ có đúng hàng TERM chưa có mẫu -> gán P(TERM|TERM,a)=1

  # Soi chi tiết đúng hàng s = 5595 trong P_0 và P_1 (tổng mỗi hàng = 1.0):
  P_0[5595]  = {5495: 0.1250, 5496: 0.1250, 5595: 0.2083, 5596: 0.3333, 10000(TERM): 0.2083}  # 5 ô > 0 / 10001
  P_1[5595]  = {5594: 0.2381, 5595: 0.2381, 5694: 0.0476, 5695: 0.2381, 10000(TERM): 0.2381}  # 5 ô > 0 / 10001
  R_a        = (10001,) float64          # R_a[0..9999] = 1.0,  R_a[10000] = 0.0

OUT:
  MDP(P=(P_0, P_1), R=column_stack([R_0, R_1]), gamma=0.99)
```

---

## 4. `mdp.py` — `MDP`

### `MDP` (dataclass) — [mdp.py:22](../src/mdp.py#L22)
- **Used by:** `empirical_model.py:77`, `dynamic_programming.py:43`, `main.py:92`, `test_core.py`

```python
IN / VARS (frozen dataclass, tự kiểm tra hợp lệ trong __post_init__):
  mdp.P         = (P_0, P_1)                  # tuple 2 scipy.sparse.csr_matrix
                  # P_0: shape (10001, 10001), float64, nnz = 67,041  (mỗi hàng TB ~6.7 ô khác 0)
                  # P_1: shape (10001, 10001), float64, nnz = 66,965
  mdp.R         = shape (10001, 2), float64   # R[5595] = [1.0, 1.0] ;  R[10000] = [0.0, 0.0]
  mdp.gamma     = 0.99

PROPERTIES:
  mdp.n_states  = 10001
  mdp.n_actions = 2
  mdp.terminal  = 10000
```

---

## 5. `dynamic_programming.py` — `Solution`, `DPSolver`, `ValueIteration`, `PolicyIteration`

### `DPSolver` (lớp cha) — [dynamic_programming.py:40](../src/dynamic_programming.py#L40)
- **Used by:** `ValueIteration`, `PolicyIteration`

```python
# q_values(V)
IN:   V             = shape (10001,), float64
VARS: expected_next = shape (10001, 2), float64     # cột 0 = P_0 @ V,  cột 1 = P_1 @ V
OUT:  Q             = shape (10001, 2), float64     # R + 0.99 * expected_next
                    # tại V*: Q[5595] = [26.0310, 47.6832]

# greedy(Q)
IN:   Q             = shape (10001, 2), float64
OUT:  policy        = shape (10001,),   int64       # argmax theo trục cột -> policy[5595] = 1
```

### `ValueIteration.solve()` — [dynamic_programming.py:61](../src/dynamic_programming.py#L61)
- **Used by:** `main.py:116`, `test_core.py`

```python
IN:   mdp = MDP(...),  epsilon = 1e-6,  max_iterations = 10_000

VARS (diễn biến từng vòng):
  k = 0:    V = zeros(10001)
  k = 1:    V[0..9999] = 1.0, V[10000] = 0.0    -> deltas[0]   = 1.0000
  k = 2:    deltas[1] = 0.9900
  k = 3:    deltas[2] = 0.9801
  ...
  k = 969:  deltas[-1] = 9.97e-07 < 1e-6        -> converged = True (dừng)

OUT (dataclass Solution):
  sol.V          = (10001,)   float64   # min=0.0, mean=45.8436, max=82.9095 ; V[5595]=47.6832, V[10000]=0.0
  sol.Q          = (10001, 2) float64   # Q[5595] = [26.0310, 47.6832]
  sol.policy     = (10001,)   int64     # policy[5595] = 1 ; trong 10k ô: 5,131 ô -> 0 (trái), 4,869 ô -> 1 (phải)
  sol.iterations = 969
  sol.deltas     = list[float], len = 969
  sol.converged  = True
```

### `PolicyIteration.solve()` — [dynamic_programming.py:82](../src/dynamic_programming.py#L82)
- **Used by:** `main.py:117-118`, `test_core.py`

```python
IN:   mdp = MDP(...),  epsilon = 1e-7,  evaluation = "iterative" | "exact"

VARS (mỗi vòng ngoài, lặp tới khi new_policy == policy):
  policy     = zeros(10001, dtype=int64)        # khởi đầu: mọi ô đều đẩy trái (0)
  _fix_policy(policy) ->
    P_pi     = csr_matrix (10001, 10001)        # gom đúng hàng a = policy[s] của từng s
    R_pi     = (10001,) float64
  evaluate():
    # "iterative": lặp V <- R_pi + 0.99 * (P_pi @ V) tới khi delta < 1e-7
    # "exact":     giải tuyến tính spsolve((I - 0.99 * P_pi).tocsc(), R_pi) -> 1 phát ra V
  improve():
    # chỉ đổi policy[s] nếu Q[s, best] - Q[s, old] > 1e-12

OUT (dataclass Solution):
  # evaluation = "iterative": iterations = 8,  len(deltas) = 4,676,  converged = True
  # evaluation = "exact":     iterations = 8,  len(deltas) = 8,      deltas[:3] = [16.24, 27.3143, 29.4078]
  # Cả 2 cho bảng policy trùng khớp 100% với ValueIteration (np.array_equal == True)
```

---

## 6. Inference (`PolicyAgent`), Evaluation (`self.evaluate`) & `plots.py`

### 6.1. `PolicyAgent` (Inference tra bảng $O(1)$) — [agents.py:38](../src/agents.py#L38)
- **Used by:** `main.py:145`, `test_core.py`

```python
# __init__(discretizer, policy) — bỏ hết P, R, V, Q; chỉ giữ bộ chia ô & bảng policy
VARS:
  self.discretizer = StateDiscretizer(bins=10, ...)
  self.policy      = shape (10001,), int64     # mỗi ô 0..9999 lưu đúng 0 (trái) hoặc 1 (phải)

# act(obs) — chạy mỗi bước trên CartPole-v1 thật
IN:   obs = array([ 0.0274, -0.0061,  0.0359,  0.0197], dtype=float32)   # ván 0, step 0 (seed=42)
VARS: s   = self.discretizer.encode(obs) = np.int64(5455)                # decode -> (5, 4, 5, 5)
OUT:  int(self.policy[5455]) = 1                                         # đẩy PHẢI -> truyền vào env.step(1)
```

### 6.2. `Lab1Pipeline.evaluate(solutions)` → `play_episodes(...)` — [main.py:140](../src/main.py#L140), [agents.py:67](../src/agents.py#L67)
- **Used by:** `main.py:68` (`"evaluation": self.evaluate(solutions)`)

```python
IN:
  solutions = {
    "VI":           Solution(policy=(10001,) int64, ...),
    "PI (lặp)":     Solution(policy=(10001,) int64, ...),
    "PI (giải hệ)": Solution(policy=(10001,) int64, ...),
  }
  episodes  = self.dp_config["eval_episodes"] = 100
  self.seed = 42

VARS (bên trong evaluate):
  # 1) Bọc 4 agent vào chung 1 dict (main.py:144-145)
  agents = {
    "Random":       RandomAgent(Discrete(2), seed=42),
    "VI":           PolicyAgent(discretizer, solutions["VI"].policy),
    "PI (lặp)":     PolicyAgent(discretizer, solutions["PI (lặp)"].policy),
    "PI (giải hệ)": PolicyAgent(discretizer, solutions["PI (giải hệ)"].policy),
  }

  # 2) Với từng agent, gọi play_episodes(env, agent, 100, seed=42) (agents.py:67-78)
  #    Lặp i = 0..99, ván i luôn reset(seed = 42 + i) -> cả 4 agent thi chung 100 thế cờ giống hệt nhau:
  #      obs, _ = env.reset(seed = 42 + i)
  #      while not done:
  #        a = agent.act(obs)                                  # Inference: obs -> s -> policy[s]
  #        obs, reward, terminated, truncated, _ = env.step(a) # bước tiếp trên CartPole thật
  #        returns[i] += 1.0                                   # cộng thưởng (+1 mỗi bước sống)
  #        done = terminated or truncated                      # thua (|x|>2.4 / |θ|>12°) hoặc chạm 500
  returns = {
    "Random":       array([30.,  46.,  30.,  24.,  28., ...]),  # shape (100,), float64
    "VI":           array([217., 370., 408., 500., 231., ...]), # shape (100,), float64 (min=157, max=500)
    "PI (lặp)":     array([217., 370., 408., 500., 231., ...]), # y hệt VI (vì policy trùng 100% + chung seed)
    "PI (giải hệ)": array([217., 370., 408., 500., 231., ...]), # y hệt VI
  }

  # 3) Vẽ boxplot so sánh 4 phân bố (main.py:150)
  plots.plot_comparison(returns, "experiments/lab1_core/plots/dp_vs_random.png")

OUT (trả về dict gán vào summary["evaluation"] ở main.py:68):
  {
    "Random":       {"mean": 25.22,  "std": 14.1157,  "episodes": 100},
    "VI":           {"mean": 329.22, "std": 114.0865, "episodes": 100},
    "PI (lặp)":     {"mean": 329.22, "std": 114.0865, "episodes": 100},
    "PI (giải hệ)": {"mean": 329.22, "std": 114.0865, "episodes": 100},
  }
```

### 6.3. `plots.py` — [plots.py:1](../src/plots.py#L1)
- **Used by:** `main.py:88`, `main.py:132`, `main.py:150`

```python
plot_learning_curve(returns=(200,), title, path, window=20)
  -> lưu experiments/lab1_core/plots/{cartpole-v1,mountaincar-v0}_random.png

plot_convergence(solutions={"VI": Sol, "PI (lặp)": Sol, "PI (giải hệ)": Sol}, path)
  -> vẽ trục y log của solution.deltas -> lưu experiments/lab1_core/plots/dp_convergence.png

plot_comparison(returns={"Random": (100,), "VI": (100,), "PI (lặp)": (100,), "PI (giải hệ)": (100,)}, path)
  -> vẽ boxplot so sánh -> lưu experiments/lab1_core/plots/dp_vs_random.png
```

---

## 7. `main.py` — `Lab1Pipeline` (Ghép toàn bộ luồng)

- **Chạy thử:** `python -m labs.lab1_rl_foundations.src.main` *(hoặc `--samples 20000 --bins 6` để chạy nhanh)*

```python
Lab1Pipeline(config, bins=10, samples=500_000, output=OUTPUT_ROOT).run()
  1. run_random_agent()   -> random_summary: {"CartPole-v1": {mean: 23.765}, "MountainCar-v0": {mean: -200.0}}
  2. build_mdp()          -> mdp (MDP), model_summary: {n_states: 10001, coverage: 1.0, min_N_sa: 9}
  3. solve(mdp)           -> solutions: {"VI", "PI (lặp)", "PI (giải hệ)"}, dp_summary
  4. evaluate(solutions)  -> {"Random": 25.22, "VI": 329.22, "PI (lặp)": 329.22, "PI (giải hệ)": 329.22}
  5. Ghi JSON             -> experiments/lab1_core/results/summary.json
```
