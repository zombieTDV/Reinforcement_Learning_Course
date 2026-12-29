"""Nội dung slide Lab 1, theo đúng thứ tự của đề. Mỗi slide: (phần, HTML, ghi chú người nói[, class])."""

import math

from labs.lab1_rl_foundations.docs.slides.build_slides import (
    AUDIT, BENCH, DATA, cartpole_picture, episode_dots, mountaincar_picture, policy_map,
)
from labs.lab1_rl_foundations.docs.slides.deck import Q_COLOR, S_COLOR, code, code_box, line_chart, tex

CP, MC = DATA["random"]["CartPole-v1"], DATA["random"]["MountainCar-v0"]
DP, RANDOM = DATA["dp"], DATA["random_eval"]
B10, B14 = BENCH["nb_10"]["benchmarks"], BENCH["nb_14"]["benchmarks"]
BLUE, ORANGE = r"\textcolor{#1f6fc9}", r"\textcolor{#b84a10}"


def mean(values: list) -> float:
    return sum(values) / len(values)


def std(values: list) -> float:
    return math.sqrt(mean([(v - mean(values)) ** 2 for v in values]))


def num(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def rows(items) -> str:
    return "".join(f"<tr><td>{name}</td><td>{tex(formula)}</td><td class='small'>{note}</td></tr>" for name, formula, note in items)


def vectors(items) -> str:
    return "".join(f"<tr><th>{name}</th><td>{tex(formula)}<br><span class='small muted'>{note}</span></td></tr>"
                   for name, formula, note in items)


def random_chart(returns: list, low: float, high: float, ticks: list, label: str) -> str:
    window = 20
    average = [mean(returns[i - window:i]) for i in range(window, len(returns) + 1)]
    return line_chart([{"name": "Từng ván", "color": "#a9c4df", "x": list(range(1, 201)), "y": returns, "label_dy": 22},
                       {"name": "TB 20 ván", "color": Q_COLOR, "x": list(range(window, 201)), "y": average, "label_dy": -14}],
                      x_max=200, y_range=(low, high), y_ticks=ticks, y_format=lambda v: f"{v:.0f}".replace("-", "−"),
                      width=760, height=420, label=label, x_label="Ván")


def convergence_chart() -> str:
    def series(name: str, deltas: list, color: str, dy: int) -> dict:
        picked = [i for i in range(len(deltas)) if i % 6 == 0 or i == len(deltas) - 1 or deltas[i] > 2 * deltas[i - 1]]
        return {"name": name, "color": color, "x": [i + 1 for i in picked],
                "y": [math.log10(max(deltas[i], 1e-8)) for i in picked], "label_dy": dy}

    return line_chart([series("PI (lặp)", DP["pi_deltas"], S_COLOR, 0), series("VI", DP["vi_deltas"], Q_COLOR, -36)],
                      x_max=5000, y_range=(-7, 2), y_ticks=[-6, -4, -2, 0, 2], label="Độ thay đổi của V giảm dần theo số lượt quét",
                      y_format=lambda v: f"1e{v:.0f}".replace("-", "−") if v else "1", x_label="Số lượt quét V")


def bin_rows() -> str:
    out = []
    for bins, run in DATA["bins"].items():
        audit = AUDIT[int(bins)]
        out.append(f'<tr{" class=pick" if bins == "10" else ""}><td class="num"><b>{bins}</b></td><td class="num">{num(run["cells"])}</td>'
                   f'<td class="num">{float(audit["lam"]):.1f}</td><td class="num">{run["coverage"] * 100:.2f}%</td>'
                   f'<td class="num">{run["vi_seconds"]:.2f} s</td><td class="num"><b>{run["mean"]:.0f}</b> ± {run["std"]:.0f}</td></tr>')
    return "".join(out)


def bench_rows() -> str:
    names = (("vi", "Value Iteration"), ("pi_iter", "PI, Evaluation lặp"), ("pi_spsolve", "PI, giải hệ phương trình"))
    out = []
    for bins, bench in ((10, B10), (14, B14)):
        for key, name in names:
            run = bench[key]
            sweeps = num(run["total_sweeps"]) if key != "pi_spsolve" else f'{run["total_sweeps"]} lần giải hệ'
            out.append(f'<tr{" class=pick" if key == "vi" else ""}><td class="num">{bins}</td><td><b>{name}</b></td><td class="num">{num(run["outer_iters"])}</td>'
                       f'<td class="num">{sweeps}</td><td class="num">{run["time_mean_sec"]:.2f} s</td><td class="num">+{run["delta_rss_mb"]:.1f} MB</td></tr>')
    return "".join(out)


def stops(reasons: list, key: str) -> int:
    return reasons.count(key)


# =============================================================================
# Công thức
# =============================================================================

CP_VECTORS = vectors((
    ("State", r"s = [\,x,\ v,\ \theta,\ \omega\,] \in \mathbb{R}^4", "Vị trí xe, tốc độ xe, góc gậy, tốc độ góc. Bốn số thực liên tục."),
    ("Action", r"\mathcal{A} = [\,0,\ 1\,] = [\,\leftarrow,\ \rightarrow\,]", "Đẩy xe sang trái hoặc sang phải. Rời rạc."),
    ("Reward", r"r = +1 \ \text{ mỗi bước}", "Giữ được càng lâu thì điểm càng cao, tối đa 500."),
))
MC_VECTORS = vectors((
    ("State", r"s = [\,x,\ v\,] \in \mathbb{R}^2", "Vị trí xe từ −1.2 đến 0.6, tốc độ từ −0.07 đến 0.07. Liên tục."),
    ("Action", r"\mathcal{A} = [\,0,\ 1,\ 2\,] = [\,\leftarrow,\ \cdot\,,\ \rightarrow\,]", "Đẩy trái, thả trôi, đẩy phải. Rời rạc."),
    ("Reward", r"r = -1 \ \text{ mỗi bước}", "Tới đích càng sớm thì mất càng ít điểm, tệ nhất là −200."),
))
RANDOM_POLICY = tex(r"a \sim \text{Uniform}(\mathcal{A}) \qquad\qquad G = \sum_t r_t \qquad\qquad \bar{G} = \frac{1}{n}\sum_{i=1}^{n} G_i", True)
MDP_TUPLE = tex(r"\text{MDP} = (\mathcal{S},\ \mathcal{A},\ P,\ R,\ \gamma) \qquad\quad \pi^* = \arg\max_\pi\ \mathbb{E}\Big[\sum_{t} \gamma^t\, r_t\Big]", True)
MDP_ROWS = rows((
    ("State S", r"s = [\,x,\ v,\ \theta,\ \omega\,]", "4 biến liên tục, thêm một trạng thái kết thúc TERM"),
    ("Action A", r"\{0,\ 1\}", "Đẩy trái, đẩy phải"),
    ("Transition P", r"P(s' \mid s, a)", "Xác suất tới s′ khi làm a ở s. Chưa biết, phải ước lượng"),
    ("Reward R", r"R(s, a) = 1", "+1 mỗi bước. Ở TERM thì bằng 0"),
    ("Discount γ", r"\gamma = 0.99", "Mức coi trọng tương lai"),
    ("Terminal", r"|x| > 2.4 \ \text{ hoặc }\ |\theta| > 12^\circ", "Vào TERM rồi thì ở lại đó, V(TERM) = 0"),
))
BIN_FORMULA = tex(r"b_i = \Big\lfloor \frac{o_i - low_i}{high_i - low_i} \cdot B \Big\rfloor \qquad s = b_0 B^3 + b_1 B^2 + b_2 B + b_3 \qquad |\mathcal{S}| = B^4 + 1", True)
BIN_EXAMPLE = tex(r"s = \mathbf{5595}")
COUNT_FORMULA = tex(r"\hat{P}(s' \mid s, a) = \frac{\text{count}(s, a, s')}{\text{count}(s, a)} \qquad\qquad \hat{R}(s, a) = \frac{\sum r}{\text{count}(s, a)}", True)
P_EXAMPLE = tex(r"\hat{P}(5596 \mid 5595, 0) = \tfrac{8}{24} = \mathbf{0.333}")
COVER = tex(r"\text{Độ phủ} \approx 1 - e^{-\lambda}, \qquad \lambda = \frac{\text{số mẫu}}{\text{số ô} \times \text{số action}}", True)
BELLMAN = tex(r"V_{k+1}(s) = " + BLUE + r"{\max_a} \sum_{s'} P(s' \mid s, a)\,\big[\, R(s, a) + \gamma V_k(s') \,\big]", True)
DP_ROWS = rows((
    ("Giá trị hành động", r"Q(s,a) = R(s,a) + \gamma \sum_{s'} P(s' \mid s,a)\, V(s')", "Làm a ở s rồi đi tiếp thì được bao nhiêu"),
    ("Chính sách", r"\pi(s) = \arg\max_a Q(s,a)", "Chọn hành động có Q lớn nhất"),
    ("VI: cập nhật", r"V_{k+1}(s) = \max_a Q_k(s,a)", "Lặp Bellman tối ưu"),
    ("VI: dừng", r"\max_s |V_{k+1}(s) - V_k(s)| < \varepsilon", "ε = 1e−6"),
    ("PI: Evaluation", r"V(s) = R(s,\pi(s)) + \gamma \sum_{s'} P(s' \mid s,\pi(s))\, V(s')", "Chấm điểm chính sách hiện tại, không có max"),
    ("PI: Improvement", r"\pi_{\text{mới}}(s) = \arg\max_a Q(s,a)", "Đổi sang hành động tốt hơn"),
    ("PI: dừng", r"\pi_{\text{mới}} = \pi", "Chính sách không đổi nữa"),
))
ARGMAX = tex(r"\pi(s) = \arg\max_a Q(s,a)")
VI_FORMULA = tex(r"V_{k+1}(s) = " + BLUE + r"{\max_a}\, Q_k(s,a) \qquad \text{dừng khi } \max_s |V_{k+1}(s) - V_k(s)| < \varepsilon", True)
VI_EXAMPLE = (tex(r"Q(\leftarrow) = 1 + 0.99 \times 25.28 = 26.03"), tex(r"Q(\rightarrow) = 1 + 0.99 \times 47.15 = \mathbf{47.68}"))
PI_FORMULA = tex(r"V = R_\pi + \gamma P_\pi V \qquad \longrightarrow \qquad " + ORANGE + r"{\pi_{\text{mới}}(s) = \arg\max_a Q(s,a)}", True)
PI_EXACT = tex(r"(I - \gamma P_\pi)\, V = R_\pi")

GYM_LOOP = code_box("Tạo môi trường và chơi một ván", [
    "import gymnasium as gym",
    "",
    'env = gym.make("CartPole-v1")      # hoặc "MountainCar-v0"',
    "print(env.observation_space)       # Box(..., (4,), float32)",
    "print(env.action_space)            # Discrete(2)",
    "",
    "obs, _ = env.reset(seed=42)",
    "while True:",
    "    action = env.action_space.sample()",
    "    obs, reward, terminated, truncated, _ = env.step(action)",
    "    if terminated or truncated:",
    "        break",
], hit=("import gymnasium", "gym.make", "env.step"))


PRINT_OUTPUT = code_box("Kết quả in ra (python -m labs.lab1_rl_foundations.src.main)", [
    "CartPole-v1     observation : Box([-4.8 -inf -0.419 -inf], [4.8 inf 0.419 inf], (4,), float32)",
    "CartPole-v1     action      : Discrete(2)",
    "CartPole-v1     reward      : +1 mỗi bước",
    "CartPole-v1     terminated  : |x| > 2.4 hoặc |θ| > 12°",
    "CartPole-v1     truncated   : đủ 500 bước",
    "",
    "MountainCar-v0  observation : Box([-1.2 -0.07], [0.6 0.07], (2,), float32)",
    "MountainCar-v0  action      : Discrete(3)",
    "MountainCar-v0  reward      : -1 mỗi bước",
    "MountainCar-v0  terminated  : x >= 0.5 và v >= 0",
    "MountainCar-v0  truncated   : đủ 200 bước",
])
ROW_SUM = tex(r"\sum_{s'} P(s' \mid s, a) = 1")
TERM_RULE = tex(r"P(\text{TERM} \mid \text{TERM}, a) = 1")
TERM_REWARD = tex(r"R(\text{TERM}, a) = 0")
UNSEEN = tex(r"\hat{P}(\text{TERM} \mid s, a) = 1")
UNSEEN_R = tex(r"\hat{R}(s, a) = 0")
FIXED = tex(r"P_\pi(s' \mid s) = P(s' \mid s, \pi(s)) \qquad R_\pi(s) = R(s, \pi(s)) \qquad V = R_\pi + \gamma P_\pi V", True)
DP_ACT = tex(r"s = \text{encode}(o) \qquad\longrightarrow\qquad a = \pi^*(s)", True)


SLIDES = [
("Môi trường", f'''
<div class="body"><div><h1>MDP và Dynamic Programming trên CartPole</h1>
<p>Lab 1: Nền tảng Reinforcement Learning</p>
<p class="muted">Giảng viên: PhD Nguyễn Thị Khánh Tiên<br>Nhóm Lab 1</p></div>
<div style="width:540px">{policy_map(annotate=False)}</div></div>''',
'''Chào cô và các bạn. Nhóm trình bày Lab 1: từ môi trường, Random Agent, tới mô hình hóa MDP và giải bằng Dynamic Programming.
Hình bên phải là kết quả thật: chính sách DP tính được cho CartPole. Mũi tên là hướng đẩy xe, ô càng đậm thì giá trị càng cao. Nhóm sẽ giải thích hình này ở phần Đánh giá.
Nhóm đi theo đúng thứ tự đề: môi trường, Random Agent, MDP, rời rạc hóa, ước lượng model, DP, đánh giá, rồi 5 câu phân tích.''', "cover"),

("Môi trường", f'''
<h2>CartPole: đẩy xe để giữ cây gậy không đổ</h2>
<div class="body" style="grid-template-columns:560px minmax(0,1fr);gap:56px"><figure>{cartpole_picture()}
<figcaption>Vẽ lại theo Gymnasium. Vạch đỏ là biên ngang của xe.</figcaption></figure>
<div class="stack" style="gap:22px"><table class="dense env">{CP_VECTORS}</table>
<table class="dense"><tr><th>Ván kết thúc khi</th><th class="num">terminated</th><th class="num">truncated</th><th class="num">Ý nghĩa</th></tr>
<tr><td>Gậy nghiêng quá 12°</td><td class="num"><b>True</b></td><td class="num">False</td><td class="num">Thua</td></tr>
<tr><td>Xe ra ngoài ±2.4</td><td class="num"><b>True</b></td><td class="num">False</td><td class="num">Thua</td></tr>
<tr class="pick"><td><b>Đủ 500 bước</b></td><td class="num">False</td><td class="num"><b>True</b></td><td class="num"><b>Tốt nhất</b></td></tr></table>
<p><b>Ở CartPole, terminated là thua.</b> Truncated mới là kết quả tốt nhất: giữ được gậy tới hết giờ.</p></div></div>''',
'''Mục 2 của đề, môi trường thứ nhất. State là vector 4 số thực, action chỉ có hai lựa chọn.
Bước cuối cùng, lúc gậy đổ, vẫn được cộng 1 điểm. Vì vậy tổng reward đúng bằng số bước đã chơi.
Terminated là kết thúc theo luật của môi trường. Truncated là bị cắt vì hết giới hạn 500 bước.'''),

("Môi trường", f'''
<h2>MountainCar: lấy đà để leo lên đồi tới lá cờ</h2>
<div class="body" style="grid-template-columns:560px minmax(0,1fr);gap:56px"><figure>{mountaincar_picture()}
<figcaption>Vẽ lại theo Gymnasium. Động cơ yếu, xe phải lùi lại lấy đà mới lên được.</figcaption></figure>
<div class="stack" style="gap:22px"><table class="dense env">{MC_VECTORS}</table>
<table class="dense"><tr><th>Ván kết thúc khi</th><th class="num">terminated</th><th class="num">truncated</th><th class="num">Ý nghĩa</th></tr>
<tr class="pick"><td><b>Xe tới cờ (x ≥ 0.5)</b></td><td class="num"><b>True</b></td><td class="num">False</td><td class="num"><b>Thắng</b></td></tr>
<tr><td>Đủ 200 bước</td><td class="num">False</td><td class="num"><b>True</b></td><td class="num">Thua</td></tr></table>
<p><b>Ngược với CartPole:</b> ở đây terminated là thắng, truncated là thua. Phải biết luật của từng môi trường mới đọc đúng hai cờ này.</p></div></div>''',
'''Môi trường thứ hai. State chỉ có 2 số, action có 3 lựa chọn.
Reward là trừ 1 mỗi bước, nên agent bị thúc phải tới đích sớm.
Điểm khó: đẩy phải liên tục thì xe không lên nổi, vì động cơ yếu hơn trọng lực. Phải lùi sang trái để lấy đà.
Điểm cần nhấn mạnh: cùng một cờ terminated nhưng ý nghĩa ngược nhau ở hai môi trường.'''),

("Môi trường", f'''
<h2>Khởi tạo môi trường và vòng lặp chơi một ván</h2>
<div class="body c-code"><div class="stack">{GYM_LOOP}</div>
<div class="stack"><table class="dense"><tr><th>Import từ file</th><th>Lấy gì</th></tr>
<tr><td>Thư viện <code>gymnasium</code></td><td>Môi trường</td></tr>
<tr><td><code>src/agents.py</code></td><td>Random, DP agent</td></tr>
<tr><td><code>src/discretizer.py</code></td><td>Chia ô</td></tr>
<tr><td><code>src/empirical_model.py</code></td><td>Lấy mẫu, đếm</td></tr>
<tr><td><code>src/mdp.py</code></td><td>P, R, γ</td></tr>
<tr><td><code>src/dynamic_<br>programming.py</code></td><td>VI và PI</td></tr></table>
<p>Cài đặt: <code class="cmd">pip install gymnasium numpy matplotlib</code></p></div></div>
<p><b>env.step(action)</b> trả về 5 giá trị: state mới, reward, terminated, truncated và info.</p>''',
'''Đây là mục 1 và phần khởi tạo của mục 2. Vòng lặp này chính là mô hình Agent–Environment: agent đưa action, môi trường trả state mới và reward.
Ngoài ba thư viện đề yêu cầu, nhóm dùng thêm scipy cho ma trận thưa và pyyaml để đọc cấu hình.
Bảng bên phải là bản đồ code của cả lab. Mỗi file trong src ứng với một bước của đề.
Để chạy toàn bộ lab: python -m labs.lab1_rl_foundations.src.main.'''),

("Môi trường", f'''
<h2>In ra observation, action, reward và điều kiện kết thúc</h2>
<div class="body c-code tight snug" style="grid-template-columns:1060px minmax(0,1fr);gap:36px"><div class="stack">{code("agents.py", ("def describe_environment", "core = env.unwrapped"), ("return {", "    }"), hit=("env.observation_space", "env.action_space"))}
{PRINT_OUTPUT}</div>
<div class="stack"><div><h3>Box</h3><p>Không gian <b>liên tục</b>. <code>(4,)</code> là vector 4 chiều.</p></div>
<div><h3>Discrete(2)</h3><p>Không gian <b>rời rạc</b>, có 2 lựa chọn: 0 và 1.</p></div>
<div><h3>Chú ý</h3><p>Box ghi giới hạn x là 4.8, nhưng ván dừng ngay khi |x| vượt 2.4. Phải đọc luật kết thúc riêng.</p></div></div></div>''',
'''Đề yêu cầu in ra bốn thông tin: observation space, action space, reward và điều kiện kết thúc. Đây là code và kết quả chạy thật.
Observation space và action space lấy trực tiếp từ Gymnasium. Reward và điều kiện kết thúc thì Gymnasium không có thuộc tính nào mô tả bằng chữ, nên nhóm đọc các ngưỡng trong env.unwrapped rồi ghi ra.
Giới hạn trong Box được làm tròn trên slide. 0.419 rad là 24 độ, gấp đôi ngưỡng kết thúc.'''),

("Môi trường", '''
<h2>Trả lời năm câu hỏi về môi trường</h2>
<table><tr><th style="width:30%">Câu hỏi</th><th style="width:35%">CartPole</th><th>MountainCar</th></tr>
<tr><td><b>Observation có bao nhiêu chiều?</b></td><td>4: x, v, θ, ω</td><td>2: x, v</td></tr>
<tr><td><b>State space</b></td><td>Liên tục</td><td>Liên tục</td></tr>
<tr><td><b>Action space</b></td><td>Rời rạc, 2 hành động</td><td>Rời rạc, 3 hành động</td></tr>
<tr><td><b>Reward được tính thế nào?</b></td><td>+1 mỗi bước, tối đa 500</td><td>−1 mỗi bước, thấp nhất −200</td></tr>
<tr><td><b>Khi nào episode kết thúc?</b></td><td>Gậy nghiêng quá 12°, xe ra ngoài ±2.4, hoặc đủ 500 bước</td><td>Xe tới x ≥ 0.5, hoặc đủ 200 bước</td></tr></table>
<p style="margin-top:34px"><b>Điểm chung quan trọng:</b> state liên tục còn action rời rạc. Vì state liên tục nên chưa thể lập bảng giá trị ngay.</p>''',
'''Bảng này trả lời trực tiếp năm câu hỏi ở mục 2 của đề.
Câu cuối là cầu nối sang phần MDP: state liên tục chính là lý do phải rời rạc hóa.'''),

("Random Agent", f'''
<h2>Random Agent: chọn hành động mà không nhìn state</h2>
<p class="formula" style="padding:12px 28px;margin-bottom:22px">{RANDOM_POLICY}</p>
<div class="body c-code tight snug" style="grid-template-columns:1000px minmax(0,1fr)"><div class="stack">{code("agents.py", ("class RandomAgent", "return int(self.action_space.sample())"), ("def play_episodes", "return returns"), hit=("action_space.sample()", "env.step(", "returns[i] +="),
      skip=("def __init__", "self.action_space = ", "self.action_space.seed"))}</div>
<div class="stack"><div><h3>Chính sách</h3><p>Mọi hành động có xác suất như nhau. Biến <code>obs</code> được đưa vào nhưng không dùng.</p></div>
<div><h3>G</h3><p>Tổng reward của một ván.</p></div>
<div><h3>Vì sao cần nó?</h3><p>Làm mốc so sánh. Thuật toán nào không hơn Random thì coi như chưa học được gì.</p></div></div></div>''',
'''Mục 3 của đề. Random Agent chỉ có một dòng: lấy ngẫu nhiên một hành động từ action space.
Hàm play_episodes dùng chung cho mọi agent, kể cả agent DP sau này, nên so sánh là công bằng.
Ván thứ i dùng seed 42 + i để chạy lại ra đúng kết quả cũ.'''),

("Random Agent", f'''
<h2>Learning curve của Random Agent: đi ngang, không tăng</h2>
<div class="body c2"><figure><h3>CartPole</h3>{random_chart(CP, 0, 100, [0, 25, 50, 75, 100], "Reward của Random Agent trên CartPole")}
<figcaption>Trung bình {mean(CP):.1f} ± {std(CP):.1f}, cao nhất {max(CP):.0f}.</figcaption></figure>
<figure><h3>MountainCar</h3>{random_chart(MC, -220, -100, [-200, -175, -150, -125, -100], "Reward của Random Agent trên MountainCar")}
<figcaption>Trung bình −200.0 ± 0.0. Không ván nào tới được cờ.</figcaption></figure></div>
{code("plots.py", ("moving_average = np.convolve", "moving_average = np.convolve"), hit=("np.convolve",))}
<p class="small" style="margin-top:14px">200 ván mỗi môi trường, seed = 42. Đề yêu cầu ít nhất 100 ván.</p>''',
'''Đường nhạt là reward từng ván, đường đậm là trung bình trượt 20 ván.
CartPole: dao động quanh 23.8, lên xuống do may rủi chứ không có xu hướng.
MountainCar: đường phẳng ở −200. Đi ngẫu nhiên thì trong 200 bước không ván nào lấy đủ đà.'''),

("Random Agent", f'''
<h2>Trả lời bốn câu hỏi về Random Agent</h2>
<table><tr><th style="width:33%">Câu hỏi</th><th>Trả lời</th></tr>
<tr><td><b>Reward trung bình là bao nhiêu?</b></td><td>CartPole: <b>{mean(CP):.1f}</b> trên tối đa 500. MountainCar: <b>−200</b>, mức thấp nhất.</td></tr>
<tr><td><b>Có xu hướng tăng không?</b></td><td>Không. CartPole: 100 ván đầu {mean(CP[:100]):.1f}, 100 ván sau {mean(CP[100:]):.1f}. MountainCar: luôn là −200.</td></tr>
<tr><td><b>Random agent có hội tụ không?</b></td><td>Không, vì không có gì được cập nhật. Điểm trung bình ổn định chỉ vì chính sách không bao giờ đổi, không phải vì đã học xong.</td></tr>
<tr><td><b>Vì sao cần policy học được?</b></td><td>Random bỏ qua state: gậy đang đổ sang phải vẫn có 50% khả năng đẩy sai hướng. Policy học được chọn hành động dựa trên state.</td></tr></table>''',
'''Mỗi câu trả lời đều đi kèm số liệu từ slide trước.
Chỗ dễ nhầm: trung bình trượt ổn định không có nghĩa là hội tụ. Hội tụ là tham số hoặc chính sách tiến dần về một giá trị. Random Agent không có tham số nào để cập nhật.
Đo trên 10 000 ván thì trung bình của Random trên CartPole là 22.3.'''),

("MDP", f'''
<h2>Mô hình hóa CartPole thành MDP</h2>
<p class="formula">{MDP_TUPLE}</p>
<table class="dense math" style="margin-top:22px">{MDP_ROWS}</table>
<p style="margin-top:22px"><b>Mục tiêu:</b> tìm chính sách π* có tổng reward chiết khấu lớn nhất. <b>Markov</b> nghĩa là s′ chỉ phụ thuộc vào s và a hiện tại, không cần nhớ quá khứ.</p>''',
'''Mục 4.1 của đề. MDP gồm năm thành phần.
CartPole có tính Markov vì bốn biến vị trí, tốc độ, góc và tốc độ góc đã đủ để tính bước vật lý tiếp theo.
Trong năm thành phần này, P là thứ chưa biết ở dạng bảng. Phần lớn công việc của lab là tạo ra P.'''),

("MDP", f'''
<h2>MDP trong code: một class chứa P, R và γ</h2>
<div class="body c-code tight snug" style="grid-template-columns:1060px minmax(0,1fr);gap:36px"><div class="stack">{code("mdp.py", ("@dataclass(frozen=True)", "gamma: float"), ("for a, P_a in enumerate(self.P)", "TERM phải tự quay về"), ("if np.any(self.R[self.terminal]", "R(TERM, a) phải bằng 0"), ("def n_states", "return self.P[0].shape[0]"), ("def terminal", "return self.n_states - 1"), hit=("P: tuple", "R: np.ndarray", "gamma: float", "np.allclose(P_a.sum", "np.isclose(P_a[self.terminal", "np.any(self.R[self.terminal]"), skip=("if P_a.shape", "phải là ma trận vuông", "if P_a.nnz", "có xác suất âm"))}</div>
<div class="stack"><div><h3>Bảng trong MDP</h3><table class="dense"><tr><th></th><th class="num">Kích thước</th></tr>
<tr><td><b>P[0], P[1]</b></td><td class="num">10 001 × 10 001</td></tr><tr><td><b>R</b></td><td class="num">10 001 × 2</td></tr><tr><td><b>γ</b></td><td class="num">0.99</td></tr></table></div>
<div><h3>Code tự kiểm tra</h3><p>{ROW_SUM}</p><p>{TERM_RULE}</p><p>{TERM_REWARD}</p></div>
<p>S và A không cần lưu riêng: chúng là số hàng và số cột của bảng R.</p></div></div>''',
'''Đây là file src/mdp.py. Năm thành phần của MDP trở thành ba trường dữ liệu: P, R và gamma.
P là hai ma trận, mỗi hành động một ma trận. Hàng là s, cột là s′. P là ma trận thưa, vì từ một ô chỉ tới được vài ô lân cận.
Khi tạo MDP, code kiểm tra ngay các điều kiện toán học: xác suất mỗi hàng cộng lại bằng 1, TERM tự quay về chính nó, reward ở TERM bằng 0. Sai thì báo lỗi luôn, không để DP chạy ra kết quả vô nghĩa.
Phần kiểm tra kích thước và xác suất âm được rút gọn bằng dấu ba chấm.'''),

("MDP", '''
<h2>Chưa thể dùng DP ngay: thiếu bảng state và thiếu P</h2>
<div class="body c2" style="gap:72px"><div><h3>Vì sao CartPole không phải MDP hữu hạn?</h3>
<p>Bốn biến state đều là số thực. Giữa hai góc 1° và 2° đã có vô số góc khác, nên không thể liệt kê hết các state.</p></div>
<div><h3>Vì sao không áp dụng trực tiếp DP?</h3>
<p>DP phải duyệt qua <b>từng state</b> và cần biết <b>P(s′ | s, a)</b>. CartPole có vô số state, và không cho sẵn bảng xác suất.</p></div></div>
<h3 style="margin-bottom:20px">Cách làm của lab: bốn bước</h3>
<ol class="steps"><li><b>Rời rạc hóa:</b> chia mỗi biến thành 10 khoảng, được 10 000 ô</li>
<li><b>Lấy mẫu và đếm:</b> 500 000 mẫu (s, a, r, s′) để ước lượng P và R</li>
<li><b>Dynamic Programming:</b> Value Iteration và Policy Iteration trên bảng vừa có</li>
<li><b>Đánh giá:</b> đem policy chơi trên CartPole thật, so với Random Agent</li></ol>''',
'''Slide này trả lời hai câu hỏi ở mục 4.1, rồi đưa ra lộ trình cho phần còn lại.
Bước 1 giải quyết vấn đề vô số state. Bước 2 giải quyết vấn đề chưa biết P. Sau đó DP mới chạy được.
Mỗi bước ứng với một mục 4.2, 4.3, 4.4, 4.5 của đề.'''),

("Rời rạc hóa", f'''
<h2>Rời rạc hóa: đổi 4 số thực thành 1 mã ô</h2>
<p class="formula" style="padding:12px 28px;margin-bottom:22px">{BIN_FORMULA}</p>
<div class="body c-code tight" style="grid-template-columns:1060px minmax(0,1fr);gap:36px"><div class="stack">{code("discretizer.py", ("self.shape = (bins,)", "self.edges ="), ("def encode", "return np.ravel_multi_index"), hit=("self.edges =", "np.searchsorted", "np.ravel_multi_index"))}
<table class="dense"><tr><th>Biến</th><th class="num">x</th><th class="num">v</th><th class="num">θ</th><th class="num">ω</th></tr>
<tr><td>Giới hạn</td><td class="num">±2.4</td><td class="num">±3</td><td class="num">±12°</td><td class="num">±3</td></tr>
<tr><td>Độ rộng một ô (B = 10)</td><td class="num">0.48</td><td class="num">0.6</td><td class="num">2.4°</td><td class="num">0.6</td></tr></table></div>
<div class="stack"><div><h3>Ví dụ với B = 10</h3><p>x = 0.1, v = 0.2, θ = 10°, ω = 0.3</p><p>Các bin là (5, 5, 9, 5), ghép lại thành {BIN_EXAMPLE}</p></div>
<div><h3>Tổng số state</h3><p>10⁴ = 10 000 ô, cộng thêm 1 trạng thái TERM.</p></div>
<p class="small muted">Tốc độ vượt ±3 được xếp vào ô ngoài cùng.</p></div></div>''',
'''Mục 4.2 của đề. Mỗi biến chia thành B khoảng đều nhau, rồi ghép bốn chỉ số thành một mã duy nhất, giống như đọc một số có bốn chữ số.
Trong đề ghi 10! bằng 10 000, đúng ra là 10 mũ 4.
Ô 5595 sẽ được dùng làm ví dụ xuyên suốt: gậy đang nghiêng phải khoảng 10 độ, sắp đổ.'''),

("Rời rạc hóa", f'''
<h2>Tăng số bins: chi tiết hơn, nhưng nhanh chóng thiếu dữ liệu</h2>
<table class="dense"><tr><th class="num">Bins</th><th class="num">Số ô</th><th class="num">Mẫu mỗi cặp (s, a)</th><th class="num">Độ phủ</th><th class="num">Thời gian VI</th><th class="num">Điểm trên CartPole thật</th></tr>{bin_rows()}</table>
<div class="body c2" style="margin-top:34px"><div><h3>Nếu tăng số bins thì sao?</h3><p>Mỗi ô nhỏ hơn nên mô tả state chính xác hơn. Nhưng số ô tăng theo lũy thừa 4: từ 10 lên 18 bins, số ô tăng 10.5 lần.</p></div>
<div><h3>Trade-off</h3><p>Ít bins: tính nhanh nhưng thô. Nhiều bins: tốn thời gian, bộ nhớ và <b>cần nhiều mẫu hơn</b>. Ở 18 bins điểm giảm vì mỗi cặp chỉ có 2.4 mẫu.</p></div></div>
<p class="small muted">Cùng 500 000 mẫu, γ = 0.99, seed = 42. Điểm: policy của Value Iteration, 100 ván, trung bình ± độ lệch chuẩn.</p>''',
'''Trả lời hai câu hỏi ở mục 4.2 bằng thí nghiệm: giữ nguyên số mẫu, chỉ đổi số bins.
Từ 4 lên 10 bins, điểm tăng từ 202 lên 329. Từ 10 lên 14 bins, điểm gần như không đổi, chênh lệch nhỏ hơn nhiều so với độ lệch chuẩn.
Ở 18 bins, điểm tụt xuống 221. Tính toán vẫn nhanh, nhưng model thiếu dữ liệu. Vì vậy nhóm chọn 10 bins.
Lưu ý: bảng này chỉ dùng một seed lấy mẫu.'''),

("Ước lượng", f'''
<h2>Thu thập mẫu (s, a, r, s′) từ CartPole</h2>
<div class="body c-code tight" style="grid-template-columns:1060px minmax(0,1fr);gap:36px"><div class="stack">{code("empirical_model.py", ("def sample(self", "return Transitions("), hit=("rng.uniform(", "rng.integers(", "cartpole.state = obs[k]", "cartpole.step("))}</div>
<div class="stack"><ol class="steps"><li>Đặt xe vào một state ngẫu nhiên trong giới hạn</li><li>Chọn action ngẫu nhiên</li><li>Đi đúng một bước, ghi lại r và s′</li><li>Lặp 500 000 lần</li></ol>
<div><h3>Vì sao không để Random Agent chơi rồi ghi lại?</h3><p>Nhóm đã thử: 2 000 ván chỉ ghé qua 207 trên 10 000 ô. Lấy mẫu đều thì phủ hết.</p></div></div></div>''',
'''Mục 4.3 của đề. Mỗi mẫu là một bước đi độc lập: đặt state, chọn action, bước một lần.
Cách này cần quyền đặt trực tiếp trạng thái của mô phỏng. Với robot thật thì không làm được dễ dàng như vậy.
Nhược điểm: các mẫu trải đều, không tập trung vào những state mà policy tốt hay đi qua.'''),

("Ước lượng", f'''
<h2>Ước lượng P và R: đếm rồi chia</h2>
<p class="formula" style="padding:14px 28px;margin-bottom:22px">{COUNT_FORMULA}</p>
<div class="body c-code"><div class="stack">{code("empirical_model.py", ("N_sas = sparse", "r_sum ="), ("inverse = np.divide", "R_a = r_sum"), hit=("N_sas =", "P_a =", "R_a ="))}
<p>CartPole là tất định, nhưng <b>P̂ vẫn là xác suất</b>: nhiều state khác nhau bị gộp vào một ô, nên từ cùng một ô có thể tới nhiều ô khác nhau.</p></div>
<div class="stack"><div><h3>Ví dụ: ô 5595, đẩy trái</h3><table class="dense"><tr><th>Tới ô</th><th class="num">Số lần</th><th class="num">P̂</th></tr>
<tr class="pick"><td><b>5596</b></td><td class="num"><b>8</b></td><td class="num"><b>0.333</b></td></tr><tr><td>5595</td><td class="num">5</td><td class="num">0.208</td></tr>
<tr><td>TERM</td><td class="num">5</td><td class="num">0.208</td></tr><tr><td>5495</td><td class="num">3</td><td class="num">0.125</td></tr><tr><td>5496</td><td class="num">3</td><td class="num">0.125</td></tr>
<tr><td><b>Tổng</b></td><td class="num"><b>24</b></td><td class="num"><b>1</b></td></tr></table></div>
<p>R̂ = 1 ở mọi cặp đã gặp.</p></div></div>''',
'''Công thức này giống hệt trong đề: đếm số lần (s, a) dẫn tới s′, chia cho tổng số lần gặp (s, a).
Ví dụ là số thật từ 500 000 mẫu: ở ô 5595, đẩy trái 24 lần thì 8 lần tới ô 5596, nên xác suất là 8 chia 24.
Cặp nào chưa có mẫu thì coi như dẫn tới TERM với reward 0, để policy tránh những hành động chưa từng thử.
Ma trận P có 10 001 × 10 001 ô nhưng phần lớn bằng 0, nên nhóm dùng ma trận thưa của scipy.'''),

("Ước lượng", f'''
<h2>Từ mẫu tới MDP: hàm fit ghép P̂ và R̂ lại</h2>
<div class="body c-code tight snug mini" style="grid-template-columns:1100px minmax(0,1fr);gap:32px"><div class="stack">{code("empirical_model.py", ("s = self.discretizer.encode(data.obs)", "return MDP("), ("empty = np.flatnonzero", "return (P_a + to_terminal)"), ("def coverage", "return float(np.mean"), hit=("s = self.discretizer.encode", "s_next = np.where", "return MDP(", "empty = ", "self.N_sa > 0"))}</div>
<div class="stack"><ol class="steps"><li>Đổi obs thành mã ô s</li><li>Ván kết thúc thì s′ = TERM</li><li>Đếm riêng cho từng hành động</li><li>Đóng gói thành MDP</li></ol>
<div><h3>Cặp chưa có mẫu</h3><p>{UNSEEN}</p><p>{UNSEEN_R}</p><p>Coi như thua ngay, để policy tránh hành động chưa từng thử.</p></div></div></div>''',
'''Slide trước là công thức cho một hành động. Slide này là cách ghép toàn bộ lại thành một MDP hoàn chỉnh.
Đoạn đầu là hàm fit. Đoạn giữa xử lý các cặp chưa có mẫu. Đoạn cuối tính độ phủ, dùng ở slide sau.
Với 10 bins thì không có cặp nào bị trống. Với 14 bins có 110 cặp trống.'''),

("Ước lượng", f'''
<h2>Cần bao nhiêu mẫu? Khoảng 25 mẫu cho mỗi cặp (s, a)</h2>
<p class="formula" style="padding:14px 28px;margin-bottom:26px">{COVER}</p>
<div class="body c2" style="gap:64px"><table class="dense"><tr><th class="num">Số mẫu (10 bins)</th><th class="num">λ</th><th class="num">Độ phủ đo được</th></tr>
<tr><td class="num">50 000</td><td class="num">2.5</td><td class="num">91.63%</td></tr><tr><td class="num">100 000</td><td class="num">5</td><td class="num">99.31%</td></tr>
<tr class="pick"><td class="num"><b>500 000</b></td><td class="num"><b>25</b></td><td class="num"><b>100%</b>, ít nhất 9 mẫu mỗi cặp</td></tr></table>
<table class="dense"><tr><th>Random Agent chơi trong</th><th class="num">Số bước sống được</th></tr>
<tr><td>CartPole thật</td><td class="num"><b>{float(AUDIT[10]["real_mean"]):.1f}</b></td></tr><tr><td>Model 10 bins</td><td class="num">{float(AUDIT[10]["model_mean"]):.1f}</td></tr>
<tr><td>Model 14 bins</td><td class="num">{float(AUDIT[14]["model_mean"]):.1f}</td></tr><tr><td>Model 18 bins</td><td class="num">{float(AUDIT[18]["model_mean"]):.1f}</td></tr></table></div>
<div class="body c2" style="gap:64px;margin-top:4px"><div><h3>Cần bao nhiêu samples?</h3><p>λ = 5 đã phủ hơn 99%. λ = 25 thì phủ hết. Lưới 18 bins cần khoảng 5.25 triệu mẫu để đạt λ = 25.</p></div>
<div><h3>Model có chính xác không?</h3><p>Chỉ gần đúng. Reward đúng hoàn toàn. P̂ bị lệch do gộp ô (10, 14 bins) và do thiếu mẫu (18 bins).</p></div></div>''',
'''λ là số mẫu trung bình cho mỗi cặp state và action. Độ phủ là tỉ lệ cặp có ít nhất một mẫu. Độ phủ đo được khớp với công thức 1 trừ e mũ trừ λ.
Để kiểm tra model, nhóm cho Random Agent chơi 10 000 ván trong model và 10 000 ván trên CartPole thật. Model càng tốt thì hai con số càng gần nhau.
10 bins: 17.5 so với 22.3, tức là model làm gậy đổ sớm hơn thật. 18 bins thì 81.8% số ván phải dừng vì gặp cặp chưa có mẫu.'''),

("DP", f'''
<h2>Dynamic Programming là thuật toán loại gì?</h2>
<p class="answer">DP tính giá trị V(s) của mọi state bằng cách lặp phương trình Bellman trên model đã biết, rồi suy ra chính sách tốt nhất.</p>
<table><tr><th style="width:24%">Loại</th><th style="width:39%">Nghĩa là gì?</th><th>Trong lab này</th></tr>
<tr><td class="q">Model-based</td><td>Phải biết P và R thì mới tính được</td><td>Dùng P̂ và R̂ ước lượng từ 500 000 mẫu</td></tr>
<tr><td><b>Planning</b></td><td>Tính toán trên model, không tương tác với môi trường</td><td>Không chơi ván nào trong lúc chạy DP</td></tr>
<tr><td><b>Value-based</b></td><td>Tính giá trị trước, suy ra chính sách sau</td><td>{ARGMAX}</td></tr>
<tr><td><b>Tabular</b></td><td>Lưu giá trị trong bảng, mỗi state một số</td><td>Bảng V có 10 001 số</td></tr>
<tr><td><b>Bootstrapping</b></td><td>Dùng giá trị ước lượng của s′ để cập nhật s</td><td>Mỗi lượt quét cập nhật mọi state cùng lúc</td></tr></table>''',
'''Mục 4.4 của đề. Trước khi vào công thức, cần biết DP thuộc loại nào.
Điểm khác lớn nhất so với Q-learning ở Lab 2: DP là model-based, Q-learning là model-free.
Q-learning thay tổng theo P bằng các mẫu thật gặp trong lúc chơi.'''),

("DP", f'''
<h2>Toàn bộ công thức của Dynamic Programming</h2>
<p class="formula" style="padding:14px 28px">{BELLMAN}</p>
<table class="dense math" style="margin-top:14px">{DP_ROWS}</table>
<p class="small" style="margin-top:16px"><b>V(s)</b>: tổng reward chiết khấu kỳ vọng từ s. <b>γ</b> = 0.99. <b>ε</b>: ngưỡng dừng. Vì reward mỗi bước là 1, V không vượt quá 1 / (1 − γ) = 100.</p>''',
'''Công thức trên cùng là công thức Value Iteration trong đề. Các dòng dưới tách nó ra từng phần.
Chỗ khác nhau cốt lõi: Value Iteration có max ngay trong mỗi lần cập nhật. Policy Iteration tách làm hai: chấm điểm chính sách trước, cải thiện sau.
Hai slide tiếp theo đi vào code của từng thuật toán.'''),

("DP", f'''
<h2>Value Iteration: lặp max Q tới khi V không đổi</h2>
<p class="formula" style="padding:12px 28px;margin-bottom:22px">{VI_FORMULA}</p>
<div class="body c-code tight snug"><div class="stack">{code("dynamic_programming.py", ("def q_values", "return self.mdp.R"), ("V = np.zeros(self.mdp.n_states)", "return Solution(V, Q, self.greedy(Q)"), hit=("expected_next =", "return self.mdp.R", "V_new = self.q_values(V).max", "converged = deltas"))}</div>
<div class="stack"><ol class="steps"><li>Bắt đầu với V = 0 ở mọi ô</li><li>Tính Q cho mọi cặp (s, a)</li><li>V mới = Q lớn nhất ở mỗi ô</li><li>Dừng khi V thay đổi ít hơn ε</li></ol>
<div><h3>Ví dụ: ô 5595</h3><p>{VI_EXAMPLE[0]}</p><p>{VI_EXAMPLE[1]}</p><p>Vậy nên đẩy phải.</p></div></div></div>''',
'''Dòng P_a @ V là phép nhân ma trận với vector, chính là tổng theo s′ trong công thức, tính cho mọi state cùng lúc.
Ví dụ dùng V đã hội tụ. 25.28 và 47.15 là giá trị kỳ vọng của ô tiếp theo khi đẩy trái và đẩy phải.
Ở ô 5595 gậy đang nghiêng phải, nên đẩy xe sang phải để đỡ. DP tự tìm ra điều này, không ai lập trình trước.'''),

("DP", f'''
<h2>Policy Iteration: chấm điểm chính sách, rồi cải thiện</h2>
<p class="formula" style="padding:12px 28px;margin-bottom:22px">{PI_FORMULA}</p>
<div class="body c-code tight snug"><div class="stack">{code("dynamic_programming.py", ("while not stable", "iterations += 1"), ("for _ in range(self.max_sweeps)", "return V, True"), ("best = self.greedy(Q)", "return np.where("), hit=("self.evaluate(policy", "self.improve(policy", "V_new = R_pi", "return np.where("))}</div>
<div class="stack"><div><h3>1. Policy Evaluation</h3><p>Giữ nguyên π, tính V của π. Có hai cách: lặp nhiều lượt, hoặc giải thẳng hệ</p><p>{PI_EXACT}</p></div>
<div><h3>2. Policy Improvement</h3><p>Ở mỗi ô, đổi sang hành động có Q lớn hơn.</p></div>
<div><h3>Dừng</h3><p>Khi không còn ô nào đổi hành động.</p></div></div></div>''',
'''Policy Iteration tách việc thành hai bước lặp đi lặp lại.
Đoạn code đầu là vòng ngoài. Đoạn giữa là Evaluation kiểu lặp. Đoạn cuối là Improvement.
Improvement chỉ đổi hành động khi Q tốt hơn hẳn, để tránh lặp mãi khi hai hành động bằng điểm nhau.
Bắt đầu với chính sách luôn đẩy trái, sau 8 vòng thì chính sách không đổi nữa.'''),

("DP", f'''
<h2>Policy Evaluation: hai cách tính V của một chính sách</h2>
<p class="formula" style="padding:12px 28px;margin-bottom:22px">{FIXED}</p>
<div class="body c-code tight snug mini" style="grid-template-columns:1100px minmax(0,1fr);gap:32px"><div class="stack">{code("dynamic_programming.py", ("def _fix_policy", "return P_pi.tocsr()"), ('if self.evaluation == "exact"', "return V_new, True"), ("for _ in range(self.max_sweeps)", "return V, True"), hit=("P_pi = sum(", "V_new = spsolve(", "V_new = R_pi"), skip=("deltas.append",))}</div>
<div class="stack"><div><h3>Cố định π</h3><p>Mỗi ô chỉ còn một hành động, nên hai ma trận P gộp thành một.</p></div>
<div><h3>Cách 1: giải hệ</h3><p>{PI_EXACT}</p><p>Chính xác, nhưng tốn bộ nhớ.</p></div>
<div><h3>Cách 2: lặp</h3><p>Thay V vào vế phải tới khi V gần như đứng yên.</p></div></div></div>''',
'''Đây là phần chi tiết của bước Evaluation ở slide trước.
Hàm _fix_policy lấy đúng hàng P ứng với hành động mà π chọn. Sau đó không còn max nữa, nên phương trình trở thành tuyến tính và giải thẳng được.
Đoạn giữa là cách giải hệ bằng spsolve. Đoạn cuối là cách lặp. Slide sau so sánh chi phí của hai cách.'''),

("DP", f'''
<h2>Hội tụ: PI ít vòng hơn, nhưng VI ít lượt quét hơn</h2>
<div class="body c-fig"><figure>{convergence_chart()}
<figcaption>Độ thay đổi lớn nhất của V sau mỗi lượt quét, thang log, lưới 10 bins. Mỗi lần đường cam nhảy lên là một lần PI đổi chính sách.</figcaption></figure>
<div class="stack"><table class="dense"><tr><th>10 bins</th><th class="num">Vòng</th><th class="num">Lượt quét</th></tr>
<tr><td class="q">Value Iteration</td><td class="num">{num(len(DP["vi_deltas"]))}</td><td class="num"><b>{num(len(DP["vi_deltas"]))}</b></td></tr>
<tr><td class="s">Policy Iteration</td><td class="num"><b>{DP["pi_rounds"]}</b></td><td class="num">{num(len(DP["pi_deltas"]))}</td></tr></table>
<p><b>Hai thuật toán cho cùng một chính sách</b> ở cả 10 000 ô.</p>
<p>Mỗi vòng PI phải quét rất nhiều lượt để chấm điểm chính sách. Vì vậy ít vòng không có nghĩa là nhanh hơn.</p></div></div>''',
'''Trục dọc là max của độ thay đổi V, thang log. Xuống thấp nghĩa là gần hội tụ.
Value Iteration là một đường giảm đều. Policy Iteration có răng cưa: mỗi lần đổi chính sách thì V lại phải tính lại.
Ngưỡng dừng khác nhau: VI dừng ở 1e−6, bước Evaluation của PI dừng ở 1e−7. Đây là một phần lý do PI cần nhiều lượt quét hơn.'''),

("DP", f'''
<h2>So sánh chi phí: Value Iteration nhanh và nhẹ nhất</h2>
<table class="dense"><tr><th class="num">Bins</th><th>Phương pháp</th><th class="num">Vòng</th><th class="num">Lượt quét V</th><th class="num">Thời gian</th><th class="num">RAM tăng thêm</th></tr>{bench_rows()}</table>
<div class="body c2" style="gap:64px;margin-top:34px"><div><h3>Phương pháp nào hội tụ nhanh hơn?</h3><p>Tính theo số vòng: Policy Iteration. Tính theo thời gian chạy: Value Iteration.</p></div>
<div><h3>Phương pháp nào tốn tài nguyên hơn?</h3><p>Policy Iteration giải hệ phương trình. Lên 14 bins, nó chậm hơn VI {B14["pi_spsolve"]["time_mean_sec"] / B14["vi"]["time_mean_sec"]:.0f} lần và tốn thêm {B14["pi_spsolve"]["delta_rss_mb"]:.0f} MB.</p></div></div>
<p class="small muted">Thời gian: trung bình 3 lần chạy trên cùng một máy, mỗi lần một tiến trình riêng.</p>''',
'''Trả lời hai câu hỏi so sánh của đề. Phải nói rõ nhanh theo nghĩa nào: số vòng hay thời gian.
Giải hệ phương trình cho kết quả chính xác nhưng tốn bộ nhớ, vì ma trận thưa trở nên dày khi phân tích.
Số giây phụ thuộc vào máy. Điều đáng tin là thứ tự: VI nhanh nhất, PI lặp theo sát, PI giải hệ chậm nhất.'''),

("Đánh giá", f'''
<h2>Đem policy ra chơi thật: chỉ cần tra bảng</h2>
<p class="formula" style="padding:12px 28px;margin-bottom:22px">{DP_ACT}</p>
<div class="body c-code tight snug mini" style="grid-template-columns:1100px minmax(0,1fr);gap:32px"><div class="stack">{code("agents.py", ("class PolicyAgent", "return int(self.policy["), hit=("self.policy[self.discretizer.encode(obs)]",))}
{code("main.py", ('with gym.make("CartPole-v1") as env', "returns = {name: play_episodes"), hit=("PolicyAgent(", "play_episodes("))}</div>
<div class="stack"><ol class="steps"><li>Nhận obs từ môi trường</li><li>Đổi obs thành mã ô s</li><li>Lấy hành động trong bảng π*</li></ol>
<div><h3>So sánh công bằng</h3><p>Random và DP dùng chung hàm <code>play_episodes</code>, cùng 100 ván, cùng seed.</p></div>
<p>Lúc chơi không tính toán gì thêm và không cần P nữa.</p></div></div>''',
'''Trước khi xem kết quả, đây là cách đưa policy ra môi trường thật.
Policy là một mảng 10 001 số, mỗi số là 0 hoặc 1. Lúc chơi, agent chỉ đổi quan sát thành mã ô rồi tra bảng.
Hàm play_episodes đã giới thiệu ở phần Random Agent, dùng lại nguyên vẹn.'''),

("Đánh giá", f'''
<h2>Trên CartPole thật, DP đạt {mean(DP["returns"]):.0f} điểm, gấp {mean(DP["returns"]) / mean(RANDOM["returns"]):.0f} lần Random</h2>
<div class="body c-fig"><figure>{episode_dots()}
<figcaption>Mỗi chấm là một ván. 100 ván mỗi agent, cùng seed.</figcaption></figure>
<div class="stack"><table class="dense"><tr><th></th><th class="num">Random</th><th class="num">DP</th></tr>
<tr><td>Reward trung bình</td><td class="num">{mean(RANDOM["returns"]):.1f}</td><td class="num"><b>{mean(DP["returns"]):.1f}</b></td></tr>
<tr><td>Độ lệch chuẩn</td><td class="num">{std(RANDOM["returns"]):.1f}</td><td class="num">{std(DP["returns"]):.1f}</td></tr>
<tr><td>Lệch chuẩn / trung bình</td><td class="num">{std(RANDOM["returns"]) / mean(RANDOM["returns"]) * 100:.0f}%</td><td class="num"><b>{std(DP["returns"]) / mean(DP["returns"]) * 100:.0f}%</b></td></tr>
<tr><td>Ván tệ nhất, tốt nhất</td><td class="num">{min(RANDOM["returns"]):.0f}, {max(RANDOM["returns"]):.0f}</td><td class="num">{min(DP["returns"]):.0f}, {max(DP["returns"]):.0f}</td></tr></table>
<p><b>Tốc độ hội tụ:</b> DP hội tụ sau 969 lượt quét. Random không học nên không hội tụ.</p>
<p><b>Độ ổn định:</b> ván tệ nhất của DP vẫn hơn ván tốt nhất của Random.</p></div></div>''',
'''Mục 4.5 của đề, so sánh theo ba tiêu chí: reward trung bình, tốc độ hội tụ, độ ổn định.
Policy của VI và PI giống nhau nên điểm cũng giống nhau, chỉ cần vẽ một hàng DP.
Độ lệch chuẩn tuyệt đối của DP lớn hơn, nhưng so với trung bình thì nhỏ hơn. Vì vậy cần nhìn tỉ lệ chứ không chỉ nhìn con số 114.
Nếu lấy mốc Random đo trên 10 000 ván là 22.3 thì DP gấp 14.8 lần.'''),

("Đánh giá", f'''
<h2>DP tự tìm ra quy tắc: gậy đổ hướng nào, đẩy xe hướng đó</h2>
<div class="body c2" style="grid-template-columns:660px minmax(0,1fr);gap:64px"><figure>{policy_map()}</figure>
<div class="stack"><p>Xe đang ở gần giữa và gần như đứng yên. Mũi tên là hướng đẩy, ô càng đậm thì V càng cao.</p>
<div><h3>Vì sao chưa đạt 500 điểm mọi ván?</h3><table class="dense"><tr><th>Lý do dừng (100 ván)</th><th class="num">Random</th><th class="num">DP</th></tr>
<tr><td>Gậy đổ</td><td class="num">{stops(RANDOM["reasons"], "theta")}</td><td class="num"><b>{stops(DP["reasons"], "theta")}</b></td></tr>
<tr><td>Xe ra ngoài ±2.4</td><td class="num">{stops(RANDOM["reasons"], "x")}</td><td class="num"><b>{stops(DP["reasons"], "x")}</b></td></tr>
<tr><td>Đủ 500 bước</td><td class="num">{stops(RANDOM["reasons"], "time")}</td><td class="num"><b>{stops(DP["reasons"], "time")}</b></td></tr></table></div>
<p>DP <b>không làm đổ gậy lần nào</b>, nhưng xe trôi dần ra biên. Một ô vị trí rộng tới 0.48, nên model khó thấy xe đang trôi chậm.</p></div></div>''',
'''Đây là hình ở slide đầu. Góc trên phải: gậy nghiêng phải và đang đổ thêm sang phải, nên đẩy phải. Góc dưới trái thì ngược lại.
Hai ô ở góc trên bên phải có mũi tên trái: ở đó gậy gần như chắc chắn đổ, hai hành động gần như bằng điểm nhau.
Nhóm ghi lại lý do dừng của từng ván. Cả 84 ván dừng sớm của DP đều do xe ra khỏi biên, không phải do gậy đổ.'''),

("Phân tích", '''
<h2>DP có cần model không? Có, vì P nằm ngay trong công thức</h2>
<div class="body c2" style="gap:72px"><div class="stack"><div><h3>Câu 1. DP có cần environment model không?</h3>
<p><b>Bắt buộc.</b> Mỗi lần cập nhật V(s) phải cộng theo mọi s′ với trọng số P(s′ | s, a). Không có P thì không tính được.</p></div>
<p>Trong lúc chạy DP, agent không chơi ván nào. Nó chỉ tính trên bảng P̂ và R̂.</p></div>
<div class="stack"><div><h3>Câu 2. Vì sao phải ước lượng P trước?</h3>
<p>Gymnasium chỉ cho gọi <code>env.step()</code>, không cho sẵn bảng xác suất giữa các ô. Vì vậy phải lấy mẫu, đếm, rồi mới có P̂ để đưa vào DP.</p></div>
<p><b>P̂ sai thì policy sai theo.</b> DP tìm chính sách tối ưu cho <i>model</i>, không phải cho môi trường thật.</p></div></div>
<table><tr><th style="width:25%">Bằng chứng</th><th class="num">Mẫu mỗi cặp</th><th class="num">Điểm trên CartPole thật</th></tr>
<tr><td>10 bins</td><td class="num">25.0</td><td class="num"><b>'''+f'{DATA["bins"]["10"]["mean"]:.0f}'+'''</b></td></tr>
<tr><td>18 bins</td><td class="num">2.4</td><td class="num">'''+f'{DATA["bins"]["18"]["mean"]:.0f}'+'''</td></tr></table>''',
'''Mục 5 của đề, hai câu đầu.
Ý quan trọng nhất: DP tối ưu cho model. Nếu model lệch thì chính sách tối ưu của model vẫn có thể kém ở ngoài thật.
Bằng chứng: lưới 18 bins chi tiết hơn nhưng thiếu mẫu, nên điểm thấp hơn lưới 10 bins.'''),

("Phân tích", f'''
<h2>State space lớn hoặc liên tục: vướng nhất là dữ liệu</h2>
<div class="body c2" style="gap:72px"><div class="stack"><h3>Câu 3. Với 100 000 state, DP còn khả thi không?</h3>
<p>Nhóm thử lưới 18 bins, tức là {num(DATA["bins"]["18"]["cells"])} ô:</p>
<ul><li><b>Tính toán:</b> Value Iteration vẫn chạy được, khoảng {DATA["bins"]["18"]["vi_seconds"]:.0f} giây</li>
<li><b>Dữ liệu:</b> 500 000 mẫu chỉ phủ {DATA["bins"]["18"]["coverage"] * 100:.1f}% số cặp, điểm giảm còn {DATA["bins"]["18"]["mean"]:.0f}</li>
<li><b>PI giải hệ:</b> mới 14 bins đã mất {B14["pi_spsolve"]["time_mean_sec"]:.0f} giây</li></ul>
<p>Vậy VI chạy được nếu P thưa, nhưng cần khoảng 5.25 triệu mẫu mới đủ tốt.</p></div>
<div class="stack"><h3>Câu 4. Vì sao DP khó áp dụng cho môi trường continuous?</h3>
<ul><li>Có vô số state, không lập bảng được</li><li>Chia ô thì số ô tăng theo lũy thừa của số chiều</li><li>Chia thô thì mất chi tiết, chia mịn thì thiếu mẫu</li></ul>
<table class="dense"><tr><th>Số chiều, 10 bins mỗi chiều</th><th class="num">Số ô</th></tr><tr><td>2 (MountainCar)</td><td class="num">100</td></tr><tr class="pick"><td>4 (CartPole)</td><td class="num">10 000</td></tr><tr><td>8</td><td class="num">100 000 000</td></tr></table>
<p>Hiện tượng này gọi là <b>curse of dimensionality</b>.</p></div></div>''',
'''Câu 3: cần tách hai loại chi phí. Tính toán với Value Iteration trên ma trận thưa thì chưa phải vấn đề ở mức 100 000 state. Vấn đề là có đủ mẫu để ước lượng P hay không.
Câu 4: thêm một biến state là số ô nhân lên 10 lần. Với 8 biến đã là 100 triệu ô.
Đó là lý do sau này phải dùng mạng nơ-ron để xấp xỉ giá trị thay vì lưu bảng.'''),

("Phân tích", f'''
<h2>Ưu điểm và nhược điểm lớn nhất của model-based DP</h2>
<div class="body c2" style="gap:72px"><div class="stack"><h3 class="good">Ưu điểm: có model tốt thì tìm policy rất nhanh</h3>
<ul><li>Không cần chơi thử trong lúc tính</li><li>969 lượt quét, khoảng 1 giây, là có policy {mean(DP["returns"]):.0f} điểm</li><li>Có điều kiện dừng rõ ràng, chắc chắn hội tụ khi γ &lt; 1</li><li>Đổi reward thì tính lại được ngay, không cần lấy mẫu lại</li></ul></div>
<div class="stack"><h3 class="bad">Nhược điểm: phụ thuộc hoàn toàn vào model</h3>
<ul><li>Model lệch thì policy lệch theo: xe trôi ra biên trong {stops(DP["reasons"], "x")} trên 100 ván</li><li>Số ô và số mẫu tăng rất nhanh theo số chiều</li><li>Phải lấy mẫu phủ hết các ô, khó làm với hệ thống thật</li></ul></div></div>
<table><tr><th style="width:26%">So với Lab 2</th><th>Dynamic Programming</th><th>Q-learning</th></tr>
<tr><td>Cần model?</td><td>Có, model-based</td><td>Không, model-free</td></tr>
<tr><td>Dữ liệu dùng để</td><td>Ước lượng P̂, R̂ một lần, rồi tính</td><td>Cập nhật Q ngay sau mỗi bước chơi</td></tr>
<tr><td>Công thức cập nhật</td><td>Tổng theo mọi s′, có trọng số P</td><td>Chỉ dùng một s′ vừa gặp</td></tr></table>''',
'''Câu 5 của mục phân tích.
Ưu điểm: khi đã có model, việc tìm chính sách chỉ là tính toán.
Nhược điểm: mọi sai số của model đi thẳng vào chính sách.
Bảng dưới nối sang Lab 2: Q-learning bỏ bước ước lượng P, học thẳng từ trải nghiệm.'''),

("Phân tích", f'''
<h2>Ba điều rút ra từ Lab 1</h2>
<ol class="steps" style="font-size:33px;gap:34px;max-width:1360px"><li><b>MDP là cách viết bài toán để máy tính giải được</b><br><span class="muted">Có đủ S, A, P, R, γ thì mới áp dụng được Dynamic Programming.</span></li>
<li><b>Chính sách chỉ tốt bằng model của nó</b><br><span class="muted">10 bins với 25 mẫu mỗi cặp đạt {DATA["bins"]["10"]["mean"]:.0f} điểm. 18 bins chỉ có 2.4 mẫu nên còn {DATA["bins"]["18"]["mean"]:.0f} điểm.</span></li>
<li><b>VI và PI cho cùng kết quả, khác nhau ở chi phí</b><br><span class="muted">PI ít vòng hơn (8 so với 969), nhưng VI chạy nhanh hơn và tốn ít bộ nhớ hơn.</span></li></ol>
<p class="muted" style="margin-top:auto">Hạn chế: chỉ một seed lấy mẫu (42), và mẫu được lấy đều trên toàn lưới chứ không theo đường đi thật của policy.</p>''',
'''Nhắc lại ba ý chính, mỗi ý một câu.
Kết nối với Lab 2: nếu không muốn ước lượng P, ta học thẳng Q từ trải nghiệm. Đó là Q-learning và SARSA.
Cảm ơn cô và các bạn. Mời đặt câu hỏi.'''),
]
