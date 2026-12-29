"""Nội dung slide Lab 2, theo đúng thứ tự của đề. Mỗi slide: (phần, HTML, ghi chú người nói[, class])."""

from labs.lab2_single_agent_rl.demo.server import CLIFF_CELLS, LAKE_4X4, LAKE_8X8
from labs.lab2_single_agent_rl.docs.slides.build_slides import (
    HERE, Q_COLOR, Q_TABLES, S_COLOR, SUMMARY, board, code, code_box, curve,
    data_uri, lake_picture, line_chart, percent, tex,
)

E2, E3 = SUMMARY["exp2"], SUMMARY["exp3"]
E4, E5 = SUMMARY["exp4"]["CliffWalking"], SUMMARY["exp5"]
PATHS = SUMMARY["exp4"]["paths"]
DRY, SLIP = E2["is_slippery=False"], E2["is_slippery=True"]
Q, S = "Q-learning", "SARSA"
QT, ST = '<span class="q">Q-learning</span>', '<span class="s">SARSA</span>'


def pc(value: float) -> str:
    return f"{value * 100:.1f}%"


def win(run: dict) -> str:
    return f'{run["final_greedy_win_rate_mean"] * 100:.1f}% ± {run["final_greedy_win_rate_std"] * 100:.1f}'


def num(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def minus(value: float) -> str:
    return f"{value:.1f}".replace("-", "−")


def win_chart(kind: str, algorithms: tuple, **options) -> str:
    colors, shift = {Q: Q_COLOR, S: S_COLOR}, {Q: -14, S: 14} if len(algorithms) == 2 else {Q: 0}
    return line_chart([curve(f"{kind}|{a}|0.9995", a, colors[a], label_dy=shift[a]) for a in algorithms],
                      x_max=20000, y_range=(0, 1), y_ticks=[0, .25, .5, .75, 1], y_format=percent, **options)


def error_chart(kind: str, algorithms: tuple, high: float, ticks: list, **options) -> str:
    colors, shift = {Q: Q_COLOR, S: S_COLOR}, {Q: 0, S: -20} if len(algorithms) == 2 else {Q: 0}
    return line_chart([curve(f"{kind}|{a}|0.9995", a, colors[a], error=True, label_dy=shift[a]) for a in algorithms],
                      x_max=20000, y_range=(0, high), y_ticks=ticks, y_format=lambda v: f"{v:.1f}", **options)


DECAYS = [("0.99", "#84b9f3"), ("0.999", "#338ced"), ("0.9995", "#1757ac"), ("0.9999", "#0b2f61")]


def decay_chart(algorithm: str) -> str:
    shift = {"0.99": 34, "0.999": -26, "0.9995": 4, "0.9999": 0}
    return line_chart([curve(f"slip|{algorithm}|{d}", d, c, band=False, label_dy=shift[d]) for d, c in DECAYS],
                      x_max=20000, y_range=(0, .8), y_ticks=[0, .2, .4, .6, .8], y_format=percent,
                      width=760, height=470, label=f"Tỉ lệ thắng lúc train của {algorithm} theo từng mức ε decay")


def decay_rows() -> str:
    reach = {"0.99": "~460", "0.999": "~4 600", "0.9995": "~9 200", "0.9999": "chưa chạm (còn 0.135)"}
    rows = []
    for d, _ in DECAYS:
        q, s = E3[f"decay={d}"][Q], E3[f"decay={d}"][S]
        rows.append(f'<tr{" class=pick" if d == "0.9995" else ""}><td><b>{d}</b></td><td>{reach[d]}</td><td class="num">{win(q)}</td>'
                    f'<td class="num">{win(s)}</td><td class="num">{num(q["train_total_falls_mean"])}</td>'
                    f'<td class="num">{num(s["train_total_falls_mean"])}</td></tr>')
    return "".join(rows)


# =============================================================================
# Công thức và code của phần môi trường, Q-learning
# =============================================================================

BLUE = r"\textcolor{#1f6fc9}"
Q_UPDATE = tex(r"Q(s,a) \leftarrow Q(s,a) + \alpha \Big[\, r + " + BLUE + r"{\gamma \max_{a'} Q(s',a')} - Q(s,a) \,\Big]", True)

ORANGE = r"\textcolor{#b84a10}"
S_UPDATE = tex(r"Q(s,a) \leftarrow Q(s,a) + \alpha \Big[\, r + " + ORANGE + r"{\gamma\, Q(s',a')} - Q(s,a) \,\Big]", True)
GREEDY = tex(r"\arg\max_a Q(s,a)")
TARGET = tex(r"r + \gamma \max_{a'} Q(s',a')")
EXAMPLE = tex(r"0 + 0.5\,(0 + 0.9 \times 0.8 - 0) = \mathbf{0.36}")

VECTORS = "".join(f"<tr><th>{name}</th><td>{formula}<br><span class='small muted'>{note}</span></td></tr>" for name, formula, note in (
    ("State", tex(r"\mathcal{S} = [\,0,\ 1,\ 2,\ \dots,\ 15\,], \quad s = 4 \cdot \text{row} + \text{col}"), "16 ô được đánh số như trong hình. Bản đồ 8×8: từ 0 đến 63."),
    ("Action", tex(r"\mathcal{A} = [\,0,\ 1,\ 2,\ 3\,] = [\,\leftarrow,\ \downarrow,\ \rightarrow,\ \uparrow\,]"), "Trái, xuống, phải, lên."),
    ("Reward", tex(r"r = 1 \ \text{ khi } s' = 15, \qquad r = 0 \ \text{ khi } s' \neq 15"), "Rơi hố cũng là 0, không bị trừ điểm."),
    ("Q-table", tex(r"Q(s,\cdot) = [\,Q(s,0),\ Q(s,1),\ Q(s,2),\ Q(s,3)\,]"), "Mỗi ô có một vector 4 số. Cả bảng là ma trận 16 × 4."),
))

USE_ENV = code_box("Cách gọi, giống trong src/run_lab2.py", [
    "from labs.lab2_single_agent_rl.src.common import make_frozenlake",
    "",
    'env = make_frozenlake("4x4", is_slippery=True)',
    "env.observation_space.n    # 16 trạng thái",
    "env.action_space.n         # 4 hành động",
], hit=("import make_frozenlake",))

# Trích từ Gymnasium 1.1.1. Chép tay vì các phiên bản sau có thể viết khác.
GYM_ENV = code_box("Thư viện: gymnasium/envs/toy_text/frozen_lake.py (rút gọn)", [
    "LEFT = 0",
    "DOWN = 1",
    "RIGHT = 2",
    "UP = 3",
    "",
    'terminated = bytes(new_letter) in b"GH"',
    'reward = float(new_letter == b"G")',
    "",
    "if is_slippery:",
    "    for b in [(a - 1) % 4, a, (a + 1) % 4]:",
    "        li.append(",
    "            (1.0 / 3.0, *update_probability_matrix(row, col, b))",
    "        )",
    "else:",
    "    li.append((1.0, *update_probability_matrix(row, col, a)))",
], hit=("terminated =", "reward =", "for b in"))
STEP_EXAMPLE = code_box("Chạy thử với seed = 0: đứng ở ô 0, chọn đi phải", [
    "next_state, reward, terminated, truncated, _ = env.step(2)",
    "# kết quả: 4, 0.0, False, False",
])

FORMULAS = "".join(f"<tr><td>{name}</td><td>{tex(formula)}</td><td class='small'>{note}</td></tr>" for name, formula, note in (
    ("Mục tiêu (Bellman tối ưu)", r"Q^*(s,a) = \mathbb{E}\big[\, r + \gamma \max_{a'} Q^*(s',a') \;\big|\; s,a \,\big]", "Giá trị đúng mà Q-table cần tiến tới"),
    ("TD target", r"y = \begin{cases} r & \text{nếu terminated} \\ r + \gamma \max_{a'} Q(s',a') & \text{nếu chưa} \end{cases}", "Ước lượng mới, sau khi đi một bước"),
    ("TD error", r"\delta = y - Q(s,a)", "Ước lượng cũ lệch bao nhiêu"),
    ("Chọn hành động (ε-greedy)", r"a = \begin{cases} \text{ngẫu nhiên} & \text{xác suất } \varepsilon \\ \arg\max_{a} Q(s,a) & \text{xác suất } 1-\varepsilon \end{cases}", "Dùng để đi và thu dữ liệu"),
    ("Giảm ε", r"\varepsilon \leftarrow \max(\varepsilon_{\min},\ \varepsilon \cdot \text{decay})", "Sau mỗi episode"),
    ("Chính sách học được", r"\pi(s) = \arg\max_{a} Q(s,a)", "Dùng khi đánh giá, không còn ngẫu nhiên"),
))


SLIDES = [
("Bài toán", f'''
<div class="body"><div><h1>Q-learning và SARSA trên FrozenLake</h1>
<p>Thực hành Chương 2: Single-Agent Reinforcement Learning</p>
<p class="muted">Giảng viên: PhD Nguyễn Thị Khánh Tiên<br>Nhóm Lab 2</p></div>
{board(LAKE_8X8, 8, Q_TABLES["lake8_slippery_Q-learning"], label="Chính sách Q-learning học được trên bản đồ 8x8 trơn")}</div>''',
'''Chào cô và các bạn. Nhóm trình bày Lab 2: hai thuật toán Q-learning và SARSA trên môi trường FrozenLake.
Hình bên phải là kết quả thật: chính sách mà Q-learning tự học được trên bản đồ 8x8 trơn. Mũi tên là hành động tốt nhất, ô càng đậm thì giá trị càng cao.
Nhóm đi theo đúng thứ tự đề: bài toán, Bài 1, Bài 2, rồi 5 câu hỏi phần C.''', "cover"),

("Bài toán", f'''
<h2>Đi từ START đến GOAL mà không rơi xuống hố</h2>
<div class="body" style="grid-template-columns:500px minmax(0,1fr);gap:56px"><figure>{lake_picture()}
<figcaption>Hình trong đề Lab 2. Nhân vật ở START (ô 0), hộp quà là GOAL (ô 15), hố ở ô 5, 7, 11, 12.</figcaption></figure>
<div class="stack" style="gap:22px"><table class="dense env">{VECTORS}</table>
<table class="dense"><tr><th>Ván kết thúc khi</th><th class="num">reward</th><th class="num">terminated</th><th class="num">truncated</th></tr>
<tr class="pick"><td><b>Tới GOAL</b></td><td class="num"><b>1</b></td><td class="num"><b>True</b></td><td class="num">False</td></tr>
<tr><td>Rơi hố</td><td class="num">0</td><td class="num"><b>True</b></td><td class="num">False</td></tr>
<tr><td>Hết 100 bước</td><td class="num">0</td><td class="num">False</td><td class="num"><b>True</b></td></tr></table>
<p><b>GOAL là terminated.</b> Rơi hố cũng là terminated, nên phải nhìn thêm reward mới biết thắng hay thua. Truncated chỉ là hết giờ.</p></div></div>''',
'''Hình này lấy từ đề Lab 2. Agent bắt đầu ở ô 0, cần tới hộp quà ở ô 15. Số ở góc mỗi ô là state.
State mà Gymnasium trả về là một số nguyên, ví dụ ô hàng 2 cột 1 là 4 × 2 + 1 = 9. Nếu cần viết thành vector one-hot thì đó là vector 16 chiều, chỉ có vị trí số 9 bằng 1.
Terminated nghĩa là ván kết thúc theo luật chơi: tới GOAL hoặc rơi hố. Truncated nghĩa là bị cắt ngang vì hết 100 bước, agent vẫn đang đứng trên băng.
Trường hợp hiếm: tới GOAL đúng ở bước thứ 100 thì cả hai cùng là True, và vẫn tính là thắng.
Phân biệt hai loại này quan trọng vì công thức cập nhật Q xử lý chúng khác nhau.'''),

("Bài toán", f'''
<h2>Khởi tạo môi trường: hàm make_frozenlake trong src/common.py</h2>
<div class="body c-code tight"><div class="stack">{code("common.py", ("import gymnasium as gym", "import gymnasium as gym"), ("def make_frozenlake", "    )"), hit=("import gymnasium", "is_slippery=is_slippery", "max_episode_steps="))}
{USE_ENV}</div>
<div class="stack"><table class="dense"><tr><th>Import từ file</th><th>Lấy gì</th></tr>
<tr><td>Thư viện <code>gymnasium</code></td><td>FrozenLake-v1</td></tr>
<tr><td><code>src/common.py</code></td><td>Tạo môi trường</td></tr>
<tr><td><code>src/exploration.py</code></td><td>ε-greedy, giảm ε</td></tr>
<tr><td><code>src/q_learning.py</code></td><td>Huấn luyện</td></tr>
<tr><td><code>src/evaluation.py</code></td><td>Đánh giá chính sách</td></tr></table>
<div><h3>is_slippery</h3><p>True: mặt băng trơn, có thể trượt.<br>False: luôn đi đúng hướng đã chọn.</p></div>
<div><h3>max_episode_steps</h3><p>Vượt giới hạn này thì <code>truncated = True</code>.</p></div></div></div>''',
'''FrozenLake có sẵn trong thư viện Gymnasium. Nhóm bọc lệnh gym.make trong hàm make_frozenlake để mọi thí nghiệm dùng chung một cách tạo môi trường.
Các file khác chỉ cần import hàm này từ src/common.py.
Giới hạn là 100 bước cho bản đồ 4x4 và 200 bước cho bản đồ 8x8.'''),

("Bài toán", f'''
<h2>Action, reward và mặt băng trượt: Gymnasium định nghĩa sẵn</h2>
<div class="body c-code"><div class="stack">{GYM_ENV}
{STEP_EXAMPLE}</div>
<div class="stack"><div><h3>Reward và terminated</h3><p>Ô mới là G thì reward = 1. Ô mới là G hoặc H thì <code>terminated = True</code>.</p></div>
<div><h3>Trượt: chọn đi phải (a = 2)</h3><table class="dense"><tr><th>Hướng đi thật</th><th class="num">Xác suất</th></tr>
<tr><td>(a − 1) % 4 = 1, xuống</td><td class="num">1/3</td></tr><tr class="pick"><td><b>a = 2, phải</b></td><td class="num"><b>1/3</b></td></tr><tr><td>(a + 1) % 4 = 3, lên</td><td class="num">1/3</td></tr></table></div>
<p>Không bao giờ trượt ngược lại phía sau. Đụng tường thì đứng yên.</p>
<p><b>Ví dụ bên trái:</b> chọn đi phải nhưng trượt xuống ô 4.</p></div></div>''',
'''Phần này là code của thư viện Gymnasium, nhóm không viết lại, chỉ trích ra để giải thích.
Bốn hành động được đánh số 0 đến 3 theo vòng tròn, nên a trừ 1 và a cộng 1 chính là hai hướng vuông góc.
Với bản đồ trơn, ba hướng có xác suất bằng nhau, mỗi hướng 1/3. Với bản đồ không trơn, xác suất đi đúng hướng là 1.
Ví dụ bên dưới là kết quả chạy thật: chọn đi phải từ ô 0 nhưng agent trượt xuống ô 4.'''),

("Bài 1", f'''
<h2>Q-learning là thuật toán loại gì?</h2>
<p class="answer">Q-learning tự học bảng Q(s, a): ở ô s đi hướng a thì về lâu dài được bao nhiêu điểm. Có bảng rồi, chỉ cần chọn hướng điểm cao nhất.</p>
<table><tr><th style="width:27%">Loại</th><th style="width:37%">Nghĩa là gì?</th><th>Trong lab này</th></tr>
<tr><td><b>Model-free</b></td><td>Không cần biết trước luật của môi trường</td><td>Agent không biết xác suất trượt là 1/3, chỉ học từ các bước đã đi</td></tr>
<tr><td><b>Value-based</b></td><td>Học giá trị trước, suy ra chính sách sau</td><td>Chính sách là {GREEDY}</td></tr>
<tr><td><b>Tabular</b></td><td>Lưu giá trị trong bảng, không dùng mạng nơ-ron</td><td>Ma trận 16 × 4, tức là 64 số</td></tr>
<tr><td><b>Temporal Difference</b></td><td>Học ngay sau mỗi bước, dùng ước lượng của ô sau để sửa ô trước</td><td>Không cần đợi hết ván mới cập nhật</td></tr>
<tr><td class="q">Off-policy</td><td>Đi theo một chính sách, học về một chính sách khác</td><td>Đi bằng ε-greedy, học chính sách greedy (nhờ max)</td></tr></table>''',
'''Tên đầy đủ trong đề là Off-policy TD Control. Slide này giải thích từng chữ.
Model-free: khác với Value Iteration ở Lab 1, vốn cần biết trước xác suất chuyển trạng thái.
Temporal Difference: khác với Monte Carlo, vốn phải đợi hết ván mới biết tổng điểm.
Off-policy là điểm khác chính so với SARSA. Nhóm sẽ quay lại ở Câu 1 và Câu 2.'''),

("Bài 1", f'''
<h2>Toàn bộ công thức của Q-learning</h2>
<p class="formula">{Q_UPDATE}</p>
<table class="dense math" style="margin-top:16px">{FORMULAS}</table>
<p class="small" style="margin-top:18px"><b>α</b> = 0.1: tốc độ học. <b>γ</b> = 0.99: mức coi trọng tương lai. <b>ε</b>: xác suất đi ngẫu nhiên. <b>s′</b>: ô tiếp theo. <b>a′</b>: hành động có thể chọn ở s′.</p>''',
'''Công thức trên cùng là công thức cập nhật chính. Các dòng dưới tách nó ra từng phần.
Đọc theo thứ tự: chọn hành động, đi một bước, tính TD target, tính TD error, rồi kéo Q cũ về phía target một đoạn α.
Phần tô xanh có max: đây là chỗ làm Q-learning trở thành off-policy.
Khi terminated thì không còn tương lai nên target chỉ là r. Khi truncated thì vẫn cộng phần tương lai.
Các slide sau đi vào từng bước, kèm code.'''),

("Bài 1", f'''
<h2>Bước 1, khởi tạo: Q-table toàn số 0 và ε = 1.0</h2>
<div class="body c-code"><div class="stack">{code("q_learning.py", ("n_states = env", "alpha = config.alpha"), hit=("np.zeros((n_states", "epsilon = config"))}
{code("exploration.py", ("def decay_epsilon", "return max(epsilon_min"), hit=("return max",))}</div>
<div class="stack"><p>Q-table có 16 hàng (ô) và 4 cột (hành động). Mỗi số trả lời: <b>đứng ở ô này, đi hướng này thì tốt đến đâu?</b></p>
<table class="dense"><tr><th>Siêu tham số</th><th class="num">Giá trị</th></tr>
<tr><td>Số episode</td><td class="num">20 000</td></tr><tr><td>Learning rate α</td><td class="num">0.1</td></tr>
<tr><td>Discount factor γ</td><td class="num">0.99</td></tr><tr><td>ε ban đầu, nhỏ nhất</td><td class="num">1.0, 0.01</td></tr>
<tr><td>ε decay mỗi episode</td><td class="num">0.9995</td></tr><tr><td>Số seed</td><td class="num">5</td></tr></table></div></div>''',
'''Đề yêu cầu Q-table toàn số 0, ε bắt đầu bằng 1 và giảm dần sau mỗi episode. Đây là đúng ba dòng code đó.
Sau mỗi episode, ε nhân với 0.9995. Nó chạm mức nhỏ nhất 0.01 sau khoảng 9 200 episode, tức gần nửa quá trình train.
Mỗi thí nghiệm chạy 5 seed để kết quả không phụ thuộc may rủi.'''),

("Bài 1", f'''
<h2>Chính sách ε-greedy: lúc đầu thử, về sau tận dụng</h2>
<div class="body c-code tight">{code("exploration.py", ("def greedy_action", "return int(rng.choice"), ("def epsilon_greedy_action", "return greedy_action"), hit=("rng.random() < epsilon", "best_actions = "))}
<div class="stack"><div><h3>Với xác suất ε</h3><p>Đi ngẫu nhiên để khám phá.</p></div>
<div><h3>Với xác suất 1 − ε</h3><p>Đi hướng có Q lớn nhất để khai thác điều đã học.</p></div>
<div><h3>Chi tiết dễ sai</h3><p>Ban đầu mọi Q đều bằng 0. Nếu dùng thẳng <code>np.argmax</code>, agent luôn chọn hành động số 0, tức là đi trái. Vì vậy khi bằng điểm, nhóm chọn ngẫu nhiên.</p></div></div></div>''',
'''Hàm epsilon_greedy_action dùng chung cho cả hai thuật toán, nên so sánh là công bằng.
Điểm đáng chú ý là cách xử lý khi các giá trị bằng nhau. np.argmax luôn trả về vị trí đầu tiên, agent sẽ thiên về đi trái một cách vô lý.'''),

("Bài 1", f'''
<h2>Bước 2, huấn luyện: năm việc trong mỗi episode</h2>
<div class="body c-code">{code("q_learning.py", ("for episode in range", "if terminated or truncated"), ("epsilon = decay_epsilon(", "epsilon = decay_epsilon("), hit=("env.reset()", "epsilon_greedy_action(", "env.step(", "q_learning_update(", "if terminated or"), skip=("episode_rewards[", "episode_lengths[", "episode_fell["))}
<ol class="steps"><li>Reset môi trường</li><li>Chọn hành động theo ε-greedy</li><li>Nhận trạng thái mới s′ và reward r</li><li>Cập nhật Q-table</li><li>Lặp đến khi kết thúc episode</li></ol></div>
''',
'''Năm dòng được tô vàng ứng đúng với năm bước trong đề.
Agent học ngay sau từng bước đi, không cần đợi hết ván. Đó là đặc điểm của Temporal Difference.
Hết episode thì giảm ε một lần. Phần ghi log được rút gọn bằng dấu ba chấm.'''),

("Bài 1", f'''
<h2>Cập nhật Q-table: kéo giá trị cũ về phía TD target</h2>
<p class="formula">{Q_UPDATE}</p>
<div class="body c-code roomy" style="margin-top:28px">{code("q_learning.py", ("    if terminated:", "q_table[state, action] += alpha"), hit=("np.max(q_table",))}
<div class="stack"><div><h3>Ví dụ một lần cập nhật</h3><p>Q cũ = 0, r = 0, α = 0.5, γ = 0.9, và Q lớn nhất ở s′ = 0.8.</p><p>{EXAMPLE}</p></div>
<div><h3>Khi ván kết thúc</h3><p>Không còn tương lai nên target chỉ là r. Nếu chỉ hết giờ (<code>truncated</code>) thì vẫn cộng phần tương lai.</p></div></div></div>''',
'''TD target gồm phần thưởng vừa nhận cộng với giá trị ước lượng của ô tiếp theo. α quyết định kéo về phía target bao nhiêu.
Phần tô xanh là điểm mấu chốt của Q-learning: lấy max, tức là giả định bước sau đi tốt nhất.
Ví dụ 0.36 cũng chính là một unit test trong code của nhóm.'''),

("Bài 1", f'''
<h2>Kết quả 1: agent học được đường đi tối ưu</h2>
<div class="body c2" style="gap:72px"><figure><div style="width:500px">{board(LAKE_4X4, 4, Q_TABLES["lake4_dry_Q-learning"], paths=[{"states": SUMMARY["exp1"]["greedy_path_not_slippery"], "color": S_COLOR, "opacity": .55}], label="Chính sách trên bản đồ không trơn, đường đi 6 bước")}</div>
<figcaption><b>Không trơn:</b> thắng {pc(DRY[Q]["final_greedy_win_rate_mean"])}, đi đúng 6 bước. Đây là đường ngắn nhất có thể.</figcaption></figure>
<figure><div style="width:500px">{board(LAKE_4X4, 4, Q_TABLES["lake4_slippery_Q-learning"], label="Chính sách trên bản đồ trơn")}</div>
<figcaption><b>Trơn:</b> thắng {win(SLIP[Q])} (1000 ván thử mỗi seed). Tính chính xác là 74.0%, bằng đúng chính sách tối ưu với γ = 0.99.</figcaption></figure></div>''',
'''Bên trái, đường màu cam là đường agent đi: 6 bước, không thể ngắn hơn.
Bên phải, mặt băng trơn. Ở ô đầu tiên agent chọn đi trái, tức là đi vào tường. Nghe lạ nhưng hợp lý: khi đó nó chỉ có thể đứng yên hoặc trượt xuống, không bao giờ trượt về phía hố.
Vì sao không đạt 100%? Vì trơn trượt và giới hạn 100 bước. Nếu bỏ giới hạn bước, cùng chính sách này thắng khoảng 82%.'''),

("Bài 1", f'''
<h2>Kết quả 2: Q-table hội tụ về giá trị tối ưu V*</h2>
<div class="body c-fig"><figure>{line_chart([curve("slip|Q-learning|0.9995", "Trơn", Q_COLOR, error=True, label_dy=-16), curve("dry|Q-learning|0.9995", "Không trơn", "#0b2f61", error=True, label_dy=2)], x_max=20000, y_range=(0, .4), y_ticks=[0, .1, .2, .3, .4], y_format=lambda v: f"{v:.1f}", label="Sai số so với V* giảm về gần 0")}
<figcaption>Sai số trung bình giữa max Q(s, a) và V*(s). Trung bình 5 seed, dải mờ là ± 1 độ lệch chuẩn.</figcaption></figure>
<div class="stack"><p>V* là đáp án chính xác, tính bằng Value Iteration như ở Lab 1. Q-learning không được xem đáp án này.</p>
<table><tr><th>Bản đồ 4×4</th><th class="num">Sai số cuối</th></tr><tr><td>Không trơn</td><td class="num"><b>{DRY[Q]["final_value_error_mean"]:.3f}</b></td></tr><tr><td>Trơn</td><td class="num"><b>{SLIP[Q]["final_value_error_mean"]:.3f}</b></td></tr></table>
<p>Ở bản đồ trơn, sai số không về hẳn 0 vì α = 0.1 giữ cố định: mỗi mẫu ngẫu nhiên vẫn làm Q dao động một chút.</p></div></div>''',
'''Muốn biết Q-table đã hội tụ đúng chưa, nhóm so với đáp án chính xác V* tính bằng Value Iteration.
Không trơn: sai số gần như bằng 0 sau khoảng 2 000 episode. Trơn: ổn định quanh 0.02 sau khoảng 3 000 episode.
Muốn về đúng 0 trong môi trường ngẫu nhiên thì phải giảm dần α.'''),

("Bài 1", f'''
<h2>Kết quả 3: tỉ lệ thắng tăng dần theo số episode</h2>
<div class="body c-fig"><figure>{line_chart([curve("dry|Q-learning|0.9995", "Không trơn", "#0b2f61"), curve("slip|Q-learning|0.9995", "Trơn", Q_COLOR)], x_max=20000, y_range=(0, 1), y_ticks=[0, .25, .5, .75, 1], y_format=percent, label="Tỉ lệ thắng lúc train của Q-learning")}
<figcaption>Tỉ lệ thắng lúc train, trung bình trượt 500 episode, 5 seed.</figcaption></figure>
<div class="stack"><p>Đường học đi lên khi ε giảm, rồi nằm ngang từ khoảng episode 9 000, lúc ε chạm mức nhỏ nhất.</p>
<table><tr><th>1000 episode cuối</th><th class="num">Tỉ lệ thắng</th></tr><tr><td>Không trơn</td><td class="num"><b>{pc(DRY[Q]["train_success_last_1000"])}</b></td></tr><tr><td>Trơn</td><td class="num"><b>{pc(SLIP[Q]["train_success_last_1000"])}</b></td></tr></table>
<p>Lúc train thấp hơn lúc đánh giá ({pc(SLIP[Q]["final_greedy_win_rate_mean"])}) vì agent vẫn đi ngẫu nhiên 1% số bước và Q còn dao động.</p></div></div>''',
'''Đây là yêu cầu thứ ba của đề. Đường học tăng đều rồi ổn định.
Cần phân biệt hai con số: tỉ lệ thắng lúc train, khi agent vẫn còn đi ngẫu nhiên, và tỉ lệ thắng khi đánh giá, lúc tắt khám phá.'''),

("Bài 2", f'''
<h2>Cài đặt SARSA: chọn a′ trước, rồi mới cập nhật</h2>
<p class="formula" style="padding:12px 28px;margin-bottom:22px">{S_UPDATE}</p>
<div class="body c-code tight snug"><div class="stack">{code("sarsa.py", ("td_target = reward + gamma", "gamma * q_table[next_state, next_action]"), ("state, _ = env.reset()", "if terminated or truncated"), hit=("q_table[next_state, next_action]", "action = epsilon_greedy_action(q_table, state,", "next_action = epsilon", "state, action = next_state"), skip=("episode_rewards[", "episode_lengths[", "episode_fell["))}</div>
<div class="stack"><p>Tên SARSA là năm thứ nó dùng: <b>s, a, r, s′, a′</b>.</p>
<h3 style="margin:0">Ba chỗ khác Q-learning</h3><ol class="steps"><li>Target dùng Q(s′, a′) của hành động thật, không dùng max</li><li>Chọn hành động đầu tiên ngay sau reset</li><li>a′ vừa chọn chính là hành động của bước sau: a ← a′</li></ol></div></div>''',
'''Công thức SARSA chỉ khác Q-learning ở phần tô cam: dùng Q(s′, a′) của hành động a′ thật sự sẽ đi, không lấy max. Khi terminated thì target chỉ là r.
Code SARSA có cấu trúc giống hệt Q-learning, chỉ khác ba chỗ tô vàng.
Lỗi hay gặp nhất: chọn lại hành động mới ở đầu vòng lặp. Khi đó hành động dùng để cập nhật khác hành động thực hiện, và thuật toán không còn là SARSA nữa.'''),

("Bài 2", f'''
<h2>Learning curve của hai thuật toán gần như trùng nhau</h2>
<div class="body c2"><figure><h3>is_slippery = False</h3>{win_chart("dry", (Q, S), width=760, height=470, label="Learning curve hai thuật toán, không trơn")}</figure>
<figure><h3>is_slippery = True</h3>{win_chart("slip", (Q, S), width=760, height=470, label="Learning curve hai thuật toán, trơn")}</figure></div>
<p>Tỉ lệ thắng lúc train, trung bình trượt 500 episode, 5 seed. Khi mặt băng trơn, cả hai chỉ còn khoảng 68% thay vì 99%.</p>''',
'''Đề yêu cầu vẽ hai thuật toán trên cùng một biểu đồ. Bên trái là không trơn, bên phải là trơn.
Hai đường gần như chồng lên nhau. Có hai lý do. Thứ nhất, rơi hố không bị phạt nên SARSA không có động lực mạnh để né. Thứ hai, ε giảm tới 0.01 nên hành động thật của SARSA gần như luôn là hành động tốt nhất.'''),

("Bài 2", f'''
<h2>Khi is_slippery=True: kết quả cuối như nhau, Q-learning hội tụ nhanh hơn</h2>
<div class="body c-fig"><figure>{error_chart("slip", (Q, S), .4, [0, .1, .2, .3, .4], label="Sai số so với V* của hai thuật toán khi trơn")}
<figcaption>Sai số so với V* trên bản đồ 4×4 trơn, 5 seed.</figcaption></figure>
<div class="stack"><table class="dense"><tr><th></th><th class="num">{QT}</th><th class="num">{ST}</th></tr>
<tr><td>Thắng khi đánh giá</td><td class="num">{pc(SLIP[Q]["final_greedy_win_rate_mean"])}</td><td class="num">{pc(SLIP[S]["final_greedy_win_rate_mean"])}</td></tr>
<tr><td>Thắng lúc train</td><td class="num">{pc(SLIP[Q]["train_success_last_1000"])}</td><td class="num">{pc(SLIP[S]["train_success_last_1000"])}</td></tr>
<tr><td>Số lần rơi hố</td><td class="num">{num(SLIP[Q]["train_total_falls_mean"])}</td><td class="num">{num(SLIP[S]["train_total_falls_mean"])}</td></tr>
<tr><td>Sai số so với V*</td><td class="num">{SLIP[Q]["final_value_error_mean"]:.3f}</td><td class="num">{SLIP[S]["final_value_error_mean"]:.3f}</td></tr></table>
<p>{QT} ổn định sau khoảng 3 000 episode, {ST} cần khoảng 14 000.</p>
<p>Target dùng max lan truyền giá trị tốt ngay. Target của SARSA còn lẫn các bước đi ngẫu nhiên khi ε lớn.</p></div></div>''',
'''Chính sách cuối của hai thuật toán có cùng tỉ lệ thắng. Chênh lệch 0.1 điểm phần trăm chỉ là nhiễu, không phải khác biệt thật.
Khác biệt thật nằm ở tốc độ hội tụ của Q-table: Q-learning khoảng 3 000 episode, SARSA khoảng 14 000.'''),

("Bài 2", f'''
<h2>Thay đổi ε decay: quá nhanh thì dễ kẹt, quá chậm thì mãi đi ngẫu nhiên</h2>
<div class="body c2"><figure><h3 class="q">Q-learning</h3>{decay_chart(Q)}</figure><figure><h3 class="s">SARSA</h3>{decay_chart(S)}</figure></div>
<p>Tỉ lệ thắng lúc train trên 4×4 trơn, trung bình 5 seed. Màu càng đậm thì ε giảm càng chậm.</p>''',
'''Nhóm thử bốn mức decay: 0.99, 0.999, 0.9995 và 0.9999. Mỗi mức chạy 5 seed.
0.99: ε xuống đáy chỉ sau 460 episode, lúc Q-table gần như trống. Đường học lên chậm vì có seed bị kẹt rất lâu.
0.999 học nhanh nhất. 0.9999 giảm quá chậm: hết 20 000 episode mà ε vẫn còn 0.135, nên tỉ lệ thắng lúc train chỉ khoảng 30%.'''),

("Bài 2", f'''
<h2>ε decay = 0.9995 ổn định nhất cho cả hai thuật toán</h2>
<table><tr><th>ε decay</th><th>ε chạm 0.01 sau (episode)</th><th class="num">{QT}: thắng</th><th class="num">{ST}: thắng</th><th class="num">{QT}: rơi hố</th><th class="num">{ST}: rơi hố</th></tr>{decay_rows()}</table>
<div class="body c2" style="margin-top:34px"><p><b>0.9999 cho thấy rõ off-policy và on-policy.</b> Cùng đi ngẫu nhiên nhiều, {QT} vẫn học ra chính sách tối ưu, còn {ST} kém hơn và dao động mạnh giữa các seed.</p>
<p><b>0.999 ít rơi hố nhất</b>, nhưng với {ST} có một seed chỉ thắng 53.4%. Vì vậy nhóm chọn 0.9995.</p></div>
<p class="small muted">Thắng: chính sách greedy sau khi train, 1000 ván mỗi seed, trung bình ± độ lệch chuẩn qua 5 seed. Rơi hố: tổng số lần trong 20 000 episode.</p>''',
'''Bảng này đo chính sách cuối cùng, khi đã tắt khám phá.
Dòng cuối là bằng chứng hay nhất của bài: với ε còn lớn, Q-learning vẫn đạt mức tối ưu 75.2%, còn SARSA chỉ 68.6% và dao động tới 10.5 điểm.
Lý do: SARSA học giá trị của chính chính sách đang đi ngẫu nhiên đó.'''),

("Bài 2", f'''
<h2>Vì sao SARSA an toàn hơn? Nhìn rõ nhất trên CliffWalking</h2>
<figure>{board(CLIFF_CELLS, 12, paths=[{"states": PATHS["greedy_path_Q-learning"], "color": Q_COLOR}, {"states": PATHS["greedy_path_SARSA"], "color": S_COLOR, "offset": -12}], label="Q-learning đi sát vực, SARSA đi vòng phía trên")}</figure>
<div class="body c2" style="margin-top:28px"><p>{QT} đi <b>13 bước, sát mép vực</b>. Đường ngắn nhất, nhưng một bước ngẫu nhiên là rơi.</p>
<p>{ST} đi <b>17 bước, vòng xa vực</b>. Dài hơn, nhưng bước ngẫu nhiên ít khi gây hậu quả.</p></div>
<p class="small muted">Mỗi bước −1 điểm, rơi vực −100 điểm và quay về START. ε = 0.1 cố định, α = 0.5, 500 episode. Đường đi của seed 0.</p>''',
'''FrozenLake không phạt khi rơi hố nên khó thấy khác biệt. Vì vậy nhóm làm thêm trên CliffWalking, môi trường kinh điển có phạt nặng khi rơi.
Q-learning dùng max nên nghĩ rằng bước sau luôn đi đúng. Nó không thấy rủi ro khi đi sát vực.
SARSA học từ hành động thật, kể cả bước ngẫu nhiên. Nó từng rơi từ các ô sát vực, nên các ô đó bị điểm thấp và nó tránh ra xa.'''),

("Bài 2", f'''
<h2>Trong lúc học, SARSA rơi vực ít hơn 3.4 lần</h2>
<div class="body c-fig"><figure>{line_chart([curve("cliff|Q-learning|1", Q, Q_COLOR, band=False, label_dy=8), curve("cliff|SARSA|1", S, S_COLOR, band=False, label_dy=-8)], x_max=500, y_range=(-100, 0), y_ticks=[-100, -75, -50, -25, 0], y_format=lambda v: f"{v:.0f}".replace("-", "−"), label="Tổng reward mỗi episode trên CliffWalking")}
<figcaption>Tổng reward mỗi episode, trung bình trượt 10, 5 seed. Trục dọc cắt ở −100 như hình trong đề.</figcaption></figure>
<div class="stack"><table class="dense"><tr><th></th><th class="num">{QT}</th><th class="num">{ST}</th></tr>
<tr><td>Số lần rơi vực</td><td class="num"><b>{E4[Q]["train_total_falls_mean"]:.0f}</b></td><td class="num"><b>{E4[S]["train_total_falls_mean"]:.0f}</b></td></tr>
<tr><td>Reward TB 100 ván cuối</td><td class="num"><b>{minus(E4[Q]["train_mean_reward_last_100"])}</b></td><td class="num"><b>{minus(E4[S]["train_mean_reward_last_100"])}</b></td></tr></table>
<p>Cùng kiểu với hình ví dụ trong đề: đường SARSA nằm trên đường Q-learning.</p>
<p><b>Lưu ý:</b> "an toàn" là khi vẫn còn khám phá. Tắt khám phá thì đường 13 bước của Q-learning lại tốt hơn.</p></div></div>''',
'''Đây là bằng chứng bằng số. Trung bình mỗi seed, Q-learning rơi vực 174 lần, SARSA 51 lần.
Nói thêm cho trung thực: 1 trong 5 seed của SARSA có chính sách greedy cuối cùng bị đi vòng, không tới đích, do α = 0.5 khá lớn. Nhóm giữ nguyên kết quả này và dùng nó ở Câu 5.'''),

("Câu 1", f'''
<h2>Câu 1. Nguyên lý hoạt động của Q-learning</h2>
<p class="answer">Q-learning học bảng Q(s, a): tổng phần thưởng kỳ vọng nếu ở s, làm a, rồi từ đó luôn đi tốt nhất.</p>
<div class="body c2"><ol class="steps"><li>Đứng ở s, chọn a theo ε-greedy</li><li>Đi một bước, nhận r và s′</li><li>Tính TD target: {TARGET}</li><li>Kéo Q(s, a) về phía target một đoạn α</li><li>Lặp lại đến khi Q ổn định, rồi chọn hướng có Q lớn nhất</li></ol>
<div class="stack"><div><h3>Temporal Difference</h3><p>Học ngay sau mỗi bước, dùng ước lượng của ô sau để sửa ước lượng của ô trước (bootstrapping).</p></div>
<div><h3>Model-free</h3><p>Không cần biết trước xác suất trượt. Agent tự học từ trải nghiệm.</p></div>
<div><h3>Bằng chứng</h3><p>Sai số so với V* còn {DRY[Q]["final_value_error_mean"]:.3f} (không trơn) và {SLIP[Q]["final_value_error_mean"]:.3f} (trơn).</p></div></div></div>''',
'''Đọc định nghĩa trước, rồi đi qua năm bước.
Có thể ví như hỏi đường: tới ngã tư tiếp theo mới biết đoạn vừa đi tốt hay không, rồi sửa lại đánh giá của ngã tư trước. Giá trị từ đích lan ngược dần về điểm xuất phát.'''),

("Câu 1", f'''
<h2>Vì sao Q-learning là off-policy? Vì có hai chính sách khác nhau</h2>
<div class="body c2"><div><h3>Chính sách hành động (behavior)</h3><p>ε-greedy: thỉnh thoảng đi ngẫu nhiên. Dùng để đi và thu dữ liệu.</p></div>
<div><h3>Chính sách đang học (target)</h3><p>Greedy: luôn chọn max. Nằm trong công thức cập nhật.</p></div></div>
<div class="roomy" style="margin:0 0 34px">{code("q_learning.py", ("action = epsilon_greedy_action(", "action = epsilon_greedy_action("), ("td_target = reward + gamma * np.max", "td_target = reward + gamma * np.max"), hit=("np.max(",))}</div>
<table><tr><th>Bằng chứng: decay = 0.9999, ε cuối vẫn còn 0.135</th><th class="num">{QT}</th><th class="num">{ST}</th></tr>
<tr><td>Thắng lúc train, khi còn đi ngẫu nhiên</td><td class="num">{pc(E3["decay=0.9999"][Q]["train_success_last_1000"])}</td><td class="num">{pc(E3["decay=0.9999"][S]["train_success_last_1000"])}</td></tr>
<tr><td>Thắng của chính sách greedy học được</td><td class="num"><b>{pc(E3["decay=0.9999"][Q]["final_greedy_win_rate_mean"])}</b></td><td class="num">{pc(E3["decay=0.9999"][S]["final_greedy_win_rate_mean"])}</td></tr></table>''',
'''Off-policy nghĩa là học về một chính sách trong khi hành động theo chính sách khác.
Công thức dùng max bất kể bước sau agent có thật sự đi hướng đó hay không.
Bảng dưới là bằng chứng: Q-learning đi rất ngẫu nhiên, chỉ thắng 31% lúc train, nhưng chính sách nó học được vẫn tối ưu.
Nhờ off-policy, Q-learning học được từ dữ liệu cũ. Đó là nền tảng của replay buffer trong Deep Q-Learning ở Chương 5.'''),

("Câu 2", f'''
<h2>Câu 2. Hai công thức chỉ khác nhau một số hạng</h2>
<div class="stack"><p class="formula"><span class="q">Q-learning</span>{Q_UPDATE}</p>
<p class="formula"><span class="s">SARSA</span>{S_UPDATE}</p>
<table><tr><th></th><th>{QT}</th><th>{ST}</th></tr>
<tr><td>Bước sau dùng</td><td>Hành động tốt nhất giả định</td><td>Hành động a′ thật sự sẽ đi</td></tr>
<tr><td>Loại</td><td>Off-policy</td><td>On-policy</td></tr>
<tr><td>Học giá trị của</td><td>Chính sách tối ưu</td><td>Chính sách ε-greedy đang dùng</td></tr></table></div>''',
'''Chỉ vào hai phần tô màu xanh và cam: một bên có max, một bên không.
Q-learning hỏi: từ ô sau, đi tốt nhất thì được bao nhiêu? SARSA hỏi: từ ô sau, với cách tôi đang đi thật thì được bao nhiêu?
Khi ε tiến về 0, hai câu hỏi này trở thành một.'''),

("Câu 2", f'''
<h2>Ảnh hưởng: Q-learning lạc quan, SARSA thực tế</h2>
<div class="body c2" style="gap:72px"><div class="stack"><h3 class="q">Q-learning đánh giá như thể không bao giờ lỡ bước</h3>
<ul><li>Tìm ra đường ngắn nhất: 13 bước, sát vực</li><li>Lan truyền giá trị nhanh: khoảng 3 000 episode</li><li>Kết quả cuối ít phụ thuộc vào ε</li><li>Bỏ qua cái giá của khám phá: rơi vực 174 lần mỗi seed</li></ul></div>
<div class="stack"><h3 class="s">SARSA tính luôn cả những bước đi ngẫu nhiên</h3>
<ul><li>Chọn đường an toàn hơn: 17 bước, xa vực</li><li>Rơi vực chỉ 51 lần, reward lúc học cao hơn</li><li>Hội tụ chậm hơn: khoảng 14 000 episode</li><li>Phụ thuộc vào ε: decay 0.9999 thì thắng 68.6%, so với 75.2%</li></ul></div></div>
<p class="answer" style="margin:20px 0 0">Cần chính sách tối ưu cuối cùng thì chọn Q-learning. Cần ít sai lầm ngay trong lúc học thì chọn SARSA.</p>''',
'''Mỗi ý đều có số từ thí nghiệm của nhóm. Đường đi và số lần rơi lấy từ CliffWalking, tốc độ hội tụ và ảnh hưởng của ε lấy từ FrozenLake 4x4 trơn.
Chốt lại bằng câu cuối: không có thuật toán nào luôn tốt hơn, tùy mục tiêu.'''),

("Câu 3", f'''
<h2>Câu 3. ε-greedy cân bằng khám phá và khai thác</h2>
<p class="answer">Không khám phá thì không tìm ra đường tốt. Không khai thác thì biết đường tốt mà không đi.</p>
<table><tr><th style="width:34%">ε-greedy xuất hiện ở đâu?</th><th>{QT}</th><th>{ST}</th></tr>
<tr><td>Khi chọn hành động để đi</td><td>Có</td><td>Có</td></tr>
<tr><td>Trong TD target</td><td>Không, target dùng max</td><td>Có, a′ được chọn bằng ε-greedy</td></tr>
<tr><td>Vì vậy ε quyết định</td><td>Dữ liệu nào được thu thập</td><td>Dữ liệu được thu thập, <b>và cả giá trị đang học</b></td></tr></table>
<p style="margin-top:36px">Cách nhóm làm: bắt đầu ε = 1.0, nhân 0.9995 sau mỗi episode, và giữ lại mức nhỏ nhất 0.01.</p>''',
'''Vai trò của ε-greedy giống nhau ở khâu hành động, nhưng khác nhau ở khâu học.
Với Q-learning, ε chỉ ảnh hưởng tới dữ liệu gặp được. Với SARSA, ε đi thẳng vào công thức, nên đổi ε là đổi luôn thứ mà SARSA học.'''),

("Câu 3", f'''
<h2>ε quá lớn thì không tận dụng được, ε quá nhỏ thì dễ kẹt</h2>
<div class="body c2" style="gap:72px"><div class="stack"><h3>ε quá lớn, hoặc giảm quá chậm (0.9999)</h3>
<ul><li>Agent gần như đi ngẫu nhiên: thắng lúc train chỉ {pc(E3["decay=0.9999"][Q]["train_success_last_1000"])} và {pc(E3["decay=0.9999"][S]["train_success_last_1000"])}</li><li>Rơi hố hơn gấp đôi: khoảng 17 000 lần, so với khoảng 8 000</li><li>SARSA học ra chính sách kém: {win(E3["decay=0.9999"][S])}</li></ul></div>
<div class="stack"><h3>ε quá nhỏ, hoặc giảm quá nhanh (0.99)</h3>
<ul><li>Chốt sớm vào đường đầu tiên tìm được, có thể là đường kém</li><li>Nhiều cặp (s, a) không được thử nên Q không chính xác</li><li>Phụ thuộc may rủi: Q-learning {win(E3["decay=0.99"][Q])}, seed kém nhất 67.6%</li></ul></div></div>
<p style="margin-top:14px"><b>Trường hợp cực đoan ε = 0:</b> agent chỉ đi theo Q hiện có. Sau khi tìm được một đường tới đích, nó hầu như không còn thử đường khác.</p>''',
'''Hai cột ứng đúng với hai gạch đầu dòng của đề.
Số liệu lấy từ thí nghiệm thay đổi ε decay ở Bài 2, trên bản đồ 4x4 trơn.
Có thể mở demo, đặt ε decay = 0.9 rồi train SARSA 3 000 episode để cả lớp thấy agent bị kẹt.'''),

("Câu 4", f'''
<h2>Câu 4. Môi trường rủi ro cao: SARSA học an toàn hơn</h2>
<div class="body c-side" style="grid-template-columns:minmax(0,1.15fr) minmax(0,1fr)"><div class="stack"><div><h3>Vì sao?</h3>
<p>{ST} cập nhật bằng hành động thật. Đứng cạnh chỗ nguy hiểm, thỉnh thoảng a′ là bước ngẫu nhiên rơi xuống. Q ở đó bị kéo thấp, nên agent học cách tránh xa.</p>
<p>{QT} dùng max, luôn giả định bước sau đi đúng. Nó không thấy rủi ro do chính việc khám phá gây ra.</p></div>
<div><h3>Khi nào khác biệt biến mất?</h3><ul><li>ε tiến về 0: hai thuật toán học ra cùng chính sách</li><li>Rơi không bị phạt, như FrozenLake: khác biệt rất nhỏ</li></ul></div></div>
<div class="stack"><figure>{board(CLIFF_CELLS, 12, paths=[{"states": PATHS["greedy_path_Q-learning"], "color": Q_COLOR}, {"states": PATHS["greedy_path_SARSA"], "color": S_COLOR, "offset": -12}], label="Hai đường đi trên CliffWalking")}</figure>
<table class="dense"><tr><th>CliffWalking, ε = 0.1</th><th class="num">{QT}</th><th class="num">{ST}</th></tr><tr><td>Đường đi</td><td class="num">13 bước</td><td class="num">17 bước</td></tr><tr><td>Số lần rơi vực</td><td class="num">{E4[Q]["train_total_falls_mean"]:.0f}</td><td class="num"><b>{E4[S]["train_total_falls_mean"]:.0f}</b></td></tr><tr><td>Reward lúc học</td><td class="num">{minus(E4[Q]["train_mean_reward_last_100"])}</td><td class="num"><b>{minus(E4[S]["train_mean_reward_last_100"])}</b></td></tr></table></div></div>''',
'''Trả lời thẳng: SARSA an toàn hơn, với điều kiện agent vẫn còn khám phá.
Ví dụ thực tế: robot học đi trong nhà máy. Mỗi lần ngã đều tốn tiền, nên cách học của SARSA rất có giá trị.
Nếu cô hỏi vì sao trên FrozenLake không thấy khác biệt: vì rơi hố chỉ được 0 điểm chứ không bị trừ, và ε cuối cùng rất nhỏ.'''),

("Câu 5", f'''
<h2>Câu 5. Reward dao động mạnh hoặc không tăng: ba nguyên nhân</h2>
<table class="dense"><tr><th style="width:23%">Nguyên nhân</th><th style="width:37%">Dấu hiệu nhóm đã gặp</th><th>Cách khắc phục</th></tr>
<tr><td><b>1. Khám phá không hợp lý</b></td><td>Decay 0.9999: thắng lúc train chỉ khoảng 30%. Decay 0.99: đường học lên rất chậm, các seed khác nhau nhiều.</td><td>Bắt đầu ε = 1.0 rồi giảm dần. Ở lab này, ε chạm đáy gần nửa quá trình train là ổn định nhất. Khi đánh giá thì đặt ε = 0.</td></tr>
<tr><td><b>2. Learning rate α không phù hợp</b></td><td>CliffWalking với α = 0.5: reward dao động mạnh, 1 trong 5 seed của SARSA đi vòng và không tới đích.</td><td>Giảm α, hoặc cho α giảm dần. Nếu α quá nhỏ làm reward tăng rất chậm thì tăng α lên.</td></tr>
<tr><td><b>3. Môi trường ngẫu nhiên, reward thưa</b></td><td>Mỗi ván chỉ được 0 hoặc 1. Chính sách tối ưu trên 4×4 trơn cũng chỉ thắng khoảng 74%.</td><td>Vẽ trung bình trượt, chạy nhiều seed, tách riêng đánh giá greedy, và tăng số episode.</td></tr></table>
<p style="margin-top:28px"><b>Nên kiểm tra thêm lỗi code:</b> cộng phần tương lai khi ván đã kết thúc, hoặc SARSA chọn lại a′ ở bước sau.</p>''',
'''Mỗi nguyên nhân đều kèm dấu hiệu mà nhóm gặp thật trong thí nghiệm, không chỉ là lý thuyết.
Cách chẩn đoán: xem đường ε trước, rồi thử giảm α, rồi chạy thêm seed để biết dao động là do thuật toán hay do may rủi.
Slide sau là ví dụ khắc phục thật trên bản đồ 8x8.'''),

("Mở rộng", f'''
<h2>Áp dụng Câu 5 cho bản đồ 8×8: hết dao động giữa các seed</h2>
<div class="body c-side"><figure><div style="width:570px">{board(LAKE_8X8, 8, Q_TABLES["lake8_slippery_Q-learning"], label="Chính sách Q-learning trên 8x8 trơn")}</div></figure>
<div class="stack"><table><tr><th>8×8 trơn, 100 000 episode</th><th class="num">{QT}</th><th class="num">{ST}</th></tr>
<tr><td>Trước: γ = 0.99, α = 0.1 cố định</td><td class="num">83.8% ± 6.7</td><td class="num">82.0% ± 3.9</td></tr>
<tr class="pick"><td>Sau: γ = 0.995, α giảm từ 0.1 xuống 0.005</td><td class="num"><b>{win(E5[Q])}</b></td><td class="num"><b>{win(E5[S])}</b></td></tr></table>
<p><b>α giảm dần:</b> Q-table bớt dao động ở cuối quá trình train.</p>
<p><b>γ cao hơn:</b> đường đi dài khoảng 100 bước. Với γ = 0.99, chính sách tối ưu chỉ thắng 86.3%. Với γ = 0.995 là 89.4%.</p>
<p>Kết quả hiện tại đã sát mức 89.4% đó.</p></div></div>''',
'''Phần này ngoài yêu cầu bắt buộc. Lần đầu, bản đồ 8x8 dao động: có seed của Q-learning chỉ thắng 70.5%.
Nhóm sửa đúng theo Câu 5: cho α giảm dần, và tăng γ vì đường đi dài hơn. Tham số được dò trên các seed riêng, khác seed báo cáo.
Các mốc 86.3% và 89.4% tính chính xác từ mô hình môi trường, trong giới hạn 200 bước.'''),

("Mở rộng", f'''
<h2>Demo trực tiếp: tự chơi, đổi thông số, đặt về tốt nhất</h2>
<div class="body c-fig" style="grid-template-columns:minmax(0,1.32fr) minmax(0,1fr)"><img src="{data_uri(HERE / "demo.png", "image/png")}" alt="Giao diện demo: bàn 4x4 trơn, bảng thông số train và bảng kết quả" style="width:100%">
<div class="stack"><p><code class="cmd">python -m labs.lab2_single_agent_rl.demo.server</code></p>
<ol class="steps"><li>Chọn <b>4×4 trơn</b>, người chơi <b>Bạn</b>, đi thử bằng phím mũi tên</li><li>Chuyển sang <b>SARSA</b>, đặt 3000 episode và ε decay = 0.9, rồi bấm <b>Train</b></li><li>Bấm <b>Chơi nhanh nhiều ván</b> để đo tỉ lệ thắng</li><li>Bấm <b>Đặt SARSA về tốt nhất</b> rồi đo lại</li></ol></div></div>''',
'''Mở sẵn demo ở một cửa sổ khác trước khi trình bày.
Mời một bạn lên chơi bản đồ trơn để cảm nhận việc bị trượt.
Sau đó cố tình train với ε giảm quá nhanh để thấy agent kẹt, rồi bấm nút đặt về tốt nhất. Đây là minh họa trực tiếp cho Câu 3.
Không nên train 8x8 với 100 000 episode ngay tại lớp, vì mất khoảng một phút trở lên.'''),

("Mở rộng", f'''
<h2>Ba điều rút ra từ Lab 2</h2>
<ol class="steps" style="font-size:33px;gap:34px;max-width:1360px"><li><b>Cả hai thuật toán đều học được chính sách tối ưu trên FrozenLake 4×4</b><br><span class="muted">100% khi không trơn, khoảng 75% khi trơn, gần như trùng nhau ở cả 5 seed.</span></li>
<li><b>Khác nhau một số hạng, khác nhau cách học</b><br><span class="muted">Q-learning dùng max nên tìm đường ngắn nhất. SARSA dùng a′ thật nên tránh rủi ro khi còn khám phá.</span></li>
<li><b>ε và α quyết định học được hay không</b><br><span class="muted">ε giảm quá nhanh thì kẹt, quá chậm thì SARSA học lệch. α giảm dần giúp kết quả ổn định.</span></li></ol>
<p class="muted" style="margin-top:auto">Hạn chế: mỗi thí nghiệm chỉ có 5 seed, nên các chênh lệch nhỏ hơn độ lệch chuẩn không được coi là khác biệt thật.</p>''',
'''Nhắc lại ba ý chính, mỗi ý một câu.
Kết nối với phần sau: khi số trạng thái quá lớn, không thể lưu bảng nữa. Deep Q-Learning thay Q-table bằng mạng nơ-ron, nhưng vẫn dùng đúng công thức cập nhật này.
Cảm ơn cô và các bạn. Mời đặt câu hỏi.'''),
]
