"""Demo Lab 2: chơi FrozenLake / CliffWalking, tự train với thông số khác nhau, đặt về bản tốt nhất.

Chạy từ thư mục gốc của repo (không cần cài thêm thư viện nào ngoài của lab):
    python -m labs.lab2_single_agent_rl.demo.server            # tự mở trình duyệt
    python -m labs.lab2_single_agent_rl.demo.server --port 9000 --no-browser

File này chỉ là lớp vỏ web. Môi trường là Gymnasium thật, thuật toán là q_learning.py và
sarsa.py của lab. Giao diện nằm trong index.html.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import webbrowser
from dataclasses import dataclass, field
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np

from labs.lab2_single_agent_rl.src.common import (
    TrainConfig,
    TrainingResult,
    is_fall,
    make_cliffwalking,
    make_frozenlake,
)
from labs.lab2_single_agent_rl.src.exploration import epsilon_greedy_action
from labs.lab2_single_agent_rl.src.run_lab2 import (
    ALGORITHMS,
    CLIFF_CONFIG,
    FROZENLAKE_8X8_CONFIG,
    FROZENLAKE_CONFIG,
)

DEMO_DIR = Path(__file__).resolve().parent
BEST_TABLES_PATH = DEMO_DIR / "best_q_tables.npz"
MAX_SESSIONS = 20
CURVE_POINTS = 120

FROZENLAKE_ACTIONS = ["left", "down", "right", "up"]
CLIFFWALKING_ACTIONS = ["up", "right", "down", "left"]


@dataclass(frozen=True)
class Mode:
    """Một bản đồ chơi được, cùng cấu hình train tốt nhất của lab cho bản đồ đó."""

    label: str
    note: str
    make_env: Callable[[], gym.Env]
    cells: str              # S = xuất phát, F = đi được, H = hố, C = vực, G = đích
    columns: int
    actions: list[str]
    best_config: TrainConfig
    best_seeds: dict[str, int]  # seed cho chính sách tốt nhất trong 5 seed của báo cáo
    max_steps: int


CLIFF_CELLS = "F" * 36 + "S" + "C" * 10 + "G"
LAKE_4X4 = "SFFFFHFHFFFHHFFG"
LAKE_8X8 = "SFFFFFFFFFFFFFFFFFFHFFFFFFFFFHFFFFFHFFFFFHHFFFHFFHFFHFHFFFFHFFFG"

MODES = {
    "lake4_dry": Mode(
        "4×4 không trơn", "Đi hướng nào tới đúng hướng đó.",
        partial(make_frozenlake, "4x4", False), LAKE_4X4, 4, FROZENLAKE_ACTIONS,
        FROZENLAKE_CONFIG, {"Q-learning": 0, "SARSA": 0}, 100),
    "lake4_slippery": Mode(
        "4×4 trơn", "Chỉ 1/3 số lần đi đúng hướng, còn lại trượt sang hai bên.",
        partial(make_frozenlake, "4x4", True), LAKE_4X4, 4, FROZENLAKE_ACTIONS,
        FROZENLAKE_CONFIG, {"Q-learning": 0, "SARSA": 0}, 100),
    "lake8_slippery": Mode(
        "8×8 trơn", "Bản đồ lớn, vẫn chỉ 1/3 số lần đi đúng hướng.",
        partial(make_frozenlake, "8x8", True), LAKE_8X8, 8, FROZENLAKE_ACTIONS,
        FROZENLAKE_8X8_CONFIG, {"Q-learning": 4, "SARSA": 3}, 200),
    "cliff": Mode(
        "CliffWalking", "Mỗi bước −1 điểm. Rơi vực −100 điểm và quay lại xuất phát.",
        make_cliffwalking, CLIFF_CELLS, 12, CLIFFWALKING_ACTIONS,
        CLIFF_CONFIG, {"Q-learning": 0, "SARSA": 0}, 500),
}


class ApiError(Exception):
    """Lỗi do dữ liệu gửi lên không hợp lệ; nội dung được hiển thị cho người dùng."""


class TrainingStopped(Exception):
    """Ném ra từ callback để dừng vòng train giữa chừng."""


# =============================================================================
# Thông số train: giao diện dùng α đầu/α cuối, TrainConfig dùng α và alpha_decay
# =============================================================================

PARAM_LIMITS = {  # tên: (nhỏ nhất, lớn nhất)
    "episodes": (10, 200_000),
    "alpha": (0.0001, 1.0),
    "alpha_end": (0.0001, 1.0),
    "gamma": (0.0, 1.0),
    "epsilon_start": (0.0, 1.0),
    "epsilon_min": (0.0, 1.0),
    "epsilon_decay": (0.9, 1.0),
    "seed": (0, 1_000_000),
}
INTEGER_PARAMS = {"episodes", "seed"}


def best_params(mode_key: str, algorithm: str) -> dict:
    """Thông số tốt nhất của lab cho (bản đồ, thuật toán), ở dạng giao diện dùng."""
    config = MODES[mode_key].best_config
    return {
        "episodes": config.episodes,
        "alpha": config.alpha,
        "alpha_end": config.alpha if config.alpha_decay == 1.0 else config.alpha_min,
        "gamma": config.gamma,
        "epsilon_start": config.epsilon_start,
        "epsilon_min": config.epsilon_min,
        "epsilon_decay": config.epsilon_decay,
        "seed": MODES[mode_key].best_seeds[algorithm],
    }


def parse_params(raw: object) -> dict:
    """Kiểm tra thông số người dùng nhập. Sai thì báo rõ tên thông số và khoảng cho phép."""
    if not isinstance(raw, dict):
        raise ApiError("Thiếu thông số train.")
    params = {}
    for name, (low, high) in PARAM_LIMITS.items():
        value = raw.get(name)
        valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        if not valid or not low <= value <= high:
            raise ApiError(f"{name} phải là số từ {low} đến {high}.")
        if name in INTEGER_PARAMS and value != int(value):
            raise ApiError(f"{name} phải là số nguyên.")
        params[name] = int(value) if name in INTEGER_PARAMS else float(value)
    if params["alpha_end"] > params["alpha"]:
        raise ApiError("alpha_end không được lớn hơn alpha.")
    if params["epsilon_min"] > params["epsilon_start"]:
        raise ApiError("epsilon_min không được lớn hơn epsilon_start.")
    return params


def build_config(params: dict) -> TrainConfig:
    """Đổi thông số của giao diện thành TrainConfig (α giảm theo cấp số nhân tới alpha_end)."""
    constant_alpha = params["alpha_end"] == params["alpha"]
    ratio = params["alpha_end"] / params["alpha"]
    return TrainConfig(
        episodes=params["episodes"], alpha=params["alpha"], gamma=params["gamma"],
        epsilon_start=params["epsilon_start"], epsilon_min=params["epsilon_min"],
        epsilon_decay=params["epsilon_decay"], seed=params["seed"],
        alpha_min=0.0 if constant_alpha else params["alpha_end"],
        alpha_decay=1.0 if constant_alpha else ratio ** (1 / params["episodes"]),
    )


# =============================================================================
# Phiên chơi: mỗi tab trình duyệt có Q-table, ván chơi và lượt train riêng
# =============================================================================

@dataclass
class Agent:
    q_table: np.ndarray
    params: dict
    source: str             # "best" | "trained" | "stopped"


@dataclass
class TrainingJob:
    mode_key: str
    algorithm: str
    params: dict
    stop: threading.Event = field(default_factory=threading.Event)
    result: TrainingResult | None = None
    done_episodes: int = 0
    status: str = "running"  # "running" | "done" | "stopped" | "error"
    error: str = ""

    def curve(self) -> list[list[float]]:
        """Reward trung bình theo từng đoạn episode, gộp còn tối đa CURVE_POINTS điểm."""
        if self.result is None or self.done_episodes == 0:
            return []
        rewards = self.result.episode_rewards
        size = max(1, math.ceil(self.params["episodes"] / CURVE_POINTS))
        ends = range(size, self.done_episodes + 1, size)
        return [[end, round(float(rewards[end - size:end].mean()), 4)] for end in ends]


class Session:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.agents: dict[tuple[str, str], Agent] = {}
        self.rng = np.random.default_rng()
        self.mode_key = ""
        self.env: gym.Env | None = None
        self.state = 0
        self.finished = True
        self.job: TrainingJob | None = None

    # ---------- Agent ----------
    def get_agent(self, mode_key: str, algorithm: str) -> Agent:
        key = (mode_key, algorithm)
        if key not in self.agents:
            self.restore_best(mode_key, algorithm)
        return self.agents[key]

    def restore_best(self, mode_key: str, algorithm: str) -> Agent:
        agent = Agent(load_best_table(mode_key, algorithm), best_params(mode_key, algorithm), "best")
        self.agents[(mode_key, algorithm)] = agent
        return agent

    # ---------- Ván chơi ----------
    def reset_game(self, mode_key: str) -> dict:
        self.mode_key = mode_key
        self.env = MODES[mode_key].make_env()
        state, _ = self.env.reset(seed=int(self.rng.integers(2**31)))
        self.state, self.finished = int(state), False
        return {"state": self.state}

    def step_game(self, player: str, action: object, epsilon: float) -> dict:
        if self.env is None or self.finished:
            raise ApiError("Ván đã kết thúc, hãy bắt đầu ván mới.")
        if player == "human":
            if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < 4:
                raise ApiError("Hành động không hợp lệ.")
        else:
            action = self.choose_action(self.mode_key, player, self.state, epsilon)
        before = self.state
        state, reward, terminated, truncated, _ = self.env.step(action)
        fell = is_fall(float(reward), terminated)
        self.state, self.finished = int(state), bool(terminated or truncated)
        return {
            "before": before, "action": action, "state": self.state, "reward": float(reward),
            "fell": bool(fell), "won": bool(terminated and not fell), "finished": self.finished,
        }

    def choose_action(self, mode_key: str, player: str, state: int, epsilon: float) -> int:
        if player == "random":
            return int(self.rng.integers(4))
        return epsilon_greedy_action(self.get_agent(mode_key, player).q_table, state, epsilon, self.rng)

    # ---------- Train ----------
    def start_training(self, mode_key: str, algorithm: str, params: dict) -> None:
        if self.job is not None and self.job.status == "running":
            raise ApiError("Đang train rồi, hãy đợi hoặc bấm Dừng.")
        self.job = TrainingJob(mode_key, algorithm, params)
        threading.Thread(target=self._train, args=(self.job,), daemon=True).start()

    def _train(self, job: TrainingJob) -> None:
        def on_episode(episode: int, result: TrainingResult) -> None:
            job.result, job.done_episodes = result, episode + 1
            if job.stop.is_set():
                raise TrainingStopped

        status = "done"
        try:
            ALGORITHMS[job.algorithm](
                MODES[job.mode_key].make_env(), build_config(job.params), on_episode=on_episode)
        except TrainingStopped:
            status = "stopped"
        except Exception as error:  # báo lên giao diện thay vì để thanh tiến độ treo mãi
            job.error, job.status = str(error), "error"
            raise
        with self.lock:
            source = "trained" if status == "done" else "stopped"
            self.agents[(job.mode_key, job.algorithm)] = Agent(job.result.q_table, job.params, source)
            job.status = status


def load_best_table(mode_key: str, algorithm: str) -> np.ndarray:
    with np.load(BEST_TABLES_PATH) as tables:
        return tables[f"{mode_key}_{algorithm}"].copy()


def evaluate_player(
    mode_key: str, q_table: np.ndarray | None, epsilon: float, episodes: int
) -> dict[str, float]:
    """Chơi nhanh `episodes` ván với ε cho trước. q_table = None nghĩa là đi ngẫu nhiên."""
    env, rng = MODES[mode_key].make_env(), np.random.default_rng()
    wins = falls = steps = 0
    total_reward = 0.0
    env.reset(seed=int(rng.integers(2**31)))
    for _ in range(episodes):
        state, _ = env.reset()
        while True:
            if q_table is None:
                action = int(rng.integers(4))
            else:
                action = epsilon_greedy_action(q_table, state, epsilon, rng)
            state, reward, terminated, truncated, _ = env.step(action)
            fell = is_fall(float(reward), terminated)
            falls += fell
            steps += 1
            total_reward += float(reward)
            if terminated or truncated:
                wins += terminated and not fell
                break
    return {"episodes": episodes, "win_rate": wins / episodes, "falls": falls / episodes,
            "mean_reward": total_reward / episodes, "mean_steps": steps / episodes}


# =============================================================================
# API
# =============================================================================

SESSIONS: dict[str, Session] = {}
SESSIONS_LOCK = threading.Lock()


def get_session(session_id: object) -> Session:
    if not isinstance(session_id, str) or not 8 <= len(session_id) <= 64:
        raise ApiError("Phiên không hợp lệ, hãy tải lại trang.")
    with SESSIONS_LOCK:
        if session_id not in SESSIONS:
            if len(SESSIONS) >= MAX_SESSIONS:
                oldest = SESSIONS.pop(next(iter(SESSIONS)))
                if oldest.job is not None:
                    oldest.job.stop.set()
            SESSIONS[session_id] = Session()
        return SESSIONS[session_id]


def read_choice(body: dict, name: str, choices: object) -> str:
    value = body.get(name)
    if not isinstance(value, str) or value not in choices:
        raise ApiError(f"{name} không hợp lệ.")
    return value


def read_epsilon(body: dict) -> float:
    value = body.get("epsilon", 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ApiError("ε khi chơi phải từ 0 đến 1.")
    return float(value)


def describe_agent(agent: Agent) -> dict:
    return {"q": agent.q_table.round(5).tolist(), "params": agent.params, "source": agent.source}


def describe_modes() -> dict:
    return {key: {"label": m.label, "note": m.note, "cells": m.cells, "columns": m.columns,
                  "actions": m.actions, "max_steps": m.max_steps} for key, m in MODES.items()}


def handle_api(path: str, body: dict) -> dict:
    if path == "/api/modes":
        return {"modes": describe_modes(), "limits": PARAM_LIMITS}
    session = get_session(body.get("session"))
    players = ("human", "random", *ALGORITHMS)

    if path == "/api/evaluate":
        mode_key, player = read_choice(body, "mode", MODES), read_choice(body, "player", players[1:])
        epsilon = read_epsilon(body)
        with session.lock:
            table = None if player == "random" else session.get_agent(mode_key, player).q_table
        return evaluate_player(mode_key, table, epsilon, 100 if mode_key == "cliff" else 1000)

    with session.lock:
        if path == "/api/step":
            return session.step_game(read_choice(body, "player", players), body.get("action"),
                                     read_epsilon(body))
        if path == "/api/train_status":
            job = session.job
            if job is None:
                return {"status": "idle"}
            return {"status": job.status, "error": job.error, "done": job.done_episodes,
                    "total": job.params["episodes"], "curve": job.curve()}
        if path == "/api/train_stop":
            if session.job is not None:
                session.job.stop.set()
            return {}
        mode_key = read_choice(body, "mode", MODES)
        if path == "/api/reset":
            return session.reset_game(mode_key)
        algorithm = read_choice(body, "algorithm", ALGORITHMS)
        if path == "/api/agent":
            return describe_agent(session.get_agent(mode_key, algorithm))
        if path == "/api/best":
            return describe_agent(session.restore_best(mode_key, algorithm))
        if path == "/api/train":
            session.start_training(mode_key, algorithm, parse_params(body.get("params")))
            return {}
    raise ApiError("Không có chức năng này.")


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.split("?")[0] == "/":
            self._send(200, "text/html; charset=utf-8", (DEMO_DIR / "index.html").read_bytes())
        else:
            self._send(404, "text/plain; charset=utf-8", b"Not found")

    def do_POST(self) -> None:
        try:
            # Bắt buộc JSON để trang web khác không gửi lệnh tới server này qua trình duyệt.
            if self.headers.get_content_type() != "application/json":
                raise ApiError("Yêu cầu phải là JSON.")
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= 10_000:
                raise ApiError("Yêu cầu quá lớn.")
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ApiError("Yêu cầu không hợp lệ.")
            status, payload = 200, handle_api(self.path, body)
        except (ApiError, ValueError) as error:
            status, payload = 400, {"error": str(error)}
        self._send(status, "application/json", json.dumps(payload).encode())

    def _send(self, status: int, content_type: str, content: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *args: object) -> None:
        """Không in log từng request để terminal gọn."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo Lab 2: Q-learning và SARSA")
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--no-browser", action="store_true", help="không tự mở trình duyệt")
    args = parser.parse_args()

    # Chỉ nghe trên 127.0.0.1: máy khác trong mạng không truy cập được.
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler)
    except OSError as error:
        raise SystemExit(f"Không mở được cổng {args.port} ({error}). Thử --port khác.")
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Demo Lab 2 đang chạy tại {url}  (Ctrl+C để tắt)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã tắt demo.")


if __name__ == "__main__":
    main()
