"""Demo Pygame HUD inference các policy DP đã giải được trên CartPole-v1 (mặc định NB = 10 bins).

Đọc trực tiếp bảng chiến lược tối ưu đã lưu tại:
    labs/lab1_rl_foundations/experiments/phase3_dp/results/nb_10/dp_solution.npz

Hỗ trợ chạy & chuyển nhanh trực tiếp bằng phím số (1/2/3/4):
  1. vi         : Value Iteration (pi_vi, V_vi)
  2. pi_iter    : Policy Iteration — Đánh giá lặp (pi_pi_iter, V_pi_iter)
  3. pi_spsolve : Policy Iteration — Giải hệ tuyến tính trực tiếp (pi_pi_spsolve, V_pi_spsolve)
  4. random     : Random Agent Baseline (đối chứng trực tiếp trên cùng seed)
  all           : Chạy tuần tự random -> vi -> pi_iter -> pi_spsolve (mặc định)

Cách chạy (từ thư mục gốc repo):
    python labs/lab1_rl_foundations/legacy/demo/demo_cartpole_dp_inference.py
    python -m labs.lab1_rl_foundations.legacy.demo.demo_cartpole_dp_inference --policy all --episodes 2
    python -m labs.lab1_rl_foundations.legacy.demo.demo_cartpole_dp_inference --policy vi --episodes 1 --seed 8
    python -m labs.lab1_rl_foundations.legacy.demo.demo_cartpole_dp_inference --policy vi --episodes 1 --seed 110 --no-truncate
    python -m labs.lab1_rl_foundations.legacy.demo.demo_cartpole_dp_inference --policy all --episodes 3 --headless
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time

import gymnasium as gym
import numpy as np

# Bảo đảm chạy được cả khi gọi trực tiếp file (`python .../demo_cartpole_dp_inference.py`)
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from labs.lab1_rl_foundations.legacy.model_audit import (  # noqa: E402
    CARTPOLE_AUDIT_BOUNDS,
    StateDiscretizer,
)

# ============================================================================
# CẤU HÌNH NHANH (có thể sửa trực tiếp hoặc ghi đè bằng tham số CLI)
# ============================================================================
DEFAULT_BINS = 10            # Lưới tối ưu trong FINAL_REPORT (10,000 ô sống + 1 ô TERM)
DEFAULT_POLICY = "all"       # "vi" | "pi_iter" | "pi_spsolve" | "random" | "all"
N_EPISODES = 2               # Số ván cho mỗi policy (0 = chạy vô hạn tới khi nhấn ESC)
FPS = 50                     # 50 FPS khớp tần số vật lý CartPole-v1 (tau = 0.02s)
PAUSE_END_SEC = 1.0          # Giữ khung cuối (giây) để người xem kịp đọc điểm & lý do dừng
SEED: int | None = 42        # Dùng chung seed để so sánh công bằng (seed=8 thắng 500; seed=110 đạt 2,061 khi bỏ truncate)
NO_TRUNCATE = False          # True = bỏ giới hạn 500 bước của TimeLimit để xem policy sống vượt 500 bao xa

LAB_ROOT = Path(__file__).resolve().parents[2]
POLICY_ORDER = ("random", "vi", "pi_iter", "pi_spsolve")


@dataclass(frozen=True)
class PolicySpec:
    """Thông tin 1 policy để chạy inference & hiển thị trên HUD."""

    key: str
    label: str
    color: tuple[int, int, int]
    pi: np.ndarray | None  # (S+1,) int64 hoặc None nếu là Random Agent
    V: np.ndarray | None   # (S+1,) float64 hoặc None nếu là Random Agent


@dataclass(frozen=True)
class LoadedPolicies:
    """Gói dữ liệu đã nạp sẵn cho inference (discretizer + các bảng policy + n_sa tùy chọn)."""

    nb: int
    discretizer: StateDiscretizer
    lows: np.ndarray
    highs: np.ndarray
    policies: dict[str, PolicySpec]
    n_sa: np.ndarray | None  # (S, 2) int32 nếu có sẵn Phase 2 n_sa.npz


def default_solution_path(nb: int = DEFAULT_BINS) -> Path:
    """Đường dẫn mặc định tới file dp_solution.npz của Phase 3 CSR DP."""
    return LAB_ROOT / "experiments" / "phase3_dp" / "results" / f"nb_{nb}" / "dp_solution.npz"


def default_nsa_path(nb: int = DEFAULT_BINS) -> Path:
    """Đường dẫn tùy chọn tới bảng số mẫu n_sa.npz của Phase 2."""
    return LAB_ROOT / "experiments" / "phase2_model_audit" / "results" / f"nb_{nb}" / "n_sa.npz"


def load_policies(
    nb: int = DEFAULT_BINS,
    solution_path: Path | None = None,
    nsa_path: Path | None = None,
) -> LoadedPolicies:
    """Nạp toàn bộ các bảng policy (VI, PI-iter, PI-spsolve) và bộ chia ô NB bins."""
    sol_file = default_solution_path(nb) if solution_path is None else Path(solution_path)
    if not sol_file.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy file policy DP: {sol_file}\n"
            f"Hãy chạy tái lập Phase 2 & Phase 3 trước:\n"
            f"  python -m labs.lab1_rl_foundations.legacy.run_phase2_audit\n"
            f"  python -m labs.lab1_rl_foundations.legacy.run_phase3_dp --bins {nb}"
        )

    discretizer = StateDiscretizer(bins=nb, bounds=CARTPOLE_AUDIT_BOUNDS)
    lows = np.array([lo for lo, _ in discretizer.bounds], dtype=np.float64)
    highs = np.array([hi for _, hi in discretizer.bounds], dtype=np.float64)

    with np.load(sol_file) as data:
        pi_vi = np.asarray(data["pi_vi"], dtype=np.int64)
        v_vi = np.asarray(data["V_vi"], dtype=np.float64)
        pi_pi_iter = np.asarray(data["pi_pi_iter"], dtype=np.int64)
        v_pi_iter = np.asarray(data["V_pi_iter"], dtype=np.float64)
        pi_pi_spsolve = np.asarray(data["pi_pi_spsolve"], dtype=np.int64)
        v_pi_spsolve = np.asarray(data["V_pi_spsolve"], dtype=np.float64)

    expected_len = discretizer.total_states
    for name, arr in (("pi_vi", pi_vi), ("pi_pi_iter", pi_pi_iter), ("pi_pi_spsolve", pi_pi_spsolve)):
        if arr.shape != (expected_len,):
            raise ValueError(
                f"Kích thước {name}={arr.shape} không khớp NB={nb} (cần ({expected_len},))."
            )

    n_sa_arr: np.ndarray | None = None
    nsa_file = default_nsa_path(nb) if nsa_path is None else Path(nsa_path)
    if nsa_file.is_file():
        with np.load(nsa_file) as nsa_data:
            cand = np.asarray(nsa_data["n_sa"], dtype=np.int32)
            if cand.shape == (discretizer.n_states, 2):
                n_sa_arr = cand

    policies = {
        "random": PolicySpec(
            key="random",
            label=f"RANDOM AGENT (Baseline · khong dung bang pi*)",
            color=(90, 100, 115),
            pi=None,
            V=None,
        ),
        "vi": PolicySpec(
            key="vi",
            label=f"VALUE ITERATION (VI · NB={nb} bins)",
            color=(25, 80, 200),
            pi=pi_vi,
            V=v_vi,
        ),
        "pi_iter": PolicySpec(
            key="pi_iter",
            label=f"POLICY ITERATION — Lap (PI-iter · NB={nb} bins)",
            color=(195, 95, 10),
            pi=pi_pi_iter,
            V=v_pi_iter,
        ),
        "pi_spsolve": PolicySpec(
            key="pi_spsolve",
            label=f"POLICY ITERATION — Truc tiep (PI-spsolve · NB={nb} bins)",
            color=(10, 125, 85),
            pi=pi_pi_spsolve,
            V=v_pi_spsolve,
        ),
    }

    return LoadedPolicies(
        nb=nb,
        discretizer=discretizer,
        lows=lows,
        highs=highs,
        policies=policies,
        n_sa=n_sa_arr,
    )


def resolve_policy_queue(loaded: LoadedPolicies, policy_name: str) -> list[PolicySpec]:
    """Chuyển tên policy CLI thành danh sách PolicySpec cần chạy."""
    if policy_name == "all":
        return [loaded.policies[k] for k in POLICY_ORDER]
    if policy_name in loaded.policies:
        return [loaded.policies[policy_name]]
    raise ValueError(f"Policy không hợp lệ: {policy_name!r}. Chọn trong {(*POLICY_ORDER, 'all')}.")


def select_action(
    obs: np.ndarray,
    loaded: LoadedPolicies,
    spec: PolicySpec,
    env: gym.Env,
) -> tuple[int, tuple[int, ...], int, float | None, int | None]:
    """Thực hiện đúng 1 bước Inference: clip obs -> rời rạc hóa -> tra bảng O(1) π*[s_id]."""
    clipped = np.clip(np.asarray(obs, dtype=np.float64), loaded.lows, loaded.highs)
    bin_tuple = loaded.discretizer.encode_tuple(clipped)
    s_id = loaded.discretizer.encode(clipped)

    if spec.pi is None:
        action = int(env.action_space.sample())
        v_val = None
    else:
        action = int(spec.pi[s_id])
        v_val = None if spec.V is None else float(spec.V[s_id])

    nsa_val = None if loaded.n_sa is None else int(loaded.n_sa[s_id, action])
    return action, bin_tuple, s_id, v_val, nsa_val


def get_end_reason(
    obs: np.ndarray,
    terminated: bool,
    truncated: bool,
    step_count: int = 0,
    no_truncate: bool = False,
) -> tuple[str, tuple[int, int, int]]:
    """Trả về chuỗi trạng thái & màu RGB hiển thị trên HUD."""
    if terminated:
        prefix = f"TERMINATED (>500 WIN: {step_count} buoc): " if (no_truncate and step_count >= 500) else "TERMINATED: "
        if abs(float(obs[0])) > 2.4:
            return f"{prefix}xe troi vuot bien |x| > 2.40 (gay van dung)", (190, 35, 35)
        return f"{prefix}gay do |angle| > 12.0 deg", (190, 35, 35)
    if truncated:
        return "TRUNCATED: giu vung toi tran 500 buoc (WIN!)", (10, 130, 65)
    if no_truncate and step_count >= 500:
        return f"PASSED 500 WIN! (no truncate — dang chay tiep: {step_count} buoc)", (10, 130, 65)
    return "RUNNING (tra bang pi*[s_id] O(1) — khong dung P_hat)", (25, 115, 50)


def _make_cartpole_env(render_mode: str | None = None, no_truncate: bool = False) -> gym.Env:
    """Khởi tạo CartPole-v1 (dùng unwrapped khi no_truncate=True để bỏ TimeLimit 500 bước)."""
    env = gym.make("CartPole-v1", render_mode=render_mode)
    return env.unwrapped if no_truncate else env


def _close_env_keep_window(env: gym.Env) -> None:
    """Đóng env mà không để Gymnasium gọi pygame.quit() làm tắt cửa sổ khi đổi policy."""
    if hasattr(env.unwrapped, "screen"):
        env.unwrapped.screen = None
    env.close()


def _draw_hud(
    pygame_mod,
    screen,
    font,
    small_font,
    loaded: LoadedPolicies,
    spec: PolicySpec,
    episode: int,
    n_episodes: int,
    step_count: int,
    total_reward: float,
    completed_returns: list[float],
    action: int | None,
    bin_tuple: tuple[int, ...],
    s_id: int,
    v_val: float | None,
    nsa_val: int | None,
    obs: np.ndarray,
    status_text: str,
    status_color: tuple[int, int, int],
    no_truncate: bool = False,
) -> None:
    """Vẽ bảng HUD hiển thị trực tiếp quy trình Inference: obs -> bin -> s_id -> π*[s_id]."""
    width, height = screen.get_size()
    ep_str = f"{episode}/{n_episodes}" if n_episodes > 0 else f"{episode}/inf"
    mean_str = f"{float(np.mean(completed_returns)):.1f}" if completed_returns else "-"
    action_label = "-" if action is None else ("LEFT (0)" if action == 0 else "RIGHT (1)")
    angle_deg = math.degrees(float(obs[2]))
    step_limit_str = "INF (no truncate)" if no_truncate else "500"

    if spec.pi is None:
        lookup_line = f"Action: {action_label} (Random sample — khong tra bang pi*)"
    else:
        v_str = "-" if v_val is None else f"{v_val:.2f}"
        nsa_str = "-" if nsa_val is None else str(nsa_val)
        lookup_line = f"Lookup: pi*[{s_id}] = {action_label} | V*(s) = {v_str} | n(s,a) = {nsa_str}"

    hud_lines = [
        (f"Policy: {spec.label}", spec.color),
        (f"Episode: {ep_str} | Step: {step_count:4d} / {step_limit_str} | Reward: {total_reward:5.0f} | Mean: {mean_str}", (20, 20, 20)),
        (f"Discretize (NB={loaded.nb}): bin={bin_tuple} -> s_id={s_id}", (30, 55, 110)),
        (lookup_line, (20, 20, 20)),
        (f"Cart: x={obs[0]:+.3f} (<=2.40), v={obs[1]:+.3f} | Pole: {angle_deg:+.1f} deg (<=12.0), w={obs[3]:+.3f}", (20, 20, 20)),
        (f"Status: {status_text}", status_color),
    ]

    panel_h = len(hud_lines) * 20 + 12
    panel = pygame_mod.Surface((width - 16, panel_h), pygame_mod.SRCALPHA)
    panel.fill((255, 255, 255, 218))
    screen.blit(panel, (8, 6))

    for idx, (text, color) in enumerate(hud_lines):
        screen.blit(font.render(text, True, color), (14, 12 + idx * 20))

    hint = "[1] VI  [2] PI-iter  [3] PI-spsolve  [4] Random  [N/Space] Next Ep  [R] Reset  [ESC] Quit"
    bar = pygame_mod.Surface((width, 24), pygame_mod.SRCALPHA)
    bar.fill((240, 240, 240, 230))
    screen.blit(bar, (0, height - 24))
    screen.blit(small_font.render(hint, True, (40, 40, 40)), (8, height - 20))


def run_headless(
    loaded: LoadedPolicies,
    queue: list[PolicySpec],
    n_episodes: int = N_EPISODES,
    seed: int | None = SEED,
    no_truncate: bool = NO_TRUNCATE,
) -> dict[str, list[float]]:
    """Chạy nhanh không cửa sổ đồ họa để kiểm chứng kết quả inference từng policy."""
    episodes_to_run = max(1, n_episodes)
    results: dict[str, list[float]] = {}
    trunc_tag = "NO_TRUNCATE" if no_truncate else "MAX_500"

    for spec in queue:
        env = _make_cartpole_env(render_mode=None, no_truncate=no_truncate)
        returns: list[float] = []
        print(f"\n=== [HEADLESS | {trunc_tag}] {spec.label} | N_EPISODES={episodes_to_run} ===")
        try:
            for ep in range(1, episodes_to_run + 1):
                ep_seed = None if seed is None else seed + ep - 1
                obs, _ = env.reset(seed=ep_seed)
                if ep_seed is not None:
                    env.action_space.seed(ep_seed)

                ep_ret = 0.0
                steps = 0
                while True:
                    action, _, _, _, _ = select_action(obs, loaded, spec, env)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    ep_ret += float(reward)
                    steps += 1
                    if terminated or truncated:
                        reason, _ = get_end_reason(
                            obs, terminated, truncated, step_count=steps, no_truncate=no_truncate
                        )
                        print(f"  [Ep {ep}] {steps:4d} bước | reward={ep_ret:5.0f} | {reason}")
                        break
                returns.append(ep_ret)
        finally:
            env.close()

        results[spec.key] = returns
        print(
            f"  --> Trung bình ({spec.key}): {float(np.mean(returns)):.2f} ± "
            f"{float(np.std(returns)):.2f} (min={min(returns):.0f}, max={max(returns):.0f})"
        )
    return results


def run_demo(
    loaded: LoadedPolicies,
    queue: list[PolicySpec],
    n_episodes: int = N_EPISODES,
    fps: int = FPS,
    pause_end_sec: float = PAUSE_END_SEC,
    seed: int | None = SEED,
    no_truncate: bool = NO_TRUNCATE,
) -> None:
    """Chạy cửa sổ Pygame HUD trình diễn inference cho danh sách các policy đã chọn."""
    import pygame  # Import cục bộ để giữ module sạch khi chạy test headless.

    pygame.init()
    screen = None
    font = pygame.font.SysFont("consolas", 14)
    small_font = pygame.font.SysFont("consolas", 12)
    clock = pygame.time.Clock()

    active_queue = list(queue)
    idx = 0
    running = True
    trunc_tag = "NO_TRUNCATE" if no_truncate else "MAX_500"

    try:
        while running and idx < len(active_queue):
            spec = active_queue[idx]
            env = _make_cartpole_env(render_mode="rgb_array", no_truncate=no_truncate)
            completed_returns: list[float] = []
            print(f"\n=== CartPole-v1 Inference HUD [{trunc_tag}] | {spec.label} | N_EPISODES={n_episodes} ===")

            episode = 1
            switch_policy: str | None = None

            try:
                while running and switch_policy is None and (n_episodes == 0 or episode <= n_episodes):
                    ep_seed = None if seed is None else seed + episode - 1
                    obs, _ = env.reset(seed=ep_seed)
                    if ep_seed is not None:
                        env.action_space.seed(ep_seed)

                    if screen is None:
                        frame = env.render()
                        height, width = frame.shape[:2]
                        screen = pygame.display.set_mode((width, height))
                    pygame.display.set_caption(f"CartPole-v1 DP Inference (NB={loaded.nb}) | {spec.key.upper()}")

                    total_reward = 0.0
                    step_count = 0
                    ep_done = False

                    while running and switch_policy is None and not ep_done:
                        skip_ep = False
                        for event in pygame.event.get():
                            if event.type == pygame.QUIT:
                                running = False
                            elif event.type == pygame.KEYDOWN:
                                if event.key == pygame.K_ESCAPE:
                                    running = False
                                elif event.key == pygame.K_1:
                                    switch_policy = "vi"
                                elif event.key == pygame.K_2:
                                    switch_policy = "pi_iter"
                                elif event.key == pygame.K_3:
                                    switch_policy = "pi_spsolve"
                                elif event.key == pygame.K_4:
                                    switch_policy = "random"
                                elif event.key in (pygame.K_n, pygame.K_SPACE):
                                    skip_ep = True
                                elif event.key == pygame.K_r:
                                    switch_policy = spec.key

                        if not running or switch_policy is not None:
                            break
                        if skip_ep:
                            print(f"  [Ep {episode}] Bỏ qua thủ công ở bước {step_count}.")
                            break

                        action, bin_tuple, s_id, v_val, nsa_val = select_action(obs, loaded, spec, env)
                        obs, reward, terminated, truncated, _ = env.step(action)
                        total_reward += float(reward)
                        step_count += 1

                        status_text, status_color = get_end_reason(
                            obs, terminated, truncated, step_count=step_count, no_truncate=no_truncate
                        )

                        frame = env.render()
                        screen.blit(pygame.surfarray.make_surface(frame.swapaxes(0, 1)), (0, 0))
                        _draw_hud(
                            pygame, screen, font, small_font,
                            loaded, spec, episode, n_episodes,
                            step_count, total_reward, completed_returns,
                            action, bin_tuple, s_id, v_val, nsa_val,
                            obs, status_text, status_color,
                            no_truncate=no_truncate,
                        )
                        pygame.display.flip()
                        clock.tick(fps)

                        if terminated or truncated:
                            completed_returns.append(total_reward)
                            print(
                                f"  [Ep {episode}] {step_count:3d} bước | reward={total_reward:5.0f} | "
                                f"{status_text}"
                            )
                            ep_done = True
                            end_time = time.monotonic() + max(0.0, pause_end_sec)
                            while running and switch_policy is None and time.monotonic() < end_time:
                                for event in pygame.event.get():
                                    if event.type == pygame.QUIT:
                                        running = False
                                    elif event.type == pygame.KEYDOWN:
                                        if event.key == pygame.K_ESCAPE:
                                            running = False
                                        elif event.key == pygame.K_1:
                                            switch_policy = "vi"
                                        elif event.key == pygame.K_2:
                                            switch_policy = "pi_iter"
                                        elif event.key == pygame.K_3:
                                            switch_policy = "pi_spsolve"
                                        elif event.key == pygame.K_4:
                                            switch_policy = "random"
                                        elif event.key in (pygame.K_n, pygame.K_SPACE):
                                            end_time = 0.0
                                clock.tick(30)

                    episode += 1
            finally:
                _close_env_keep_window(env)

            if completed_returns:
                print(
                    f"  --> Trung bình ({spec.key}): {float(np.mean(completed_returns)):.2f} ± "
                    f"{float(np.std(completed_returns)):.2f}"
                )

            if switch_policy is not None:
                active_queue = [loaded.policies[switch_policy]]
                idx = 0
            else:
                idx += 1
    finally:
        pygame.quit()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Đọc tham số CLI cho demo inference policy DP."""
    parser = argparse.ArgumentParser(
        description="Demo Pygame HUD inference các policy DP (VI, PI-iter, PI-spsolve) vs Random trên CartPole-v1."
    )
    parser.add_argument(
        "--policy",
        choices=(*POLICY_ORDER, "all"),
        default=DEFAULT_POLICY,
        help="Chọn policy chạy: vi, pi_iter, pi_spsolve, random, hoặc all (mặc định: all).",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_BINS,
        help="Số bins của bảng DP cần nạp (mặc định: 10).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=N_EPISODES,
        help="Số ván mỗi policy (0 = chạy vô hạn đến khi nhấn ESC).",
    )
    parser.add_argument("--fps", type=int, default=FPS, help="Tốc độ khung hình Pygame (mặc định: 50).")
    parser.add_argument(
        "--pause",
        type=float,
        default=PAUSE_END_SEC,
        help="Thời gian giữ khung hình cuối mỗi ván tính bằng giây (mặc định: 1.0).",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Seed cố định để so sánh công bằng (mặc định: 42).")
    parser.add_argument(
        "--no-truncate",
        action="store_true",
        default=NO_TRUNCATE,
        help="Bỏ giới hạn 500 bước của TimeLimit (dùng env.unwrapped) để xem policy vượt 500 bước bao xa.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Chạy không mở cửa sổ đồ họa, chỉ in bảng kết quả inference.",
    )
    parser.add_argument(
        "--solution-path",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn tới dp_solution.npz (mặc định tự đọc nb_<bins>/dp_solution.npz).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    loaded = load_policies(nb=args.bins, solution_path=args.solution_path)
    queue = resolve_policy_queue(loaded, args.policy)

    if args.headless:
        run_headless(
            loaded,
            queue,
            n_episodes=args.episodes,
            seed=args.seed,
            no_truncate=args.no_truncate,
        )
    else:
        run_demo(
            loaded,
            queue,
            n_episodes=args.episodes,
            fps=args.fps,
            pause_end_sec=args.pause,
            seed=args.seed,
            no_truncate=args.no_truncate,
        )


if __name__ == "__main__":
    main()
