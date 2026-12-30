"""Demo Pygame HUD cho CartPole-v1 với 3 chế độ terminated / truncated cấu hình được.

Chế độ hỗ trợ:
  1. default     : Luật gốc Gymnasium (|theta| <= 12°, |x| <= 2.4, max 500 bước).
  2. relaxed     : Nới lỏng ngưỡng terminated & truncated (|theta| <= 90°, |x| <= 3.6, max 1000 bước).
  3. no_truncate : Bỏ hẳn TimeLimit (truncated luôn False, chỉ dừng khi terminated).
  4. all         : Chạy lần lượt 3 chế độ (default -> relaxed -> no_truncate), mỗi chế độ N_EPISODES ván.

Cách chạy (từ thư mục gốc repo):
    python labs/lab1_rl_foundations/legacy/demo/demo_cartpole_hud_config_terminate.py
    python -m labs.lab1_rl_foundations.legacy.demo.demo_cartpole_hud_config_terminate --mode all --episodes 3
    python -m labs.lab1_rl_foundations.legacy.demo.demo_cartpole_hud_config_terminate --mode relaxed --theta-deg 45 --max-steps 100
    python -m labs.lab1_rl_foundations.legacy.demo.demo_cartpole_hud_config_terminate --mode no_truncate --episodes 2
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import time

import gymnasium as gym

# ============================================================================
# CẤU HÌNH NHANH (có thể sửa trực tiếp tại đây hoặc ghi đè bằng tham số CLI)
# ============================================================================
MODE = "all"                 # "default" | "relaxed" | "no_truncate" | "all"
N_EPISODES = 3               # Số episode cho mỗi chế độ (0 = chạy vô hạn tới khi nhấn ESC)
FPS = 30                     # Tốc độ khung hình hiển thị Pygame
PAUSE_END_SEC = 0.8          # Giữ khung cuối (giây) để dễ nhìn lý do kết thúc trên HUD
SEED: int | None = None      # Đặt số nguyên (vd: 42) nếu muốn tái lập, None = ngẫu nhiên

# Ngưỡng mặc định Gymnasium của CartPole-v1
DEFAULT_THETA_DEG = 12.0     # Góc đổ mặc định (±12°)
DEFAULT_X_LIMIT = 2.4        # Biên đường ray mặc định (±2.4)
DEFAULT_MAX_STEPS = 500      # Giới hạn bước truncated mặc định

# Ngưỡng nới lỏng cho chế độ "relaxed" (thấy rõ gậy đổ nằm ngang & không cắt sớm)
RELAXED_THETA_DEG = 90.0     # Nới góc đổ lên ±90° (gậy ngã nằm ngang mới dừng)
RELAXED_X_LIMIT = 3.6        # Nới đường ray lên ±3.6
RELAXED_MAX_STEPS = 1000     # Nới giới hạn bước lên 1000


@dataclass(frozen=True)
class CartPoleDemoConfig:
    """Thông số một chế độ chạy demo CartPole-v1."""

    mode: str
    label: str
    theta_deg: float
    x_limit: float
    max_steps: int | None  # None = bỏ hoàn toàn TimeLimit (không truncate)


PRESETS: dict[str, CartPoleDemoConfig] = {
    "default": CartPoleDemoConfig(
        mode="default",
        label="DEFAULT (Mac dinh Gym)",
        theta_deg=DEFAULT_THETA_DEG,
        x_limit=DEFAULT_X_LIMIT,
        max_steps=DEFAULT_MAX_STEPS,
    ),
    "relaxed": CartPoleDemoConfig(
        mode="relaxed",
        label="RELAXED (Noi long terminate/truncate)",
        theta_deg=RELAXED_THETA_DEG,
        x_limit=RELAXED_X_LIMIT,
        max_steps=RELAXED_MAX_STEPS,
    ),
    "no_truncate": CartPoleDemoConfig(
        mode="no_truncate",
        label="NO TRUNCATE (Bo gioi han buoc)",
        theta_deg=DEFAULT_THETA_DEG,
        x_limit=DEFAULT_X_LIMIT,
        max_steps=None,
    ),
}

MODE_ORDER = ("default", "relaxed", "no_truncate")


def resolve_configs(
    mode: str,
    theta_deg: float | None = None,
    x_limit: float | None = None,
    max_steps: int | None = None,
    disable_truncate: bool = False,
) -> list[CartPoleDemoConfig]:
    """Tạo danh sách cấu hình cần chạy từ tên mode và các tham số ghi đè tùy chọn."""
    if mode == "all":
        base_list = [PRESETS[name] for name in MODE_ORDER]
    elif mode in PRESETS:
        base_list = [PRESETS[mode]]
    else:
        raise ValueError(f"Mode không hợp lệ: {mode!r}. Chọn trong {(*MODE_ORDER, 'all')}.")

    has_override = any(
        val is not None for val in (theta_deg, x_limit, max_steps)
    ) or disable_truncate
    if not has_override:
        return base_list

    resolved: list[CartPoleDemoConfig] = []
    for cfg in base_list:
        new_max_steps = cfg.max_steps
        if disable_truncate or (max_steps is not None and max_steps < 0):
            new_max_steps = None
        elif max_steps is not None:
            new_max_steps = max_steps

        resolved.append(
            CartPoleDemoConfig(
                mode=cfg.mode,
                label=f"{cfg.label} [Custom]",
                theta_deg=cfg.theta_deg if theta_deg is None else float(theta_deg),
                x_limit=cfg.x_limit if x_limit is None else float(x_limit),
                max_steps=new_max_steps,
            )
        )
    return resolved


def build_env(cfg: CartPoleDemoConfig, render_mode: str | None = "rgb_array") -> gym.Env:
    """Khởi tạo CartPole-v1 với ngưỡng terminated & truncated theo cấu hình.

    Lưu ý quan trọng của Gymnasium:
      - Truyền ``max_episode_steps=-1`` để gỡ hoàn toàn wrapper TimeLimit (bỏ truncate).
      - Truyền số nguyên dương để đặt giới hạn bước truncated mong muốn.
    """
    gym_max_steps = -1 if cfg.max_steps is None else int(cfg.max_steps)
    env = gym.make("CartPole-v1", render_mode=render_mode, max_episode_steps=gym_max_steps)
    env.unwrapped.theta_threshold_radians = math.radians(cfg.theta_deg)
    env.unwrapped.x_threshold = cfg.x_limit
    return env


def get_end_reason(
    obs, terminated: bool, truncated: bool, cfg: CartPoleDemoConfig
) -> tuple[str, tuple[int, int, int]]:
    """Trả về chuỗi lý do kết thúc và màu RGB hiển thị trên HUD."""
    if terminated:
        if abs(float(obs[0])) > cfg.x_limit:
            return f"TERMINATED: xe vuot bien |x| > {cfg.x_limit:.2f}", (190, 30, 30)
        return f"TERMINATED: gay do |a| > {cfg.theta_deg:.1f} deg", (190, 30, 30)
    if truncated:
        return f"TRUNCATED: het gioi han {cfg.max_steps} buoc", (200, 110, 0)
    return "RUNNING (terminated=False, truncated=False)", (20, 120, 40)


def _draw_hud(
    pygame_mod,
    screen,
    font,
    small_font,
    cfg: CartPoleDemoConfig,
    episode: int,
    n_episodes: int,
    step_count: int,
    total_reward: float,
    action: int | None,
    obs,
    status_text: str,
    status_color: tuple[int, int, int],
) -> None:
    """Vẽ bảng thông số HUD rõ nét lên góc trên cửa sổ Pygame."""
    width, height = screen.get_size()
    ep_str = f"{episode}/{n_episodes}" if n_episodes > 0 else f"{episode}/inf"
    max_str = str(cfg.max_steps) if cfg.max_steps is not None else "NONE (no truncate)"
    action_label = "-" if action is None else ("LEFT (0)" if action == 0 else "RIGHT (1)")
    angle_deg = math.degrees(float(obs[2]))

    hud_lines = [
        (f"Mode: {cfg.label}", (15, 50, 140)),
        (f"Episode: {ep_str} | Step: {step_count} / {max_str} | Reward: {total_reward:.0f}", (20, 20, 20)),
        (f"Action: {action_label} | Truncate: {'OFF' if cfg.max_steps is None else f'ON ({cfg.max_steps})'}", (20, 20, 20)),
        (f"Cart Pos (x): {obs[0]:+.3f}   (limit |x| <= {cfg.x_limit:.2f})", (20, 20, 20)),
        (f"Cart Vel (v): {obs[1]:+.3f}", (20, 20, 20)),
        (f"Pole Ang (a): {obs[2]:+.3f} rad ({angle_deg:+.1f} deg)  (limit <= {cfg.theta_deg:.1f} deg)", (20, 20, 20)),
        (f"Pole Vel (w): {obs[3]:+.3f}", (20, 20, 20)),
        (f"Status: {status_text}", status_color),
    ]

    # Nền trắng bán trong suốt giúp chữ luôn rõ khi gậy nghiêng lên trên
    panel = pygame_mod.Surface((width - 16, len(hud_lines) * 21 + 12), pygame_mod.SRCALPHA)
    panel.fill((255, 255, 255, 210))
    screen.blit(panel, (8, 6))

    for idx, (text, color) in enumerate(hud_lines):
        screen.blit(font.render(text, True, color), (14, 12 + idx * 21))

    # Thanh phím tắt ở mép dưới
    hint = "[1] Default  [2] Relaxed  [3] No-Truncate  [N/Space] Next Ep  [R] Reset  [ESC] Quit"
    bar = pygame_mod.Surface((width, 24), pygame_mod.SRCALPHA)
    bar.fill((240, 240, 240, 225))
    screen.blit(bar, (0, height - 24))
    screen.blit(small_font.render(hint, True, (40, 40, 40)), (10, height - 20))


def _close_env_keep_window(env: gym.Env) -> None:
    """Đóng env mà không để Gymnasium gọi pygame.quit() làm tắt cửa sổ khi đổi chế độ."""
    if hasattr(env.unwrapped, "screen"):
        env.unwrapped.screen = None
    env.close()


def run_demo(
    configs: list[CartPoleDemoConfig],
    n_episodes: int = N_EPISODES,
    fps: int = FPS,
    pause_end_sec: float = PAUSE_END_SEC,
    seed: int | None = SEED,
) -> None:
    """Chạy cửa sổ Pygame hiển thị CartPole-v1 HUD theo danh sách cấu hình."""
    import pygame  # Import cục bộ để giữ module sạch khi chạy test headless.

    pygame.init()
    screen = None
    font = pygame.font.SysFont("consolas", 16)
    small_font = pygame.font.SysFont("consolas", 13)
    clock = pygame.time.Clock()

    queue = list(configs)
    cfg_idx = 0
    running = True

    try:
        while running and cfg_idx < len(queue):
            cfg = queue[cfg_idx]
            env = build_env(cfg, render_mode="rgb_array")
            print(
                f"\n=== CartPole-v1 | {cfg.label} | "
                f"theta={cfg.theta_deg}° | x={cfg.x_limit} | "
                f"max_steps={cfg.max_steps or 'NONE (no truncate)'} | N_EPISODES={n_episodes} ==="
            )

            episode = 1
            switch_mode: str | None = None

            try:
                while running and switch_mode is None and (n_episodes == 0 or episode <= n_episodes):
                    ep_seed = None if seed is None else seed + episode - 1
                    obs, _ = env.reset(seed=ep_seed)
                    if ep_seed is not None:
                        env.action_space.seed(ep_seed)

                    if screen is None:
                        frame = env.render()
                        height, width = frame.shape[:2]
                        screen = pygame.display.set_mode((width, height))
                    pygame.display.set_caption(f"CartPole-v1 HUD | {cfg.label}")

                    total_reward = 0.0
                    step_count = 0
                    ep_done = False

                    while running and switch_mode is None and not ep_done:
                        skip_ep = False
                        for event in pygame.event.get():
                            if event.type == pygame.QUIT:
                                running = False
                            elif event.type == pygame.KEYDOWN:
                                if event.key == pygame.K_ESCAPE:
                                    running = False
                                elif event.key == pygame.K_1:
                                    switch_mode = "default"
                                elif event.key == pygame.K_2:
                                    switch_mode = "relaxed"
                                elif event.key == pygame.K_3:
                                    switch_mode = "no_truncate"
                                elif event.key in (pygame.K_n, pygame.K_SPACE):
                                    skip_ep = True
                                elif event.key == pygame.K_r:
                                    switch_mode = cfg.mode

                        if not running or switch_mode is not None:
                            break
                        if skip_ep:
                            print(f"  [Ep {episode}] Bỏ qua thủ công ở bước {step_count}.")
                            break

                        action = int(env.action_space.sample())
                        obs, reward, terminated, truncated, _ = env.step(action)
                        total_reward += float(reward)
                        step_count += 1

                        status_text, status_color = get_end_reason(obs, terminated, truncated, cfg)

                        frame = env.render()
                        screen.blit(pygame.surfarray.make_surface(frame.swapaxes(0, 1)), (0, 0))
                        _draw_hud(
                            pygame, screen, font, small_font, cfg,
                            episode, n_episodes, step_count, total_reward,
                            action, obs, status_text, status_color,
                        )
                        pygame.display.flip()
                        clock.tick(fps)

                        if terminated or truncated:
                            print(
                                f"  [Ep {episode}] {step_count} bước | {status_text} | "
                                f"reward={total_reward:.0f} | terminated={terminated}, truncated={truncated}"
                            )
                            ep_done = True
                            # Giữ khung cuối trong thời gian ngắn để người xem kịp đọc trạng thái
                            end_time = time.monotonic() + max(0.0, pause_end_sec)
                            while running and switch_mode is None and time.monotonic() < end_time:
                                for event in pygame.event.get():
                                    if event.type == pygame.QUIT:
                                        running = False
                                    elif event.type == pygame.KEYDOWN:
                                        if event.key == pygame.K_ESCAPE:
                                            running = False
                                        elif event.key == pygame.K_1:
                                            switch_mode = "default"
                                        elif event.key == pygame.K_2:
                                            switch_mode = "relaxed"
                                        elif event.key == pygame.K_3:
                                            switch_mode = "no_truncate"
                                        elif event.key in (pygame.K_n, pygame.K_SPACE):
                                            end_time = 0.0
                                clock.tick(30)

                    episode += 1
            finally:
                _close_env_keep_window(env)

            if switch_mode is not None:
                # Nhảy trực tiếp sang chế độ người dùng vừa bấm phím 1/2/3/R
                queue = [PRESETS[switch_mode]]
                cfg_idx = 0
            else:
                cfg_idx += 1
    finally:
        pygame.quit()


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh để chuyển nhanh chế độ hoặc chỉnh ngưỡng."""
    parser = argparse.ArgumentParser(
        description="Demo CartPole-v1 với HUD và cấu hình terminated / truncated."
    )
    parser.add_argument(
        "--mode",
        choices=("default", "relaxed", "no_truncate", "all"),
        default=MODE,
        help="Chế độ chạy: default, relaxed, no_truncate, hoặc all (mặc định: all).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=N_EPISODES,
        help="Số episode mỗi chế độ (0 = chạy vô hạn đến khi nhấn ESC).",
    )
    parser.add_argument("--fps", type=int, default=FPS, help="Tốc độ khung hình (FPS).")
    parser.add_argument("--theta-deg", type=float, default=None, help="Ghi đè góc đổ tối đa (độ).")
    parser.add_argument("--x-limit", type=float, default=None, help="Ghi đè biên vị trí xe |x|.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Ghi đè giới hạn bước truncated (-1 để bỏ hoàn toàn truncate).",
    )
    parser.add_argument(
        "--no-truncate",
        action="store_true",
        help="Tắt hoàn toàn TimeLimit (truncated luôn False).",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Seed cố định (tùy chọn).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configs = resolve_configs(
        mode=args.mode,
        theta_deg=args.theta_deg,
        x_limit=args.x_limit,
        max_steps=args.max_steps,
        disable_truncate=args.no_truncate,
    )
    run_demo(configs=configs, n_episodes=args.episodes, fps=args.fps, seed=args.seed)


if __name__ == "__main__":
    main()
