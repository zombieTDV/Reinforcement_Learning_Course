"""Demo Pygame HUD cho MountainCar-v0 với 3 chế độ terminated / truncated cấu hình được.

Chế độ hỗ trợ:
  1. default     : Luật gốc Gymnasium (cờ ở x >= +0.50, v >= 0.0, max 200 bước -> Random luôn bị truncated).
  2. relaxed     : Nới lỏng mục tiêu & số bước (kéo cờ xuống x >= -0.35, max 500 bước -> thấy rõ terminated THẮNG).
  3. no_truncate : Bỏ hẳn TimeLimit (truncated luôn False, xe chạy vượt mốc 200 bước không bị cắt).
  4. all         : Chạy lần lượt 3 chế độ (default -> relaxed -> no_truncate), mỗi chế độ N_EPISODES ván.

Cách chạy (từ thư mục gốc repo):
    python labs/lab1_rl_foundations/legacy/demo/demo_mountain_car_hud_config_terminate.py
    python -m labs.lab1_rl_foundations.legacy.demo.demo_mountain_car_hud_config_terminate --mode all --episodes 3
    python -m labs.lab1_rl_foundations.legacy.demo.demo_mountain_car_hud_config_terminate --mode relaxed --goal-pos -0.35 --max-steps 500
    python -m labs.lab1_rl_foundations.legacy.demo.demo_mountain_car_hud_config_terminate --mode no_truncate --episodes 1
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import time

import gymnasium as gym

# ============================================================================
# CẤU HÌNH NHANH (có thể sửa trực tiếp tại đây hoặc ghi đè bằng tham số CLI)
# ============================================================================
MODE = "all"                  # "default" | "relaxed" | "no_truncate" | "all"
N_EPISODES = 3                # Số episode cho mỗi chế độ (0 = chạy vô hạn tới khi nhấn ESC)
FPS = 30                      # Tốc độ khung hình hiển thị Pygame
PAUSE_END_SEC = 0.8           # Giữ khung cuối (giây) để dễ nhìn lý do kết thúc trên HUD
SEED: int | None = None       # Đặt số nguyên (vd: 42) nếu muốn tái lập, None = ngẫu nhiên

# Ngưỡng mặc định Gymnasium của MountainCar-v0
DEFAULT_GOAL_POSITION = 0.50  # Vị trí cờ trên đỉnh đồi phải (mặc định +0.50)
DEFAULT_GOAL_VELOCITY = 0.0   # Vận tốc tối thiểu khi chạm cờ (mặc định 0.0)
DEFAULT_MAX_STEPS = 200       # Giới hạn bước truncated mặc định

# Ngưỡng nới lỏng cho chế độ "relaxed" (kéo cờ xuống sườn đồi để Random Agent có thể chạm cờ)
RELAXED_GOAL_POSITION = -0.35 # Cờ vàng trên màn hình cũng tự dịch xuống x = -0.35
RELAXED_GOAL_VELOCITY = 0.0
RELAXED_MAX_STEPS = 500       # Nới giới hạn bước từ 200 lên 500

ACTION_LABELS: dict[int, str] = {
    0: "LEFT (0)",
    1: "NOOP (1)",
    2: "RIGHT (2)",
}


@dataclass(frozen=True)
class MountainCarDemoConfig:
    """Thông số một chế độ chạy demo MountainCar-v0."""

    mode: str
    label: str
    goal_position: float
    goal_velocity: float
    max_steps: int | None  # None = bỏ hoàn toàn TimeLimit (không truncate)


PRESETS: dict[str, MountainCarDemoConfig] = {
    "default": MountainCarDemoConfig(
        mode="default",
        label="DEFAULT (Mac dinh Gym)",
        goal_position=DEFAULT_GOAL_POSITION,
        goal_velocity=DEFAULT_GOAL_VELOCITY,
        max_steps=DEFAULT_MAX_STEPS,
    ),
    "relaxed": MountainCarDemoConfig(
        mode="relaxed",
        label="RELAXED (Noi long muc tieu & buoc)",
        goal_position=RELAXED_GOAL_POSITION,
        goal_velocity=RELAXED_GOAL_VELOCITY,
        max_steps=RELAXED_MAX_STEPS,
    ),
    "no_truncate": MountainCarDemoConfig(
        mode="no_truncate",
        label="NO TRUNCATE (Bo gioi han 200 buoc)",
        goal_position=DEFAULT_GOAL_POSITION,
        goal_velocity=DEFAULT_GOAL_VELOCITY,
        max_steps=None,
    ),
}

MODE_ORDER = ("default", "relaxed", "no_truncate")


def resolve_configs(
    mode: str,
    goal_position: float | None = None,
    goal_velocity: float | None = None,
    max_steps: int | None = None,
    disable_truncate: bool = False,
) -> list[MountainCarDemoConfig]:
    """Tạo danh sách cấu hình cần chạy từ tên mode và các tham số ghi đè tùy chọn."""
    if mode == "all":
        base_list = [PRESETS[name] for name in MODE_ORDER]
    elif mode in PRESETS:
        base_list = [PRESETS[mode]]
    else:
        raise ValueError(f"Mode không hợp lệ: {mode!r}. Chọn trong {(*MODE_ORDER, 'all')}.")

    has_override = any(
        val is not None for val in (goal_position, goal_velocity, max_steps)
    ) or disable_truncate
    if not has_override:
        return base_list

    resolved: list[MountainCarDemoConfig] = []
    for cfg in base_list:
        new_max_steps = cfg.max_steps
        if disable_truncate or (max_steps is not None and max_steps < 0):
            new_max_steps = None
        elif max_steps is not None:
            new_max_steps = max_steps

        resolved.append(
            MountainCarDemoConfig(
                mode=cfg.mode,
                label=f"{cfg.label} [Custom]",
                goal_position=(
                    cfg.goal_position if goal_position is None else float(goal_position)
                ),
                goal_velocity=(
                    cfg.goal_velocity if goal_velocity is None else float(goal_velocity)
                ),
                max_steps=new_max_steps,
            )
        )
    return resolved


def build_env(cfg: MountainCarDemoConfig, render_mode: str | None = "rgb_array") -> gym.Env:
    """Khởi tạo MountainCar-v0 với vị trí đích (terminated) và TimeLimit (truncated) theo cấu hình.

    Lưu ý quan trọng của Gymnasium:
      - Truyền ``max_episode_steps=-1`` để gỡ hoàn toàn wrapper TimeLimit (bỏ truncate).
      - Gán ``env.unwrapped.goal_position`` sẽ đồng thời dời lá cờ vàng trên đồ họa render.
    """
    gym_max_steps = -1 if cfg.max_steps is None else int(cfg.max_steps)
    env = gym.make(
        "MountainCar-v0",
        render_mode=render_mode,
        goal_velocity=cfg.goal_velocity,
        max_episode_steps=gym_max_steps,
    )
    env.unwrapped.goal_position = cfg.goal_position
    return env


def get_end_reason(
    terminated: bool, truncated: bool, cfg: MountainCarDemoConfig, step_count: int
) -> tuple[str, tuple[int, int, int]]:
    """Trả về chuỗi lý do kết thúc và màu RGB hiển thị trên HUD."""
    if terminated:
        return f"TERMINATED (THANG): cham co x >= {cfg.goal_position:+.2f}", (15, 135, 50)
    if truncated:
        return f"TRUNCATED: het {cfg.max_steps} buoc, chua len dich", (200, 110, 0)
    if cfg.max_steps is None and step_count > DEFAULT_MAX_STEPS:
        return "RUNNING (>200 buoc, KHONG bi truncate - bam [N] de qua van)", (15, 90, 160)
    return "RUNNING (terminated=False, truncated=False)", (20, 120, 40)


def _draw_hud(
    pygame_mod,
    screen,
    font,
    small_font,
    cfg: MountainCarDemoConfig,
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
    action_label = "-" if action is None else ACTION_LABELS.get(int(action), str(action))

    hud_lines = [
        (f"Mode: {cfg.label}", (15, 50, 140)),
        (f"Episode: {ep_str} | Step: {step_count} / {max_str} | Reward: {total_reward:.0f}", (20, 20, 20)),
        (f"Action: {action_label} | Truncate: {'OFF' if cfg.max_steps is None else f'ON ({cfg.max_steps})'}", (20, 20, 20)),
        (f"Car Pos (x): {obs[0]:+.3f}   (win if x >= {cfg.goal_position:+.2f})", (20, 20, 20)),
        (f"Car Vel (v): {obs[1]:+.4f}   (win if v >= {cfg.goal_velocity:+.2f})", (20, 20, 20)),
        (f"Status: {status_text}", status_color),
    ]

    panel = pygame_mod.Surface((width - 16, len(hud_lines) * 21 + 12), pygame_mod.SRCALPHA)
    panel.fill((255, 255, 255, 210))
    screen.blit(panel, (8, 6))

    for idx, (text, color) in enumerate(hud_lines):
        screen.blit(font.render(text, True, color), (14, 12 + idx * 21))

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
    configs: list[MountainCarDemoConfig],
    n_episodes: int = N_EPISODES,
    fps: int = FPS,
    pause_end_sec: float = PAUSE_END_SEC,
    seed: int | None = SEED,
) -> None:
    """Chạy cửa sổ Pygame hiển thị MountainCar-v0 HUD theo danh sách cấu hình."""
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
                f"\n=== MountainCar-v0 | {cfg.label} | "
                f"goal_pos={cfg.goal_position:+.2f} | goal_vel={cfg.goal_velocity:+.2f} | "
                f"max_steps={cfg.max_steps or 'NONE (no truncate)'} | N_EPISODES={n_episodes} ==="
            )
            if cfg.max_steps is None:
                print("  (Mẹo: ở chế độ no_truncate, Random Agent chạy liên tục — nhấn N/Space để sang ván hoặc 1/2/ESC.)")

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
                    pygame.display.set_caption(f"MountainCar-v0 HUD | {cfg.label}")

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
                            print(f"  [Ep {episode}] Bỏ qua thủ công ở bước {step_count} (reward={total_reward:.0f}).")
                            break

                        action = int(env.action_space.sample())
                        obs, reward, terminated, truncated, _ = env.step(action)
                        total_reward += float(reward)
                        step_count += 1

                        status_text, status_color = get_end_reason(
                            terminated, truncated, cfg, step_count
                        )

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
                queue = [PRESETS[switch_mode]]
                cfg_idx = 0
            else:
                cfg_idx += 1
    finally:
        pygame.quit()


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh để chuyển nhanh chế độ hoặc chỉnh ngưỡng."""
    parser = argparse.ArgumentParser(
        description="Demo MountainCar-v0 với HUD và cấu hình terminated / truncated."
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
    parser.add_argument(
        "--goal-pos",
        type=float,
        default=None,
        help="Ghi đè vị trí cờ đích (mặc định 0.50; vd -0.35 để nới lỏng).",
    )
    parser.add_argument(
        "--goal-vel",
        type=float,
        default=None,
        help="Ghi đè vận tốc đích tối thiểu (mặc định 0.0).",
    )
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
        goal_position=args.goal_pos,
        goal_velocity=args.goal_vel,
        max_steps=args.max_steps,
        disable_truncate=args.no_truncate,
    )
    run_demo(configs=configs, n_episodes=args.episodes, fps=args.fps, seed=args.seed)


if __name__ == "__main__":
    main()
