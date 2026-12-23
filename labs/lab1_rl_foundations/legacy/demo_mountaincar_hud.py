"""Interactive Pygame HUD demo for Gymnasium MountainCar-v0 (Lab 1 Phase 1 visual inspection).

Usage:
    python -m labs.lab1_rl_foundations.legacy.demo_mountaincar_hud
"""

from __future__ import annotations

import gymnasium as gym

ACTION_LABELS: dict[int, str] = {
    0: "LEFT (0)",
    1: "NOOP (1)",
    2: "RIGHT (2)",
}


def main() -> None:
    """Launch a 30-FPS Pygame window showing live MountainCar-v0 state, action, and reward HUD."""
    import pygame  # Local import keeps module importable in headless CI environments.

    env = gym.make("MountainCar-v0", render_mode="rgb_array")
    max_steps = env.spec.max_episode_steps

    print("State / Observation space:", env.observation_space)
    print("Action space:", env.action_space)
    print("Max steps / episode:", max_steps)

    obs, info = env.reset()

    pygame.init()
    frame = env.render()
    height, width = frame.shape[:2]
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("MountainCar-v0 | Live State HUD")
    font = pygame.font.SysFont("consolas", 18)
    clock = pygame.time.Clock()

    state_space_label = (
        f"{type(env.observation_space).__name__}"
        f"(shape={env.observation_space.shape}, {env.observation_space.dtype})"
    )

    episode = 1
    total_reward = 0.0
    step_count = 0
    running = True

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False

            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += float(reward)
            step_count += 1

            frame = env.render()
            surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
            screen.blit(surface, (0, 0))

            action_label = ACTION_LABELS.get(int(action), str(action))
            hud_lines = [
                f"Episode: {episode} | Step: {step_count}/{max_steps} | Total Reward: {total_reward:.0f}",
                f"State/Obs Space: {state_space_label}",
                f"Action Space: {env.action_space} | Action: {action_label}",
                f"Car Pos (x): {obs[0]:+.3f}   (thang neu x >= 0.500)",
                f"Car Vel (v): {obs[1]:+.4f}",
            ]
            for idx, text in enumerate(hud_lines):
                text_surface = font.render(text, True, (20, 20, 20))
                screen.blit(text_surface, (10, 10 + idx * 22))

            pygame.display.flip()
            clock.tick(30)

            if terminated or truncated:
                reason = (
                    "terminated (THANG: len toi co x >= 0.5)"
                    if terminated
                    else f"truncated (het {max_steps} buoc, chua len dinh)"
                )
                print(
                    f"[Episode {episode}] Kết thúc sau {step_count} bước | "
                    f"Lý do: {reason} | Tổng reward: {total_reward:.0f}"
                )
                print("  Info cuối ván:", info)

                obs, info = env.reset()
                episode += 1
                total_reward = 0.0
                step_count = 0
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
