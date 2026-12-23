"""Interactive Pygame HUD demo for Gymnasium CartPole-v1 (Lab 1 Phase 1 visual inspection).

Usage:
    python -m labs.lab1_rl_foundations.legacy.demo_cartpole_hud
"""

from __future__ import annotations

import gymnasium as gym


def main() -> None:
    """Launch a 30-FPS Pygame window showing live CartPole-v1 state, action, and reward HUD."""
    import pygame  # Local import keeps module importable in headless CI environments.

    env = gym.make("CartPole-v1", render_mode="rgb_array")

    print("State / Observation space:", env.observation_space)
    print("Action space:", env.action_space)
    print("Max steps / episode:", env.spec.max_episode_steps)

    obs, info = env.reset()

    pygame.init()
    frame = env.render()
    height, width = frame.shape[:2]
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("CartPole-v1 | Live State HUD")
    font = pygame.font.SysFont("consolas", 18)
    clock = pygame.time.Clock()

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

            action_label = "LEFT (0)" if action == 0 else "RIGHT (1)"
            hud_lines = [
                f"Episode: {episode} | Step: {step_count} | Total Reward: {total_reward:.0f}",
                f"Action Space: {env.action_space} | Action: {action_label}",
                f"Cart Pos (x): {obs[0]:+.3f}   (thua neu |x| > 2.4)",
                f"Cart Vel (v): {obs[1]:+.3f}",
                f"Pole Ang (a): {obs[2]:+.3f} rad (thua neu |a| > 0.2095)",
                f"Pole Vel (w): {obs[3]:+.3f}",
            ]
            for idx, text in enumerate(hud_lines):
                text_surface = font.render(text, True, (20, 20, 20))
                screen.blit(text_surface, (10, 10 + idx * 22))

            pygame.display.flip()
            clock.tick(30)

            if terminated or truncated:
                reason = "terminated (luật game)" if terminated else "truncated (hết 500 bước)"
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
