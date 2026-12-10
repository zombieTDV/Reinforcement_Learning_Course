"""Seeded rollout of either uniform random actions or a fixed policy."""

import gymnasium as gym


def rollouts(env: gym.Env, episodes: int, seed: int, select_action=None):
    env.action_space.seed(seed)
    results = []
    for episode in range(episodes):
        seed_for_episode = seed + episode
        observation, _ = env.reset(seed=seed_for_episode)
        total = 0.0
        steps = 0
        while True:
            action = env.action_space.sample() if select_action is None else select_action(observation)
            observation, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            steps += 1
            if terminated or truncated:
                break
        results.append({
            "episode": episode + 1, "reset_seed": seed_for_episode, "reward": total,
            "steps": steps, "terminated": bool(terminated), "truncated": bool(truncated),
        })
    return results


def evaluate_random(env: gym.Env, episodes: int, seed: int) -> list[float]:
    return [row["reward"] for row in rollouts(env, episodes, seed)]
