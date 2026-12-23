"""Seeded rollout of either uniform random actions or a fixed policy."""

import gymnasium as gym


def rollouts(env: gym.Env, episodes: int, seed: int, select_action=None, *,
             first_episode_trace: list[dict] | None = None):
    env.action_space.seed(seed)
    results = []
    for episode in range(episodes):
        seed_for_episode = seed + episode
        observation, _ = env.reset(seed=seed_for_episode)
        total = 0.0
        steps = 0
        trace = first_episode_trace if episode == 0 else None
        while True:
            action = env.action_space.sample() if select_action is None else select_action(observation)
            if trace is not None:
                observation_before = observation.tolist()
            observation, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            steps += 1
            if trace is not None:
                trace.append({
                    "step": steps,
                    "observation": observation_before,
                    "action": int(action),
                    "reward": float(reward),
                    "next_observation": observation.tolist(),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                })
            if terminated or truncated:
                break
        results.append({
            "episode": episode + 1, "reset_seed": seed_for_episode, "reward": total,
            "steps": steps, "terminated": bool(terminated), "truncated": bool(truncated),
        })
    return results


def evaluate_random(env: gym.Env, episodes: int, seed: int) -> list[float]:
    return [row["reward"] for row in rollouts(env, episodes, seed)]
