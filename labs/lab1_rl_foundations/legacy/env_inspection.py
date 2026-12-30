"""Read runtime Gymnasium spaces and document the rules of the two tasks."""

import argparse
import json

import gymnasium as gym

ENVIRONMENTS = ("CartPole-v1", "MountainCar-v0")


def inspect_environment(env, name):
    base = env.unwrapped
    if name == "CartPole-v1":
        coordinates = ["cart position", "cart velocity", "pole angle", "pole angular velocity"]
        actions = ["push left", "push right"]
        reward = "+1 per step, including the failure step"
        termination = f"|cart position| > {base.x_threshold:g} or |pole angle| > 12 degrees"
    elif name == "MountainCar-v0":
        coordinates = ["car position", "car velocity"]
        actions = ["accelerate left", "coast", "accelerate right"]
        reward = "-1 per step, including the step that reaches the goal"
        termination = (
            f"position >= {base.goal_position:g} and velocity >= {base.goal_velocity:g}"
        )
    else:
        raise ValueError(f"Unsupported environment: {name}")
    return {
        "environment": name,
        "observation_space": str(env.observation_space),
        "observation_dimensions": len(coordinates),
        "state_type": "continuous",
        "observation_coordinates": coordinates,
        "action_space": str(env.action_space),
        "action_type": "discrete",
        "actions": actions,
        "reward": reward,
        "terminated": termination,
        "truncated": f"TimeLimit at {env.spec.max_episode_steps} steps",
    }


def inspect(name):
    with gym.make(name) as env:
        return inspect_environment(env, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=ENVIRONMENTS)
    args = parser.parse_args()
    for name in (args.env,) if args.env else ENVIRONMENTS:
        print(json.dumps(inspect(name), indent=2))


if __name__ == "__main__":
    main()
