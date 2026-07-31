import argparse
import os

import dill
import gymnasium as gym
import gym_sailing  # noqa: F401  (registers SailboatDiscrete-v0)
import matplotlib.pyplot as plt
import numpy as np


def run_episode(model, env, seed: int) -> dict:
    observation, info = env.reset(seed=seed)
    state = model.r(observation)

    steps = 0
    total_reward = 0.0
    terminated = truncated = False

    while not (terminated or truncated):
        action = model.predict(state, in_training=False)
        observation, reward, terminated, truncated, info = env.step(action)
        state = model.r(observation)
        steps += 1
        total_reward += reward

    if truncated:
        outcome = "timeout"
    elif info["distance2target"] < env.unwrapped.TARGET_RAD:
        outcome = "success"
    else:
        outcome = "crash"

    return {"steps": steps, "total_reward": total_reward, "outcome": outcome}


def benchmark_model(model_path: str, episodes: int, base_seed: int) -> dict:
    with open(model_path, "rb") as f:
        print(model_path)
        model = dill.load(f)

    env = gym.make("SailboatDiscrete-v0")
    model.env = env

    episode_results = [
        run_episode(model, env, base_seed + i) for i in range(episodes)
    ]
    env.close()

    steps = np.array([r["steps"] for r in episode_results])
    total_reward = np.array([r["total_reward"] for r in episode_results])
    outcomes = [r["outcome"] for r in episode_results]

    return {
        "name": os.path.basename(model_path),
        "steps": steps,
        "total_reward": total_reward,
        "reward_per_step": total_reward / steps,
        "success_rate": outcomes.count("success") / episodes,
        "crash_rate": outcomes.count("crash") / episodes,
        "timeout_rate": outcomes.count("timeout") / episodes,
    }


def print_summary(results: list[dict]) -> None:
    header = f"{'model':<25}{'steps':>12}{'reward':>14}{'reward/step':>14}{'success':>10}{'crash':>10}{'timeout':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['name']:<25}"
            f"{r['steps'].mean():>8.1f}±{r['steps'].std():<3.0f}"
            f"{r['total_reward'].mean():>10.1f}±{r['total_reward'].std():<3.0f}"
            f"{r['reward_per_step'].mean():>14.3f}"
            f"{r['success_rate']:>10.0%}"
            f"{r['crash_rate']:>10.0%}"
            f"{r['timeout_rate']:>10.0%}"
        )


def plot_results(results: list[dict], out_path: str) -> None:
    names = [r["name"] for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    axes[0, 0].boxplot([r["steps"] for r in results], tick_labels=names)
    axes[0, 0].set_ylabel("steps per episode")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].boxplot([r["total_reward"] for r in results], tick_labels=names)
    axes[0, 1].set_ylabel("total reward per episode")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].boxplot([r["reward_per_step"] for r in results], tick_labels=names)
    axes[1, 0].set_ylabel("reward per step")
    axes[1, 0].grid(alpha=0.3)

    x = np.arange(len(results))
    width = 0.6
    success = [r["success_rate"] for r in results]
    crash = [r["crash_rate"] for r in results]
    timeout = [r["timeout_rate"] for r in results]
    axes[1, 1].bar(x, success, width, label="success", color="tab:green")
    axes[1, 1].bar(x, crash, width, bottom=success, label="crash", color="tab:red")
    axes[1, 1].bar(
        x,
        timeout,
        width,
        bottom=np.array(success) + np.array(crash),
        label="timeout",
        color="tab:gray",
    )
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(names)
    axes[1, 1].set_ylabel("episode outcome")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    for ax in axes.flat:
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Model benchmark")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark trained models over many episodes.")
    parser.add_argument("models", nargs="+", help="paths to .dill model files")
    parser.add_argument("--episodes", type=int, default=100, help="episodes per model")
    parser.add_argument("--seed", type=int, default=1000, help="base seed (same seeds reused per model)")
    parser.add_argument("--out", default="benchmark.png", help="output plot path")
    args = parser.parse_args()

    results = [
        benchmark_model(path, args.episodes, args.seed) for path in args.models
    ]

    print_summary(results)
    plot_results(results, args.out)


if __name__ == "__main__":
    main()
