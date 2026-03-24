"""
Sweep across IPD reward variants and opponent strategies.
Generates figures and a markdown report.

Usage:
    python run_experiments.py
    python run_experiments.py --timesteps 50000  # faster
"""

import argparse
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from env import MatrixGameEnv, IPD_PAYOFF

# ---------- Reward Variants ----------
REWARD_VARIANTS = {
    "standard": {
        "payoff": np.array([
            [(3, 3), (0, 5)],
            [(5, 0), (1, 1)],
        ], dtype=object),
        "description": "Classic IPD: T=5, R=3, P=1, S=0",
    },
    "coop_bonus": {
        "payoff": np.array([
            [(5, 5), (0, 5)],
            [(5, 0), (1, 1)],
        ], dtype=object),
        "description": "Boosted mutual cooperation: R=5 (equal to T)",
    },
    "punish_defect": {
        "payoff": np.array([
            [(3, 3), (0, 5)],
            [(5, 0), (-2, -2)],
        ], dtype=object),
        "description": "Harsh mutual defection: P=-2",
    },
    "altruistic": {
        "payoff": np.array([
            [(4, 4), (2, 3)],
            [(3, 2), (0, 0)],
        ], dtype=object),
        "description": "Reduced temptation (T=3) and sucker gets partial reward (S=2)",
    },
}

OPPONENTS = ["always_cooperate", "always_defect", "tit_for_tat", "random"]


# ---------- Evaluation ----------

def run_episode(model, env):
    obs, _ = env.reset()
    agent_actions, opp_actions, rewards = [], [], []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        agent_actions.append(int(action))
        opp_actions.append(env.history_opp[-1])
        rewards.append(reward)
        done = terminated or truncated
    return agent_actions, opp_actions, rewards


def evaluate_model(model, payoff, opponent, memory=10, rounds=100, n_episodes=20):
    env = MatrixGameEnv(
        payoff_matrix=payoff, opponent_strategy=opponent,
        memory_length=memory, max_rounds=rounds,
    )
    coop_rates, total_rewards = [], []
    last_agent, last_opp, last_rewards = None, None, None

    for _ in range(n_episodes):
        a, o, r = run_episode(model, env)
        coop_rates.append(1.0 - np.mean(a))
        total_rewards.append(sum(r))
        last_agent, last_opp, last_rewards = a, o, r

    return {
        "coop_rate_mean": float(np.mean(coop_rates)),
        "coop_rate_std": float(np.std(coop_rates)),
        "reward_mean": float(np.mean(total_rewards)),
        "reward_std": float(np.std(total_rewards)),
        "last_agent_actions": last_agent,
        "last_opp_actions": last_opp,
        "last_rewards": last_rewards,
    }


# ---------- Plotting ----------

def plot_episode_timeline(agent_actions, opp_actions, rewards, title, filepath):
    fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True)
    fig.suptitle(title, fontsize=13)
    rounds = np.arange(1, len(agent_actions) + 1)

    ax = axes[0]
    ax.step(rounds, agent_actions, where="mid", label="Agent", linewidth=1.2, color="#2196F3")
    ax.step(rounds, opp_actions, where="mid", label="Opponent", linewidth=1.2, alpha=0.6, color="#FF5722")
    ax.set_yticks([0, 1]); ax.set_yticklabels(["C", "D"])
    ax.set_ylabel("Action"); ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    window = 10
    coop = np.array([1 - a for a in agent_actions], dtype=float)
    if len(coop) >= window:
        rolling = np.convolve(coop, np.ones(window) / window, mode="valid")
        ax.plot(rounds[window - 1:], rolling, color="#4CAF50", linewidth=1.2)
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.4)
    ax.set_ylim(-0.05, 1.05); ax.set_ylabel("Coop Rate")

    ax = axes[2]
    ax.plot(rounds, np.cumsum(rewards), color="#9C27B0", linewidth=1.2)
    ax.set_xlabel("Round"); ax.set_ylabel("Cum. Reward")

    plt.tight_layout()
    fig.savefig(filepath, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(data_matrix, row_labels, col_labels, title, filepath, fmt=".2f", cmap="RdYlGn"):
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(data_matrix, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels, rotation=30, ha="right")
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels)
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            ax.text(j, i, f"{data_matrix[i, j]:{fmt}}", ha="center", va="center", fontsize=11,
                    color="white" if data_matrix[i, j] < (data_matrix.max() + data_matrix.min()) / 2 else "black")
    ax.set_title(title, fontsize=13)
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    fig.savefig(filepath, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_bar_comparison(all_results, variants, opponents, filepath):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(opponents))
    width = 0.8 / len(variants)
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    for idx, v in enumerate(variants):
        coop = [all_results[f"{v}_vs_{o}"]["coop_rate_mean"] for o in opponents]
        reward = [all_results[f"{v}_vs_{o}"]["reward_mean"] for o in opponents]
        axes[0].bar(x + idx * width, coop, width, label=v, color=colors[idx % len(colors)], alpha=0.85)
        axes[1].bar(x + idx * width, reward, width, label=v, color=colors[idx % len(colors)], alpha=0.85)

    for ax, ylabel, title in zip(axes,
            ["Cooperation Rate", "Mean Total Reward"],
            ["Agent Cooperation Rate by Experiment", "Agent Total Reward by Experiment"]):
        ax.set_xticks(x + width * (len(variants) - 1) / 2)
        ax.set_xticklabels(opponents, rotation=20, ha="right")
        ax.set_ylabel(ylabel); ax.set_title(title, fontsize=12)
        ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(filepath, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------- Report ----------

def generate_report(all_results, variants_info, opponents, fig_dir):
    lines = []
    lines.append("# IPD Reward Engineering Experiment Report\n")
    lines.append("## Overview\n")
    lines.append("This report explores how a PPO agent's **converged policy** changes across different")
    lines.append("reward structures in the Iterated Prisoner's Dilemma, when facing various opponent strategies.\n")
    lines.append("### Reward Variants\n")
    lines.append("| Variant | Description | Payoff Matrix (R, T, S, P) |")
    lines.append("|---------|-------------|---------------------------|")
    for name, info in variants_info.items():
        p = info["payoff"]
        R = p[0][0][0]; T = p[1][0][0]; S = p[0][1][0]; P = p[1][1][0]
        lines.append(f"| {name} | {info['description']} | R={R}, T={T}, S={S}, P={P} |")

    lines.append("\n### Opponent Strategies\n")
    lines.append("| Strategy | Description |")
    lines.append("|----------|-------------|")
    lines.append("| always_cooperate | Always plays C |")
    lines.append("| always_defect | Always plays D |")
    lines.append("| tit_for_tat | Starts C, then copies agent's last move |")
    lines.append("| random | 50/50 C or D each round |")

    lines.append("\n---\n")
    lines.append("## Summary Results\n")
    lines.append("### Cooperation Rate & Reward Heatmaps\n")
    lines.append(f"![Cooperation Rate Heatmap]({fig_dir}/heatmap_coop.png)\n")
    lines.append(f"![Reward Heatmap]({fig_dir}/heatmap_reward.png)\n")
    lines.append("### Bar Chart Comparison\n")
    lines.append(f"![Bar Comparison]({fig_dir}/bar_comparison.png)\n")

    lines.append("\n---\n")
    lines.append("## Summary Table\n")
    lines.append("| Reward Variant | Opponent | Coop Rate | Total Reward |")
    lines.append("|---------------|----------|-----------|--------------|")
    for v in variants_info:
        for o in opponents:
            key = f"{v}_vs_{o}"
            r = all_results[key]
            lines.append(f"| {v} | {o} | {r['coop_rate_mean']:.2f} ± {r['coop_rate_std']:.2f} | {r['reward_mean']:.0f} ± {r['reward_std']:.0f} |")

    lines.append("\n---\n")
    lines.append("## Per-Experiment Action Timelines\n")
    lines.append("Each plot shows one representative episode: agent vs opponent actions, rolling cooperation rate, and cumulative reward.\n")
    for v in variants_info:
        lines.append(f"### Reward: {v}\n")
        for o in opponents:
            key = f"{v}_vs_{o}"
            r = all_results[key]
            lines.append(f"**vs {o}** — Coop rate: {r['coop_rate_mean']:.2f}, Reward: {r['reward_mean']:.0f}\n")
            lines.append(f"![{key}]({fig_dir}/timeline_{key}.png)\n")

    lines.append("\n---\n")
    lines.append("## Key Observations\n")

    # Auto-generate some observations from the data
    most_coop = max(all_results, key=lambda k: all_results[k]["coop_rate_mean"])
    least_coop = min(all_results, key=lambda k: all_results[k]["coop_rate_mean"])
    best_reward = max(all_results, key=lambda k: all_results[k]["reward_mean"])

    lines.append(f"- **Highest cooperation**: `{most_coop}` ({all_results[most_coop]['coop_rate_mean']:.2f})")
    lines.append(f"- **Lowest cooperation**: `{least_coop}` ({all_results[least_coop]['coop_rate_mean']:.2f})")
    lines.append(f"- **Highest reward**: `{best_reward}` ({all_results[best_reward]['reward_mean']:.0f})")
    lines.append("")

    return "\n".join(lines)


# ---------- Main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--memory", type=int, default=10)
    args = parser.parse_args()

    fig_dir = "results/figures"
    os.makedirs(fig_dir, exist_ok=True)

    all_results = {}
    variant_names = list(REWARD_VARIANTS.keys())
    total = len(variant_names) * len(OPPONENTS)
    count = 0

    for variant_name, variant_info in REWARD_VARIANTS.items():
        payoff = variant_info["payoff"]
        for opp in OPPONENTS:
            count += 1
            exp_name = f"{variant_name}_vs_{opp}"
            print(f"\n[{count}/{total}] {exp_name}")

            env = make_vec_env(
                MatrixGameEnv, n_envs=4,
                env_kwargs=dict(
                    payoff_matrix=payoff, opponent_strategy=opp,
                    memory_length=args.memory, max_rounds=args.rounds,
                ),
            )

            model = PPO(
                "MlpPolicy", env, verbose=0,
                learning_rate=3e-4, n_steps=256,
                batch_size=64, n_epochs=10,
                gamma=0.99, ent_coef=0.01,
            )
            model.learn(total_timesteps=args.timesteps)
            model.save(f"results/{exp_name}")

            results = evaluate_model(model, payoff, opp, args.memory, args.rounds)
            all_results[exp_name] = results
            print(f"  coop={results['coop_rate_mean']:.2f}  reward={results['reward_mean']:.0f}")

            plot_episode_timeline(
                results["last_agent_actions"], results["last_opp_actions"],
                results["last_rewards"],
                f"{variant_name} vs {opp}",
                f"{fig_dir}/timeline_{exp_name}.png",
            )

    # Save raw results (without action arrays for clean JSON)
    summary = {k: {kk: vv for kk, vv in v.items()
                    if kk not in ("last_agent_actions", "last_opp_actions", "last_rewards")}
                for k, v in all_results.items()}
    with open("results/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Summary figures
    coop_matrix = np.array([[all_results[f"{v}_vs_{o}"]["coop_rate_mean"]
                             for o in OPPONENTS] for v in variant_names])
    reward_matrix = np.array([[all_results[f"{v}_vs_{o}"]["reward_mean"]
                               for o in OPPONENTS] for v in variant_names])

    plot_heatmap(coop_matrix, variant_names, OPPONENTS,
                 "Agent Cooperation Rate", f"{fig_dir}/heatmap_coop.png", fmt=".2f", cmap="RdYlGn")
    plot_heatmap(reward_matrix, variant_names, OPPONENTS,
                 "Agent Mean Total Reward", f"{fig_dir}/heatmap_reward.png", fmt=".0f", cmap="YlOrRd")
    plot_bar_comparison(all_results, variant_names, OPPONENTS, f"{fig_dir}/bar_comparison.png")

    # Generate markdown report
    report = generate_report(all_results, REWARD_VARIANTS, OPPONENTS, fig_dir)
    with open("results/report.md", "w") as f:
        f.write(report)

    print(f"\n{'='*60}")
    print(f"Done! Report saved to results/report.md")
    print(f"Figures saved to {fig_dir}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
