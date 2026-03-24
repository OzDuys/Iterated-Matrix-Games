"""
Evaluate a trained agent and visualize its learned policy.

Shows:
  1. Per-round actions over a full episode (cooperation vs defection timeline)
  2. Cooperation rate over time
  3. Cumulative reward curve
  4. Summary statistics

Usage:
    python evaluate.py                                        # defaults
    python evaluate.py --model ppo_matrix_game --opponent tit_for_tat
    python evaluate.py --game chicken --opponent always_defect
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from env import MatrixGameEnv, GAMES


GAMES_MAP = {
    "ipd": "IPD_PAYOFF",
    "chicken": "CHICKEN_PAYOFF",
    "stag_hunt": "STAG_HUNT_PAYOFF",
}

# Re-import payoff matrices by name
from env import IPD_PAYOFF, CHICKEN_PAYOFF, STAG_HUNT_PAYOFF
GAMES = {
    "ipd": IPD_PAYOFF,
    "chicken": CHICKEN_PAYOFF,
    "stag_hunt": STAG_HUNT_PAYOFF,
}


def run_episode(model, env):
    obs, _ = env.reset()
    agent_actions = []
    opp_actions = []
    rewards = []
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        agent_actions.append(int(action))
        opp_actions.append(env.history_opp[-1])
        rewards.append(reward)
        done = terminated or truncated

    return agent_actions, opp_actions, rewards


def plot_episode(agent_actions, opp_actions, rewards, game_name, opponent_name):
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(f"{game_name.upper()} — Agent vs {opponent_name}", fontsize=14)
    rounds = np.arange(1, len(agent_actions) + 1)

    # 1. Action timeline
    ax = axes[0]
    ax.step(rounds, agent_actions, where="mid", label="Agent", linewidth=1.5)
    ax.step(rounds, opp_actions, where="mid", label="Opponent", linewidth=1.5, alpha=0.7)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Cooperate", "Defect"])
    ax.set_ylabel("Action")
    ax.legend(loc="upper right")
    ax.set_title("Actions per Round")

    # 2. Cooperation rate (rolling)
    ax = axes[1]
    window = 10
    coop = np.array([1 - a for a in agent_actions], dtype=float)
    if len(coop) >= window:
        rolling = np.convolve(coop, np.ones(window) / window, mode="valid")
        ax.plot(rounds[window - 1:], rolling, label=f"Agent coop rate ({window}-round avg)")
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Cooperation Rate")
    ax.legend(loc="upper right")

    # 3. Cumulative reward
    ax = axes[2]
    ax.plot(rounds, np.cumsum(rewards), label="Cumulative Reward")
    ax.set_xlabel("Round")
    ax.set_ylabel("Cumulative Reward")
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(f"eval_{game_name}_{opponent_name}.png", dpi=150)
    print(f"Plot saved to eval_{game_name}_{opponent_name}.png")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained agent")
    parser.add_argument("--model", type=str, default="ppo_matrix_game", help="Path to saved model (without .zip)")
    parser.add_argument("--game", type=str, default="ipd", choices=GAMES.keys())
    parser.add_argument("--opponent", type=str, default="tit_for_tat")
    parser.add_argument("--memory", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to evaluate")
    args = parser.parse_args()

    payoff = GAMES[args.game]
    env = MatrixGameEnv(
        payoff_matrix=payoff,
        opponent_strategy=args.opponent,
        memory_length=args.memory,
        max_rounds=args.rounds,
    )

    model = PPO.load(args.model)

    print(f"\nEvaluating {args.model} on {args.game.upper()} vs {args.opponent}")
    print(f"  Running {args.episodes} episodes of {args.rounds} rounds\n")

    all_coop_rates = []
    all_rewards = []

    for ep in range(args.episodes):
        agent_actions, opp_actions, rewards = run_episode(model, env)
        coop_rate = 1.0 - np.mean(agent_actions)
        total_reward = sum(rewards)
        all_coop_rates.append(coop_rate)
        all_rewards.append(total_reward)
        print(f"  Episode {ep+1}: coop_rate={coop_rate:.2f}, total_reward={total_reward:.0f}")

    print(f"\n  Mean coop_rate: {np.mean(all_coop_rates):.2f} +/- {np.std(all_coop_rates):.2f}")
    print(f"  Mean reward:    {np.mean(all_rewards):.0f} +/- {np.std(all_rewards):.0f}")

    # Plot the last episode
    plot_episode(agent_actions, opp_actions, rewards, args.game, args.opponent)


if __name__ == "__main__":
    main()
