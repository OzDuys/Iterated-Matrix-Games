"""
Train a PPO agent on an iterated matrix game (default: Prisoner's Dilemma).

Usage:
    python train.py                              # train vs tit_for_tat
    python train.py --opponent always_defect      # train vs always_defect
    python train.py --game chicken                # use Chicken payoff matrix
    python train.py --timesteps 200000            # longer training
"""

import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from env import MatrixGameEnv, IPD_PAYOFF, CHICKEN_PAYOFF, STAG_HUNT_PAYOFF

GAMES = {
    "ipd": IPD_PAYOFF,
    "chicken": CHICKEN_PAYOFF,
    "stag_hunt": STAG_HUNT_PAYOFF,
}


def main():
    parser = argparse.ArgumentParser(description="Train RL agent on iterated matrix games")
    parser.add_argument("--game", type=str, default="ipd", choices=GAMES.keys())
    parser.add_argument("--opponent", type=str, default="tit_for_tat",
                        choices=["always_cooperate", "always_defect", "tit_for_tat", "random", "tit_for_two_tats"])
    parser.add_argument("--memory", type=int, default=10, help="How many past rounds the agent observes")
    parser.add_argument("--rounds", type=int, default=100, help="Rounds per episode")
    parser.add_argument("--timesteps", type=int, default=100_000, help="Total training timesteps")
    parser.add_argument("--save", type=str, default="ppo_matrix_game", help="Model save name")
    args = parser.parse_args()

    payoff = GAMES[args.game]

    env = make_vec_env(
        MatrixGameEnv,
        n_envs=4,
        env_kwargs=dict(
            payoff_matrix=payoff,
            opponent_strategy=args.opponent,
            memory_length=args.memory,
            max_rounds=args.rounds,
        ),
    )

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,
    )

    print(f"\nTraining PPO on {args.game.upper()} vs {args.opponent}")
    print(f"  memory_length={args.memory}, rounds/episode={args.rounds}")
    print(f"  total_timesteps={args.timesteps}\n")

    model.learn(total_timesteps=args.timesteps)
    model.save(args.save)
    print(f"\nModel saved to {args.save}.zip")


if __name__ == "__main__":
    main()
