"""
Generic matrix game environment for Gymnasium.
Supports any 2-player symmetric matrix game (IPD, Chicken, Stag Hunt, etc.)
via a payoff matrix. The agent plays against a configurable opponent strategy.

Observation: single flat vector of the last `memory_length` rounds.
Each round is encoded as [agent_action, opponent_action] (one-hot or raw).
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


# ---------- Payoff Matrices ----------
# Format: payoff_matrix[agent_action][opponent_action] = (agent_reward, opponent_reward)

IPD_PAYOFF = np.array([
    # Opponent cooperates (0)  |  Opponent defects (1)
    [(3, 3), (0, 5)],  # Agent cooperates (0)
    [(5, 0), (1, 1)],  # Agent defects (1)
], dtype=object)

CHICKEN_PAYOFF = np.array([
    [(3, 3), (1, 5)],  # Swerve
    [(5, 1), (0, 0)],  # Straight
], dtype=object)

STAG_HUNT_PAYOFF = np.array([
    [(4, 4), (0, 3)],  # Stag
    [(3, 0), (2, 2)],  # Hare
], dtype=object)


# ---------- Opponent Strategies ----------

def always_cooperate(history_agent, history_opp):
    return 0

def always_defect(history_agent, history_opp):
    return 1

def tit_for_tat(history_agent, history_opp):
    if len(history_agent) == 0:
        return 0  # cooperate first
    return history_agent[-1]  # copy opponent's last move (from opp's perspective, agent's move)

def random_strategy(history_agent, history_opp):
    return np.random.randint(2)

def tit_for_two_tats(history_agent, history_opp):
    if len(history_agent) < 2:
        return 0
    if history_agent[-1] == 1 and history_agent[-2] == 1:
        return 1
    return 0

OPPONENT_STRATEGIES = {
    "always_cooperate": always_cooperate,
    "always_defect": always_defect,
    "tit_for_tat": tit_for_tat,
    "random": random_strategy,
    "tit_for_two_tats": tit_for_two_tats,
}


# ---------- Environment ----------

class MatrixGameEnv(gym.Env):
    """
    Iterated matrix game environment.

    Args:
        payoff_matrix: np.array of shape (n_actions, n_actions) with tuple entries (agent_r, opp_r)
        opponent_strategy: str or callable
        memory_length: how many past rounds the agent can observe
        max_rounds: episode length
    """
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        payoff_matrix=None,
        opponent_strategy="tit_for_tat",
        memory_length=10,
        max_rounds=100,
    ):
        super().__init__()
        self.payoff_matrix = payoff_matrix if payoff_matrix is not None else IPD_PAYOFF
        self.n_actions = self.payoff_matrix.shape[0]
        self.memory_length = memory_length
        self.max_rounds = max_rounds

        if isinstance(opponent_strategy, str):
            self.opponent_fn = OPPONENT_STRATEGIES[opponent_strategy]
        else:
            self.opponent_fn = opponent_strategy

        # Action space: cooperate (0) or defect (1) — or however many actions the matrix has
        self.action_space = spaces.Discrete(self.n_actions)

        # Observation: flat vector of last `memory_length` rounds
        # Each round = [agent_action, opponent_action], values in {-1 (no data), 0, 1, ...}
        obs_size = memory_length * 2
        self.observation_space = spaces.Box(
            low=-1.0, high=float(self.n_actions - 1),
            shape=(obs_size,), dtype=np.float32,
        )

        self.history_agent = []
        self.history_opp = []
        self.current_round = 0

    def _get_obs(self):
        obs = np.full(self.memory_length * 2, -1.0, dtype=np.float32)
        n = min(len(self.history_agent), self.memory_length)
        for i in range(n):
            idx = len(self.history_agent) - n + i
            obs[i * 2] = self.history_agent[idx]
            obs[i * 2 + 1] = self.history_opp[idx]
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.history_agent = []
        self.history_opp = []
        self.current_round = 0
        return self._get_obs(), {}

    def step(self, action):
        opp_action = self.opponent_fn(self.history_agent, self.history_opp)

        agent_reward, _ = self.payoff_matrix[action][opp_action]

        self.history_agent.append(action)
        self.history_opp.append(opp_action)
        self.current_round += 1

        terminated = self.current_round >= self.max_rounds
        truncated = False

        return self._get_obs(), float(agent_reward), terminated, truncated, {}

    def render(self):
        if len(self.history_agent) == 0:
            print("No moves yet.")
            return
        labels = {0: "C", 1: "D"}
        a = labels.get(self.history_agent[-1], str(self.history_agent[-1]))
        o = labels.get(self.history_opp[-1], str(self.history_opp[-1]))
        r, _ = self.payoff_matrix[self.history_agent[-1]][self.history_opp[-1]]
        print(f"Round {self.current_round}: Agent={a}, Opp={o}, Reward={r}")
