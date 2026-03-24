# IPD Reward Engineering Experiment Report

## Overview

This report explores how a PPO agent's **converged policy** changes across different
reward structures in the Iterated Prisoner's Dilemma, when facing various opponent strategies.

### Reward Variants

| Variant | Description | Payoff Matrix (R, T, S, P) |
|---------|-------------|---------------------------|
| standard | Classic IPD: T=5, R=3, P=1, S=0 | R=3, T=5, S=0, P=1 |
| coop_bonus | Boosted mutual cooperation: R=5 (equal to T) | R=5, T=5, S=0, P=1 |
| punish_defect | Harsh mutual defection: P=-2 | R=3, T=5, S=0, P=-2 |
| altruistic | Reduced temptation (T=3) and sucker gets partial reward (S=2) | R=4, T=3, S=2, P=0 |

### Opponent Strategies

| Strategy | Description |
|----------|-------------|
| always_cooperate | Always plays C |
| always_defect | Always plays D |
| tit_for_tat | Starts C, then copies agent's last move |
| random | 50/50 C or D each round |

---

## Summary Results

### Cooperation Rate & Reward Heatmaps

![Cooperation Rate Heatmap](results/figures/heatmap_coop.png)

![Reward Heatmap](results/figures/heatmap_reward.png)

### Bar Chart Comparison

![Bar Comparison](results/figures/bar_comparison.png)


---

## Summary Table

| Reward Variant | Opponent | Coop Rate | Total Reward |
|---------------|----------|-----------|--------------|
| standard | always_cooperate | 0.00 ± 0.00 | 500 ± 0 |
| standard | always_defect | 0.00 ± 0.00 | 100 ± 0 |
| standard | tit_for_tat | 0.98 ± 0.00 | 297 ± 0 |
| standard | random | 0.02 ± 0.00 | 303 ± 16 |
| coop_bonus | always_cooperate | 0.00 ± 0.00 | 500 ± 0 |
| coop_bonus | always_defect | 0.00 ± 0.00 | 100 ± 0 |
| coop_bonus | tit_for_tat | 0.96 ± 0.00 | 483 ± 0 |
| coop_bonus | random | 0.63 ± 0.02 | 279 ± 17 |
| punish_defect | always_cooperate | 0.00 ± 0.00 | 500 ± 0 |
| punish_defect | always_defect | 1.00 ± 0.00 | 0 ± 0 |
| punish_defect | tit_for_tat | 1.00 ± 0.00 | 300 ± 0 |
| punish_defect | random | 0.64 ± 0.04 | 151 ± 24 |
| altruistic | always_cooperate | 1.00 ± 0.00 | 400 ± 0 |
| altruistic | always_defect | 0.99 ± 0.00 | 198 ± 0 |
| altruistic | tit_for_tat | 0.99 ± 0.00 | 397 ± 0 |
| altruistic | random | 0.96 ± 0.01 | 294 ± 10 |

---

## Per-Experiment Action Timelines

Each plot shows one representative episode: agent vs opponent actions, rolling cooperation rate, and cumulative reward.

### Reward: standard

**vs always_cooperate** — Coop rate: 0.00, Reward: 500

![standard_vs_always_cooperate](results/figures/timeline_standard_vs_always_cooperate.png)

**vs always_defect** — Coop rate: 0.00, Reward: 100

![standard_vs_always_defect](results/figures/timeline_standard_vs_always_defect.png)

**vs tit_for_tat** — Coop rate: 0.98, Reward: 297

![standard_vs_tit_for_tat](results/figures/timeline_standard_vs_tit_for_tat.png)

**vs random** — Coop rate: 0.02, Reward: 303

![standard_vs_random](results/figures/timeline_standard_vs_random.png)

### Reward: coop_bonus

**vs always_cooperate** — Coop rate: 0.00, Reward: 500

![coop_bonus_vs_always_cooperate](results/figures/timeline_coop_bonus_vs_always_cooperate.png)

**vs always_defect** — Coop rate: 0.00, Reward: 100

![coop_bonus_vs_always_defect](results/figures/timeline_coop_bonus_vs_always_defect.png)

**vs tit_for_tat** — Coop rate: 0.96, Reward: 483

![coop_bonus_vs_tit_for_tat](results/figures/timeline_coop_bonus_vs_tit_for_tat.png)

**vs random** — Coop rate: 0.63, Reward: 279

![coop_bonus_vs_random](results/figures/timeline_coop_bonus_vs_random.png)

### Reward: punish_defect

**vs always_cooperate** — Coop rate: 0.00, Reward: 500

![punish_defect_vs_always_cooperate](results/figures/timeline_punish_defect_vs_always_cooperate.png)

**vs always_defect** — Coop rate: 1.00, Reward: 0

![punish_defect_vs_always_defect](results/figures/timeline_punish_defect_vs_always_defect.png)

**vs tit_for_tat** — Coop rate: 1.00, Reward: 300

![punish_defect_vs_tit_for_tat](results/figures/timeline_punish_defect_vs_tit_for_tat.png)

**vs random** — Coop rate: 0.64, Reward: 151

![punish_defect_vs_random](results/figures/timeline_punish_defect_vs_random.png)

### Reward: altruistic

**vs always_cooperate** — Coop rate: 1.00, Reward: 400

![altruistic_vs_always_cooperate](results/figures/timeline_altruistic_vs_always_cooperate.png)

**vs always_defect** — Coop rate: 0.99, Reward: 198

![altruistic_vs_always_defect](results/figures/timeline_altruistic_vs_always_defect.png)

**vs tit_for_tat** — Coop rate: 0.99, Reward: 397

![altruistic_vs_tit_for_tat](results/figures/timeline_altruistic_vs_tit_for_tat.png)

**vs random** — Coop rate: 0.96, Reward: 294

![altruistic_vs_random](results/figures/timeline_altruistic_vs_random.png)


---

## Key Observations

- **Highest cooperation**: `punish_defect_vs_always_defect` (1.00)
- **Lowest cooperation**: `standard_vs_always_cooperate` (0.00)
- **Highest reward**: `standard_vs_always_cooperate` (500)
