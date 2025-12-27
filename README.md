# Risk-Averse Optimal Execution Policy

This project studies **multi-stage portfolio liquidation** under a **jump-diffusion market model** and learns a **risk-averse execution policy** using **Proximal Policy Optimization (PPO)**.  
Unlike many analytical or classic optimization approaches that rely on strong assumptions and often have limited flexibility, PPO can learn **non-linear execution policies** and can be extended to different **risk measures** and market frictions.

## TL;DR
- **Goal:** Learn an optimal **risk-averse** liquidation policy that balances expected proceeds vs downside risk during execution.
- **Approach:** PPO + **CVaR** (Conditional Value-at-Risk) estimator integrated into the reward (risk-penalized objective).
- **Results:** Achieves parity with benchmark while offering **lower computational burden** and **easy extensibility** to other risk metrics / dynamics.
- **Tech:** Python, PyTorch, Gymnasium, NumPy (and optional TensorBoard for logging).

---

## Problem
We consider a trader who must liquidate an initial inventory over a fixed horizon using **multiple decision steps**.  
The objective is to maximize execution performance (e.g., proceeds / minimized cost) while controlling **tail risk** (e.g., CVaR) under realistic market dynamics.

This project focuses on:
- **Market impact / execution cost:** selling more shares now can worsen execution price (temporary/permanent impact).
- **Jump-diffusion price dynamics:** prices evolve stochastically with both continuous noise and jump components.
- **Risk-averse objective:** optimize not only expected performance but also tail outcomes using **CVaR**.
- **Hard constraint:** inventory must be (fully) liquidated by the end of the horizon.

**Key metrics**
- Expected execution cost (or negative proceeds)
- Variance / volatility of execution outcomes
- **VaR / CVaR** at confidence level \( \alpha \) (e.g., 95% or 99%)
- Constraint satisfaction (ending inventory close to 0)

---

## Method

### Environment
A custom Gymnasium environment simulates multi-stage liquidation.

- **State (observation):**  
  Typically includes current time step, remaining inventory, and (optionally) price-related features (e.g., normalized price, returns, or short history).  
  > Note: some experiments remove price-related features to test whether the agent learns inventory-based scheduling alone.

- **Action:**  
  A continuous action in \([0,1]\) representing the **fraction of remaining inventory to sell** (or an absolute amount clipped by remaining inventory).  
  Actions are scaled to ensure feasibility and prevent negative inventory.

- **Dynamics:**  
  Jump-diffusion with market impact. A generic form:
  - stochastic diffusion term (Brownian/noise)
  - jump term (Poisson-like shocks)
  - impact term linked to executed quantity

- **Reward / objective:**  
  Reward is based on execution performance (e.g., proceeds) **minus** risk penalty:
  \[
  r_t = \text{proceeds}_t - \lambda \cdot \text{CVaR}_\alpha(\text{cost})
  \]
  where \( \lambda \) controls risk aversion and CVaR is estimated from a rolling window or episode samples.

- **Risk metric (CVaR):**  
  CVaR at level \( \alpha \) computed from sampled execution outcomes (e.g., per-episode total cost or stepwise costs).  
  The estimator can be rolling / batched and logged during training.

### Agent
- **Algorithm:** Proximal Policy Optimization (PPO)
- **Policy network:** MLP (e.g., 2–3 hidden layers) with squashed output to keep actions in range
- **Training details:** minibatch updates with clipped objective; optional entropy regularization to control exploration

### Baselines
Baselines are evaluated under the **same simulator** and random seeds:

- **Immediate liquidation:** sell everything at the first step (greedy, often high impact).
- **TWAP:** equal-sized liquidation across all steps.
- **Front-loaded / back-loaded schedules:** heuristic curves (e.g., more early or more late).
- **(Optional) Almgren–Chriss style schedule:** closed-form/approx solution under simplified assumptions.
- **(Optional) Risk-neutral PPO:** PPO trained without CVaR penalty for comparison.

---

## Results
> Replace the placeholders below once you generate plots/tables. Even 1 plot helps a lot.

### Summary (example table)
| Policy | Mean Cost ↓ | CVaR(α) ↓ | Std ↓ | End Inv. |
|---|---:|---:|---:|---:|
| Immediate | - | - | - | - |
| TWAP | - | - | - | - |
| PPO (risk-neutral) | - | - | - | - |
| **PPO (CVaR)** | - | - | - | - |

### Figures
- Training curve (reward / cost / CVaR):
  - `results/training_curve.png`
- Policy behavior (action vs time / inventory):
  - `results/policy_schedule.png`

---

## Quickstart

### 1) Setup
```bash
pip install -r requirements.txtlmgren-Chriss / Logistic Regression, etc.]
- [How they are evaluated (same simulator, same seeds)]

---

## Results
> Put 1–2 plots or a small table here. Even a first draft is better than nothing.

### Summary
| Setting | Baseline | Metric-1 ([unit]) | Metric-2 ([unit]) | Notes |
|---|---|---:|---:|---|
| [Regime A] | [TWAP] | [x] | [y] | [..] |
| [Regime A] | [Your Model] | [x] | [y] | [..] |

### Figures
- **[Figure 1: Learning curve / cost decomposition]**
  ![figure](results/figure1.png)

- **[Figure 2: CVaR vs mean trade-off / ablation]**
  ![figure](results/figure2.png)

---

## Quickstart
### 1) Setup
```bash
python -m venv .venv
source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
