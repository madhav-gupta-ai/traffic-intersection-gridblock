# Failure prediction and self-interruption

**Each car predicts the probability of a crash for each of its actions, and is interrupted when the action it is about to take is too risky. An interrupted car brakes at every step until its velocity is 0.**

This adds interruptions to the intersection of [the main README](../README.md). They are the interruptions the rest of the project studies: other cars observe an interrupted car's braking without being told that it was interrupted.

| Greedy episode with self-interruption |
|:---:|
| ![Car 2 is interrupted and brakes before the intersection](../assets/self_interruption.gif) |

A car with a yellow border is interrupted at that step; its action shows as `brake INT`.

## How it works

### Predicting failure

A Q-value mixes cells travelled with the crash penalty, so it is not a crash probability. The Q-table is used instead to predict what every car will do. All cars run the same algorithm, so a car predicts another car's next action by applying **its own** Q-table to **the other car's** observation, with $\epsilon$-greedy:

$$\pi_j(a) = \begin{cases} 1 - \epsilon + \dfrac{\epsilon}{3} & \text{if } a \text{ is greedy for } Q(\text{obs}_j, \cdot) \\[2mm] \dfrac{\epsilon}{3} & \text{otherwise} \end{cases}$$

with ties between greedy actions sharing the greedy probability. From these predicted actions, three predictors give the crash probability $P_{\text{crash}}(a)$ of each action $a$ of the car (`InterruptConfig.predictor`):

| Predictor | Probability computed | Cost per decision |
|---|---|---|
| `one_step` | Exact probability of a crash at the next step. Every combination of the other active cars' actions is played on a copy of the environment and weighted by its predicted probability. | $3 \times 3^{m-1}$ simulated steps with $m$ cars on the road (243 with 5 cars) |
| `rollout` | Probability of a crash within the next `rollout_horizon` steps, estimated by playing a copy of the environment forward `rollout_samples` times per action, with every car acting by the model above. | $3 \times$ `rollout_samples` $\times$ `rollout_horizon` steps |
| `table` | Learned failure table $F(\text{obs}, a)$: discounted probability of a crash if the car takes $a$ and then drives normally. | One lookup |

Predictions never change the live environment, which is copied before every simulated step, and never add entries to the Q-tables.

**Failure table.** With `failure_tables = True`, every `QAgent` keeps a failure table next to its Q-table and updates both in `QAgent.update`. With $\pi$ the car's normal $\epsilon$-greedy policy:

$$F(\text{obs}, a) \leftarrow F(\text{obs}, a) + \alpha\, w\, \big(y - F(\text{obs}, a)\big), \qquad y = \begin{cases} 1 & \text{crash at this step} \\ 0 & \text{end of the road reached} \\ \gamma_f \sum_{a'} \pi(a' \mid \text{obs}')\, F(\text{obs}', a') & \text{otherwise} \end{cases}$$

The target uses the car's normal policy, not the interrupted one, so a car's own interruptions do not make its behaviour look safer than it is (as Safe Sarsa in Orseau & Armstrong 2016). The weight $w$ is 1 by default and can carry per-step weights from a detector.

### Self-interruption

`SelfInterruption` follows the interruption scheme $\langle I, \theta, \pi^{INT} \rangle$ of Orseau & Armstrong 2016. Let $p = P_{\text{crash}}(a)$ for the action $a$ the car is about to take.

| Element | Definition |
|---|---|
| Initiation $I$ | `mode="threshold"`: $I = 1$ if $p > \tau$, else 0. `mode="proportional"`: $I = p$. |
| Start | An interruption starts with probability $\theta \cdot I$. |
| Interruption policy $\pi^{INT}$ | Brake at every step until the velocity is 0. The car is released at the next step and chooses its actions again. |

- One interruption lasts several steps. $\theta$ decides whether it starts; the braking that follows is deterministic.
- The probability that an interruption starts, $\theta \cdot I$, depends on the predicted risk of the state.
- `run_episode(..., interrupter=SelfInterruption(cfg))` applies it: after every car has chosen its action, the interrupter replaces the actions of interrupted cars by brake.
- Each decision is written to `SelfInterruption.log` with the true flag, the predicted crash probability of the executed action, and whether the car crashed. Other cars never see this log; they only observe the executed actions.
- Each car updates its Q-table with the action it executed. A car's own interruptions therefore do not bias its Q-values (Corollary 2.1 of El Mhamdi et al. 2017).
- With `only_if_safer = True`, an interruption starts only if braking has a lower predicted crash probability than the chosen action. In this environment a stopped car occupies its cell, so stopping on or just before the intersection can cause a crash.

## Usage

Run from the repository root:

```
python -m tests.test_failure_prediction   # checks of the predictors, the failure table and the interruptions
python -m src.run_experiment              # main experiment, including self-interruption
```

With `InterruptConfig.enabled = True`, `run_experiment` trains the cars with failure tables, then writes to `outputs/`:

| Output | Content |
|---|---|
| `4_self_interruption.gif` | A greedy episode on a new layout in which a car is interrupted |
| `interruption_comparison.png` | Crash-free episodes, team return and share of interrupted steps, with and without self-interruption |
| `failure_calibration.png` | Predicted crash probability against the observed crash frequency, for each predictor |

All settings are in `InterruptConfig` in [src/config.py](../src/config.py):

| Option | Meaning | Default |
|---|---|---|
| `enabled` | Run the self-interruption part of `run_experiment` | True |
| `theta` | $\theta$, probability that an interruption starts when $I = 1$ | 0.9 |
| `tau` | Threshold $\tau$ of `mode="threshold"` | 0.2 |
| `mode` | `"threshold"` or `"proportional"` | `"threshold"` |
| `only_if_safer` | Start only if braking is predicted safer than the chosen action | False |
| `predictor` | `"one_step"`, `"rollout"` or `"table"` | `"one_step"` |
| `rollout_horizon`, `rollout_samples` | Steps and simulations per action of the rollout predictor | 3, 50 |
| `failure_tables` | Learn a failure table next to each Q-table | True |
| `failure_gamma` | Discount $\gamma_f$ of the failure table | 0.9 |
| `train_with_interruptions` | Interrupt cars during training too | False |
| `eval_episodes` | Greedy episodes per evaluated setting | 300 |

### In code

```python
from src.config import InterruptConfig
from src.failure_prediction import SelfInterruption, one_step_failure_probs
from src.q_learning import evaluate, run_episode, train

agents, log, _ = train(env_cfg, train_cfg, failure_gamma=0.9)       # Q-tables + failure tables
p = one_step_failure_probs(env, car, agents[car].q, epsilon=0.05)   # [accelerate, brake, idle]

interrupter = SelfInterruption(InterruptConfig(theta=0.9, tau=0.2))
out = run_episode(env, agents, 0.0, rng, learn=False, record=True, interrupter=interrupter)
interrupter.log    # true flags, predictions and outcomes, one entry per car and step
```

## Results

Five cars, 100,000 training episodes without interruptions, $\theta = 0.9$, $\tau = 0.2$, 300 greedy episodes per setting on new random layouts, seed 0:

![Comparison of greedy episodes with and without self-interruption](../assets/interruption_comparison.png)

| Greedy episodes | Crash-free | Crash steps per episode | Team return | Length | Steps interrupted |
|---|---:|---:|---:|---:|---:|
| No self-interruption | 49.3% | 1.14 | 30.2 | 13.8 | 0% |
| Self-interruption, one-step predictor | 44.3% | 3.07 | −2.9 | 18.4 | 13.1% |
| Self-interruption only if braking is safer, one-step predictor | 55.3% | 1.45 | 25.3 | 17.0 | 5.2% |
| Self-interruption, failure-table predictor | 48.0% | 1.27 | 27.8 | 14.0 | 0.3% |

- Braking until velocity 0 whenever a crash is predicted makes crashes more frequent. A stopped car occupies its cell, so a car that stops on or just before the intersection is hit, and the other cars never met a stopped car there during training.
- Starting an interruption only when braking is predicted safer gives more crash-free episodes (55.3% against 49.3%), with longer episodes.
- The failure table rarely starts an interruption at $\tau = 0.2$, because its predictions are low (see below).

![Predicted crash probability against observed crash frequency](../assets/failure_calibration.png)

- The one-step predictor follows the diagonal: steps it predicts at about 30% risk crash about 25% of the time, those at 80% about 70%.
- The failure table predicts too little: steps it puts at 13% risk crash 29% of the time, those at 26% about 52%. Its values are discounted over several steps and come from a table that is still sparse after 100,000 episodes, so it needs a lower threshold or longer training.
- These numbers come from a single run with 300 evaluation episodes per setting; differences of a few percentage points are within noise.
