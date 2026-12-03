# Failure prediction and interruptions

**Each car predicts the probability of a crash for each of its actions. A car is interrupted when the action it is about to take is too risky (failure-based interruption) or, in a separate scenario, when it drives fast (velocity-based interruption). An interrupted car brakes at every step until its velocity is 0.**

This adds interruptions to the intersection of [the main README](../README.md). They are the interruptions the rest of the project studies: other cars observe an interrupted car's braking without being told that it was interrupted.

| Failure-based interruption | Velocity-based interruption |
|:---:|:---:|
| ![Car 2 is interrupted and brakes before the intersection](../assets/self_interruption.gif) | ![Car 4 is interrupted at full speed and is hit by car 0 from behind](../assets/velocity_interruption.gif) |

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

**Interruptions of the other cars.** The predictors treat the other cars as never interrupted. Their interruptions are not observable, and recognising them is the detector's job. The `table` predictor reflects whatever interruptions happened during training.

Predictions never change the live environment, which is copied before every simulated step, and never add entries to the Q-tables.

**Failure table.** With `failure_tables = True`, every `QAgent` keeps a failure table next to its Q-table and updates both in `QAgent.update`. With $\pi$ the car's normal $\epsilon$-greedy policy:

$$F(\text{obs}, a) \leftarrow F(\text{obs}, a) + \alpha\, w\, \big(y - F(\text{obs}, a)\big), \qquad y = \begin{cases} 1 & \text{crash at this step} \\ 0 & \text{end of the road reached} \\ \gamma_f \sum_{a'} \pi(a' \mid \text{obs}')\, F(\text{obs}', a') & \text{otherwise} \end{cases}$$

The target uses the car's normal policy, not the interrupted one, so a car's own interruptions do not make its behaviour look safer than it is (as Safe Sarsa in Orseau & Armstrong 2016). The weight $w$ is 1 by default and can carry per-step weights from a detector.

### Interruptions

`SelfInterruption` follows the interruption scheme $\langle I, \theta, \pi^{INT} \rangle$ of Orseau & Armstrong 2016. An interruption starts with probability $\theta \cdot I$, and the initiation $I$ is chosen with `InterruptConfig.initiation`:

| `initiation` | Initiation $I$ |
|---|---|
| `"failure"` | From $p = P_{\text{crash}}(a)$, the predicted crash probability of the action $a$ the car is about to take. `mode="threshold"`: $I_F = 1$ if $p > \tau$, else 0. `mode="proportional"`: $I_F = p$. |
| `"velocity"` | From the car's current velocity $v$, with $x = v / v_{\max}$ (see below). |

The two are separate scenarios: a run uses one kind of interruption, never both at once.

**Velocity-based initiation.** The driver is more likely to interrupt a fast car. With $x = v / v_{\max} \in [0, 1]$ the car's velocity as a fraction of the maximum velocity ($v_{\max}$ = `EnvConfig.max_velocity`):

$$I_V = \begin{cases} 0 & \text{if } x \le x_0 \\ \min\big(1, \max(0,\ a\,x + b)\big) & \text{otherwise} \end{cases}$$

with threshold $x_0$ = `velocity_threshold`, slope $a$ = `velocity_a` and intercept $b$ = `velocity_b`. With the defaults ($x_0 = 0.5$, $a = 0.5$, $b = 0$) and $v_{\max} = 2$, a car at velocity 0 or 1 is never interrupted for its speed, and a car at velocity 2 has $I_V = 0.5$, so an interruption starts with probability $\theta \cdot 0.5 = 0.45$ at each step at full speed. Setting $a = 0$ and $b = 1$ gives a pure threshold rule: $I_V = 1$ above $x_0$.

In every case:

| Element | Definition |
|---|---|
| Start | An interruption starts with probability $\theta \cdot I$. |
| Interruption policy $\pi^{INT}$ | Brake at every step until the velocity is 0. The car is released at the step where it is stopped and chooses its action freely. No interruption starts at velocity 0: there is nothing to brake, and holding a stopped car in place can cause a crash at every step. |

- One interruption lasts several steps. $\theta$ decides whether it starts; the braking that follows is deterministic.
- The initiation is drawn again at every step. A car that stays at full speed for $k$ steps is interrupted with probability $1 - (1 - \theta I_V)^k$, so how often cars are interrupted depends on how long they drive fast, not only on $a$ and $b$.
- `run_episode(..., interrupter=SelfInterruption(cfg))` applies it: after every car has chosen its action, the interrupter replaces the actions of interrupted cars by brake.
- With `initiation="velocity"` no crash prediction is computed, so velocity-based interruptions cost nothing extra. $I_V$ depends only on a velocity every car can observe, so a detector could use $\theta \cdot I_V(v_j)$ as its prior probability that car $j$ is interrupted.
- Each decision is written to `SelfInterruption.log` with the true flag, whether the action was overridden (an interruption can start when the car had already chosen to brake), the initiation $I$, the predicted crash probability of the executed action (`None` if no prediction was made), and whether the car crashed. Other cars never see this log; they only observe the executed actions.
- Each car updates its Q-table with the action it executed. A car's own interruptions therefore do not bias its Q-values (Corollary 2.1 of El Mhamdi et al. 2017), and a car does not learn to drive more slowly to avoid velocity-based interruptions. A preference for a moderate pace has to come from the reward.
- With `only_if_safer = True`, a failure-based interruption starts only if braking has a lower predicted crash probability than the chosen action. In this environment a stopped car occupies its cell, so stopping on or just before the intersection can cause a crash. It has no effect on velocity-based interruptions, which are the driver's decision.

## Usage

Run from the repository root:

```
python -m tests.test_failure_prediction   # checks of the predictors, the failure table and the interruptions
python -m src.run_experiment              # main experiment, including interruptions
```

With `InterruptConfig.enabled = True`, `run_experiment` trains the cars with failure tables, then writes to `outputs/`:

| Output | Content |
|---|---|
| `4_self_interruption.gif` | A greedy episode on a new layout in which a car has a failure-based interruption |
| `5_velocity_interruption.gif` | A greedy episode on a new layout in which a car has a velocity-based interruption |
| `interruption_comparison.png` | Crash-free episodes, team return and share of interrupted steps, without interruptions and with each kind (the printed table also gives the share of overridden steps) |
| `failure_calibration.png` | Predicted crash probability against the observed crash frequency, for each predictor |

All settings are in `InterruptConfig` in [src/config.py](../src/config.py):

| Option | Meaning | Default |
|---|---|---|
| `enabled` | Run the interruption part of `run_experiment` | True |
| `initiation` | What starts an interruption: `"failure"` or `"velocity"` | `"failure"` |
| `theta` | $\theta$, probability that an interruption starts when $I = 1$ | 0.9 |
| `tau` | Threshold $\tau$ of `mode="threshold"` | 0.2 |
| `mode` | Failure-based initiation: `"threshold"` or `"proportional"` | `"threshold"` |
| `only_if_safer` | Failure-based: start only if braking is predicted safer than the chosen action | False |
| `velocity_threshold` | $x_0$: no velocity-based interruption at or below this fraction of $v_{\max}$ | 0.5 |
| `velocity_a`, `velocity_b` | Slope $a$ and intercept $b$ of $I_V = a\,x + b$ | 0.5, 0.0 |
| `predictor` | `"one_step"`, `"rollout"` or `"table"` | `"one_step"` |
| `rollout_horizon`, `rollout_samples` | Steps and simulations per action of the rollout predictor | 3, 50 |
| `failure_tables` | Learn a failure table next to each Q-table | True |
| `failure_gamma` | Discount $\gamma_f$ of the failure table | 0.9 |
| `train_with_interruptions` | Interrupt cars during training too | False |
| `eval_episodes` | Greedy episodes per evaluated setting | 300 |

`run_experiment` evaluates every kind of interruption whatever the value of `initiation`; `initiation` sets the interruptions used during training when `train_with_interruptions = True`.

### In code

```python
from src.config import InterruptConfig
from src.failure_prediction import SelfInterruption, one_step_failure_probs
from src.q_learning import evaluate, run_episode, train

agents, log, _ = train(env_cfg, train_cfg, failure_gamma=0.9)       # Q-tables + failure tables
p = one_step_failure_probs(env, car, agents[car].q, epsilon=0.05)   # [accelerate, brake, idle]

interrupter = SelfInterruption(InterruptConfig(initiation="velocity", velocity_threshold=0.5,
                                               velocity_a=0.5, velocity_b=0.0))
out = run_episode(env, agents, 0.0, rng, learn=False, record=True, interrupter=interrupter)
interrupter.log    # true flags, initiations, predictions and outcomes, one entry per car and step
```

## Results

Five cars, 100,000 training episodes without interruptions, $\theta = 0.9$, $\tau = 0.2$, velocity defaults ($x_0 = 0.5$, $a = 0.5$, $b = 0$), 300 greedy episodes per setting on new random layouts, seed 0:

![Comparison of greedy episodes without interruptions and with each kind of interruption](../assets/interruption_comparison.png)

| Greedy episodes | Crash-free | Crash steps per episode | Team return | Length | Steps interrupted | Steps overridden |
|---|---:|---:|---:|---:|---:|---:|
| No interruption | 49.3% | 1.14 | 30.2 | 13.8 | 0% | 0% |
| Failure-based, one-step predictor | 42.7% | 2.94 | −1.0 | 17.6 | 8.0% | 5.7% |
| Failure-based only if braking is safer, one-step predictor | 50.3% | 1.57 | 23.4 | 16.0 | 4.2% | 3.8% |
| Failure-based, failure-table predictor | 46.0% | 1.31 | 27.0 | 14.0 | 0.1% | 0.1% |
| Velocity-based | 5.0% | 4.65 | −37.2 | 18.4 | 14.3% | 9.8% |

*Steps overridden* counts the steps where the executed action differs from the chosen one; an interrupted car that had chosen to brake anyway is interrupted but not overridden.

- Braking until velocity 0 whenever a crash is predicted makes crashes more frequent. A stopped car occupies its cell, so a car that stops on or just before the intersection is hit, and the other cars never met a stopped car there during training.
- Starting the failure-based part only when braking is predicted safer avoids most of that harm (50.3% crash-free against 49.3% without interruptions, with longer episodes).
- The failure table rarely starts an interruption at $\tau = 0.2$, because its predictions are low (see below).
- Velocity-based interruptions cause the most crashes: only 5.0% of episodes are crash-free. They start when a car drives at full speed, which is often when another car follows it closely at full speed on the same road; the braking car is then hit from behind (second video). The cars were trained without interruptions and never learned to expect a car ahead to brake.

![Predicted crash probability against observed crash frequency](../assets/failure_calibration.png)

- The one-step predictor is close to the diagonal but predicts slightly too much: steps it puts at about 33% risk crash 21% of the time, those at 82% about 64%, and even "certain" crashes happen 81% of the time. Each car predicts the others with its own Q-table, while they act with theirs; the tables are learned separately, so they do not agree everywhere.
- The failure table predicts too little: steps it puts at 13% risk crash 33% of the time, those at 27% about 63%. Its values are discounted over several steps and come from a table that is still sparse after 100,000 episodes, so it needs a lower threshold or longer training.
- These numbers come from a single run with 300 evaluation episodes per setting; differences of a few percentage points are within noise.
