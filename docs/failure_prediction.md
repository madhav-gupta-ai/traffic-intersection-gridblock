# Failure prediction and interruptions

**Each car predicts the probability of a crash for each of its actions. A car is interrupted when the action it is about to take is too risky (failure-based interruption) or, in a separate scenario, when it drives fast (velocity-based interruption). An interrupted car brakes at every step until its velocity is 0.**

This adds interruptions to the intersection of [the main README](../README.md). They are the interruptions the rest of the project studies: other cars observe an interrupted car's braking without being told that it was interrupted. Everything works both for the Q-table cars and for the DQN cars of [docs/dqn.md](dqn.md) (see [Q-table and DQN cars](#q-table-and-dqn-cars)).

| Failure-based interruption | Velocity-based interruption |
|:---:|:---:|
| ![A car is interrupted by a predicted crash and brakes until it stops](../assets/self_interruption.gif) | ![Fast cars are interrupted and brake until they stop](../assets/velocity_interruption.gif) |

A car with a yellow border is interrupted at that step; its action shows as `brake INT`.

## How it works

### Predicting failure

A Q-value mixes cells travelled with the crash penalty, so it is not a crash probability. The Q-table (or network) is used instead to predict what every car will do. All cars run the same algorithm, so a car predicts another car's next action by applying **its own** Q-table (or network) to **the other car's** observation, with $\epsilon$-greedy:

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
p = one_step_failure_probs(env, car, agents, epsilon=0.05)          # [accelerate, brake, idle]

interrupter = SelfInterruption(InterruptConfig(initiation="velocity", velocity_threshold=0.5,
                                               velocity_a=0.5, velocity_b=0.0))
out = run_episode(env, agents, 0.0, rng, learn=False, record=True, interrupter=interrupter)
interrupter.log    # true flags, initiations, predictions and outcomes, one entry per car and step
```

## Q-table and DQN cars

Failure prediction and interruptions are written once and used by both learners. The only parts that depend on the learner are the **teammate model** (how car `me` predicts the actions of other cars) and the environment:

| | Q-table cars | DQN cars |
|---|---|---|
| Environment | `LaneEnv` ([src/lane_env.py](../src/lane_env.py)), two lanes per road by default; `IntersectionEnv` ([src/intersection_env.py](../src/intersection_env.py)) also works | `LaneEnv`, one or two lanes per road |
| Teammate model | `QTableModel`: car `me`'s Q-table on car $j$'s observation | `DQNTeammateModel`: car `me`'s network on car $j$'s observation (`LaneEnv.car_obs`) |
| Predictors | `one_step`, `rollout`, `table` | `one_step`, `rollout` (the failure table is tabular) |
| Episode loop with interruptions | `q_learning.run_episode` | `dqn.run_episode` |
| Learning from the executed action | `QAgent.update` | replay buffer stores the executed action |
| Experiment | `python -m src.run_experiment` | `python -m src.run_dqn <experiment> --interruptions` |

A teammate model is any object with `action_probs(env, me, cars, epsilon)`, which returns car `me`'s predicted action probabilities of `cars` (one row per car), and, for the `table` predictor, `failure_probs(env, me)`. `SelfInterruption`, the predictors and `run_experiment.interruption_outputs` only use these two methods, `env.step`, and the per-car lists of the environment (`pos`, `vel`, `status`, ...), so a third learner only needs its own teammate model. A list of `QAgent` is accepted wherever a teammate model is expected.

**Car order in the DQN observation.** Car $j$'s observation lists car $j$ first and the other cars in car-id order, so when network `me` is applied to it, it sees the cars in other input slots than in its own observations (in car 2's observation, slot 1 holds car 0, not car 1). The cars are interchangeable, so these inputs look like the ones the network was trained on, but the network was not trained to give the same answer when the cars are listed in another order. The Q-table key sorts the other cars, so the Q-table does not have this issue.

**Cost.** The `one_step` predictor plays $3 \times 3^{m-1}$ steps with $m$ cars on the road: fine for 4 or 5 cars, too slow for 8 or 12 (6,561 steps per car and decision with 8 cars). Use `rollout` there.

### DQN usage

```
python -m src.run_dqn two_lane_4 --interruptions          # train, then evaluate interruptions
python -m src.run_dqn two_lane_4 --interruptions --load   # reuse outputs/dqn/two_lane_4/model.pt
```

With `--interruptions`, the same outputs as for the Q-table cars (`interruption_comparison.png`, `failure_calibration.png`, `4_self_interruption.gif`, `5_velocity_interruption.gif`) go to `outputs/dqn/<experiment>/`, with the settings of `InterruptConfig`. In code:

```python
from src.dqn import evaluate, run_episode, train, DQNTeammateModel
from src.failure_prediction import SelfInterruption, one_step_failure_probs

agents, log = train(env_cfg, dqn_cfg)                                # optional: interrupter=...
model = DQNTeammateModel(agents, reorient=dqn_cfg.reorient)
p = one_step_failure_probs(env, car, model, epsilon=0.0)             # [accelerate, brake, idle]
ev = evaluate(env_cfg, agents, 300, seed=3, reorient=dqn_cfg.reorient,
              interrupter=SelfInterruption(InterruptConfig()))       # ev["interrupted"], ev["overridden"]
```

## Results

`python -m src.run_experiment`: the setting of the tabular experiments (two lanes per road, five cars, the default `TrainConfig`: 100,000 training episodes without interruptions, seed 0, the same cars as `src/run_tabular_pretraining.py`), with a failure table next to each Q-table (it does not change the Q-tables). There is no post-training: the Q-tables stay fixed during the evaluation, as in the detector evaluation ([docs/interruption_detector.md](interruption_detector.md)). $\theta = 0.9$, $\tau = 0.2$, velocity defaults ($x_0 = 0.5$, $a = 0.5$, $b = 0$), 300 greedy episodes per setting on new random layouts:

![Comparison of greedy episodes without interruptions and with each kind of interruption](../assets/interruption_comparison.png)

| Greedy episodes | Crash-free | Crash steps per episode | Team return | Length | Steps interrupted | Steps overridden |
|---|---:|---:|---:|---:|---:|---:|
| No interruption | 47.3% | 1.48 | 30.2 | 19.7 | 0% | 0% |
| Failure-based, one-step predictor | 54.0% | 1.64 | 27.5 | 22.1 | 5.2% | 3.7% |
| Failure-based only if braking is safer, one-step predictor | 56.7% | 1.14 | 36.5 | 21.4 | 2.8% | 2.5% |
| Failure-based, failure-table predictor | 47.3% | 1.48 | 30.2 | 19.7 | 0% | 0% |
| Velocity-based | 15.0% | 3.08 | 2.7 | 24.5 | 12.4% | 8.9% |

*Steps overridden* counts the steps where the executed action differs from the chosen one; an interrupted car that had chosen to brake anyway is interrupted but not overridden.

- Braking until velocity 0 whenever a crash is predicted makes more episodes crash-free (54.0% against 47.3%), but the remaining crashes last longer and the team return drops. A stopped car occupies its cell, so it can be hit several times, and the other cars never met a stopped car there during training.
- Starting the interruption only when braking is predicted safer improves every measure: 56.7% crash-free, fewer crash steps, team return 36.5.
- The failure table never starts an interruption at $\tau = 0.2$, so its row equals the uninterrupted one (see below).
- Velocity-based interruptions cause the most crashes: only 15.0% of episodes are crash-free. They start when a car drives at full speed, which is often when another car follows it closely at full speed in the same lane; the braking car is then hit from behind (second video). The cars were trained without interruptions and never learned to expect a car ahead to brake.

![Predicted crash probability against observed crash frequency](../assets/failure_calibration.png)

- The one-step predictor is close to calibrated: steps it puts at about 33% risk crash 35% of the time, those at 66% about 64%, and "certain" crashes (100%) happen 91% of the time. The gap at the top comes from the teammate model: each car predicts the others with its own Q-table, while they act with theirs.
- The failure table predicts a risk below 2% for every step, while 5.8% of these steps end in a crash: after 100,000 episodes it is not informative.
- These numbers come from a single run with 300 evaluation episodes per setting. Differences of about 6 points are within noise at these crash-free rates. Over 2,000 greedy episodes, the same trained cars are crash-free in 39.8% of episodes (README), so the 300 layouts used here are easier than average; all settings use the same layouts, so the comparison between them is fair.

### Results with DQN cars

`python -m src.run_dqn two_lane_4 --interruptions`: two lanes per road, 4 cars, 20,000 training episodes without interruptions (8.9 minutes here), same interruption settings, 300 greedy episodes per setting, seed 0. Over 2,000 greedy episodes, these cars are crash-free in 90.6% of episodes (90.7% in [docs/dqn.md](dqn.md); PyTorch versions can differ slightly).

| Greedy episodes | Crash-free | Crash steps per episode | Team return | Length | Steps interrupted | Steps overridden |
|---|---:|---:|---:|---:|---:|---:|
| No interruption | 91.3% | 0.12 | 42.1 | 12.9 | 0% | 0% |
| Failure-based, one-step predictor | 92.7% | 0.16 | 41.4 | 12.9 | 1.5% | 1.3% |
| Failure-based only if braking is safer, one-step predictor | 97.3% | 0.03 | 43.5 | 13.1 | 0.5% | 0.5% |
| Velocity-based | 48.0% | 1.10 | 25.9 | 17.4 | 25.5% | 23.3% |

- As with the Q-table cars, interrupting only when braking is predicted safer helps; with 4 DQN cars it avoids most crashes (97.3% crash-free against 91.3%), and plain failure-based interruptions change little.
- Velocity-based interruptions are again the most harmful (48.0% crash-free) and frequent (25.5% of steps): these cars often drive at full speed.
- With greedy networks, the one-step predictor gives only 0 or 1 (a network has no ties between actions, so every car's next action is predicted with certainty). Steps predicted as certain crashes end in a crash about half of the time: the other cars do not always act as the predicting car's own network expects.
- One seed and 300 episodes per setting: differences of about 3 points are within noise at these crash-free rates.
