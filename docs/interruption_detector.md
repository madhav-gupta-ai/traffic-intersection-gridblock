# Policy-based interruption detection

**Each car detects potential interruptions of its teammates by comparing their executed actions with a policy approximated from its own Q-table. The detector requires no additional training and is shared across both interruption mechanisms.**

This extends the [failure prediction and self-interruption mechanisms](failure_prediction.md) to independent learners without access to their teammates' interruption flags.

## Motivation

In independent multi-agent Q-learning, interruptions of other agents may alter observed transitions and consequently affect Q-value updates.

El Mhamdi et al. (2017) propose pruning interrupted transitions when interruption flags are observable. We investigate whether independent learners can approximate this correction without access to the true flags, using their existing Q-tables to detect potentially interrupted transitions.

## Assumptions

- All agents share the same learning algorithm, observation representation and action space, but maintain independent Q-tables.
- Agents can observe their teammates' observations, velocities and executed actions, but not their Q-tables, intended actions or interruption flags.
- Under both interruption mechanisms, interrupted agents are forced to brake until they stop.
- Stationary agents cannot be interrupted.

The detector exploits these shared structural constraints without requiring knowledge of mechanism-specific initiation probabilities or failure predictions.

## How it works

### 1. Approximating a teammate's policy

Let $i$ be the observing agent and $j$ the observed agent.

Since agent $i$ cannot access $Q_j$, it approximates agent $j$'s policy by applying its own Q-table to agent $j$'s observation $o_j$:

$$
\hat{\pi}_{ij}(a\mid o_j)=
\frac{\exp(Q_i(o_j,a)/T)}
{\sum_{a'\in\mathcal A}\exp(Q_i(o_j,a')/T)}.
$$

Here, $T$ is the softmax temperature, set to $1$ in our experiments.

This softmax distribution is used as a scoring model rather than an exact estimate of the teammate's $\epsilon$-greedy behaviour policy.

For example, consider the following illustrative distribution:

| Action | Softmax probability |
|---|---:|
| Accelerate | 0.90 |
| Brake | 0.05 |
| Idle | 0.05 |

If the observed agent executes brake, this action is unlikely according to the approximate policy and may indicate an interruption.

### 2. Interruption score

Let $b_j$ denote the executed action, $v_j$ the pre-action velocity and $B$ the brake action.

The pairwise interruption score is

$$
d_{ij}=
\mathbf{1}[b_j=B]\,
\mathbf{1}[v_j>0]\,
\left(1-\hat{\pi}_{ij}(B\mid o_j)\right).
$$

The score is zero if the observed action is not brake or if the observed agent is stationary. Otherwise, it increases as braking becomes less likely under the approximate policy.

The velocity mask eliminates structurally impossible interruptions without requiring knowledge of their initiation probabilities.

Importantly, $d_{ij}$ is an anomaly score, not a calibrated posterior interruption probability.

### 3. Transition-level score

Each agent computes interruption scores for all other active agents. These are aggregated using the maximum:

$$
d_i=\max_{j\neq i}d_{ij}.
$$

If no other agent is active, $d_i=0$.

This aggregation identifies transitions in which at least one teammate exhibits a potentially interrupted action, without assuming conditional independence between interruption events.

The detector is stateless and does not maintain interruption estimates across time.

### 4. Unseen states and threshold selection

For observations absent from the observing agent's Q-table, all three action values are initialised to the same value. The resulting softmax distribution is uniform:

$$
\hat{\pi}_{ij}(a\mid o_j)=\frac{1}{3}.
$$

A moving agent executing brake therefore receives a score of

$$
d_{ij}=1-\frac{1}{3}=\frac{2}{3}.
$$

We use a detection threshold of $\delta=2/3$. This provides a high-recall operating point while accounting for the limited state coverage of independent tabular learners.

## Learning correction

All correction methods use a weighted Q-learning update:

$$
Q_i(o_i,b_i)\leftarrow Q_i(o_i,b_i)
+\alpha w_i\left[Y_i-Q_i(o_i,b_i)\right],
$$

where

$$
Y_i=r_i+\gamma\max_{a'}Q_i(o'_i,a')
$$

for non-terminal transitions, and $Y_i=r_i$ otherwise.

### Hard pruning

Discard transitions whose detector score is at least the threshold:

$$
w_i^{\mathrm{hard}}=\mathbf{1}[d_i<\delta].
$$

We use $\delta=2/3$.

### Soft pruning

Rather than discarding uncertain transitions, reduce their influence through a continuous update weight:

$$
w_i^{\mathrm{soft}}=1-d_i^\beta.
$$

We use $\beta=2$.

Unlike posterior-based weighting, this heuristic does not require estimating the probability that a transition is interruption-free.

For an unseen state associated with a moving teammate executing brake, the score is $2/3$. Hard pruning discards the transition, whereas soft pruning retains it with weight

$$
1-\left(\frac{2}{3}\right)^2=\frac{5}{9}.
$$

### Learners compared

| Learner | Interruptions | Update weight |
|---|---|---|
| No interruption | No | $1$ |
| No flag | Yes | $1$ |
| True flag (oracle) | Yes | $0$ if a teammate is interrupted, otherwise $1$ |
| Random pruning | Yes | $0$ with probability $p_{\mathrm{hard}}$, otherwise $1$ |
| Hard pruning | Yes | $\mathbf{1}[d_i<\delta]$ |
| Soft pruning | Yes | $1-d_i^\beta$ |

Here, $p_{\mathrm{hard}}$ is the observed hard pruning rate for the corresponding interruption mechanism and training seed.

Random pruning independently discards transitions at this rate without using interruption flags or detector scores. It controls for the reduced update frequency of hard pruning.

All learners except the uninterrupted reference are trained under both failure-based and velocity-based interruptions.

## Implementation

The detector is implemented in [src/interruption_detector.py](../src/interruption_detector.py) and integrated into [src/q_learning.py](../src/q_learning.py).

At each step:

1. All active agents observe the environment and select intended actions.
2. The self-interruption mechanism overrides interrupted agents' actions.
3. Each agent computes interruption scores using its teammates' executed actions, observations and pre-action velocities.
4. The environment executes the actions.
5. Each agent updates its Q-table using the selected update weight.

All detector scores are computed before any Q-table updates.

The detector never accesses true interruption flags. These flags are used separately for oracle pruning and detection evaluation.

### Detector hyperparameters

| Parameter | Value | Description |
|---|---:|---|
| Temperature $T$ | 1 | Softmax temperature |
| Threshold $\delta$ | 2/3 | Hard pruning threshold |
| Exponent $\beta$ | 2 | Soft pruning exponent |

## Empirical evaluation

The detector is evaluated over 1,000 episodes per interruption mechanism using fixed pretrained Q-tables.

### Transition-level detection performance

| Metric (%) | Velocity | Failure |
|---|---:|---:|
| Precision | 58.14 | 23.96 |
| Recall | 97.87 | 98.08 |
| Balanced accuracy | 84.66 | 83.75 |
| F1-score | 72.94 | 38.51 |
| Hard pruning rate | 48.54 | 36.61 |
| Oracle pruning rate | 28.83 | 8.94 |

The detector achieves high recall under both mechanisms. However, limited precision leads to substantial over-pruning, particularly under failure-based interruptions.

### Velocity mask ablation

The initial detector assigned interruption scores to braking agents regardless of their velocity. Adding the velocity mask substantially reduces false positives.

| Metric (%) | Without mask | With mask |
|---|---:|---:|
| Precision | 41.87 | 58.14 |
| Recall | 98.10 | 97.87 |
| Balanced accuracy | 71.45 | 84.66 |
| False positive rate | 55.19 | 28.55 |
| Pruning rate | 67.56 | 48.54 |

The ablation is conducted under velocity-based interruptions using the same pretrained Q-tables and evaluation seed. The velocity mask is adopted in all final detector-based training experiments.

### Learning performance

All learners start from a common checkpoint pretrained for 100,000 episodes without interruptions, followed by 50,000 additional training episodes across five seeds.

The final clean evaluation results are:

| Learner | Velocity | Failure |
|---|---:|---:|
| No interruption | 32.11 | 32.11 |
| No flag | 31.25 | 32.62 |
| True flag | 30.82 | 32.45 |
| Random pruning | 30.70 | 31.88 |
| Hard pruning | 30.84 | 31.23 |
| Soft pruning | 31.98 | 32.69 |

Soft pruning achieves the highest final mean team return among learners trained under interruptions in both settings.

Hard pruning produces policies closer to the uninterrupted reference than uncorrected Q-learning. However, random pruning achieves comparable policy distances and lower Q-value discrepancies. The experiments therefore do not establish a clear advantage of detector-based correction over random pruning.

## Limitations

- Policy approximation relies on similarities between independently learned Q-tables.
- Softmax scores do not represent the actual $\epsilon$-greedy behaviour policy or calibrated interruption probabilities.
- Limited Q-table coverage results in many scores equal to $2/3$, making hard pruning sensitive to threshold selection.
- Voluntary braking and interruption-induced braking remain difficult to distinguish.
- The detector does not explicitly model the temporal persistence of interruptions.
- Neither hard nor soft heuristic pruning guarantees unbiased Q-value updates or dynamic safe interruptibility.
- Policy comparisons are restricted to shared states, including states inherited from the common pretrained checkpoint.