# Policy-based interruption detection

**Each car estimates whether another car has been interrupted by comparing its observed action with the action distribution predicted from its own policy. The detector requires no additional training.**

This extends the [failure prediction and self-interruption mechanism](failure_prediction.md) to independent learners that cannot observe other agents' interruption flags.

## Motivation

In independent multi-agent Q-learning, interruptions of other agents may affect the observed transitions and consequently bias Q-value updates.

El Mhamdi et al. (2017) propose pruning interrupted transitions when interruption flags are observable. Here, we investigate whether independent learners can approximate this mechanism without access to the true flags.

Instead of training a separate detector, we use each agent's existing policy and its knowledge of the interruption mechanism to estimate interruption probabilities.

## Assumptions

- All agents share the same learning algorithm, action space and interruption mechanism, but maintain independent Q-tables.
- Each agent knows how interruptions occur, since it is subject to the same mechanism.
- An interruption starts with a probability proportional to the predicted failure probability.
- Once initiated, an interruption forces the agent to brake until its velocity reaches zero.
- Agents can observe other agents' observations and executed actions, but not their Q-tables, intended actions or interruption flags.

Knowledge of the interruption mechanism does not imply knowledge of individual interruption events.

The current detector assumes proportional initiation, a one-step failure predictor and no additional safety condition (`only_if_safer=False`).

## How it works

### 1. Predicting another agent's policy

Let $i$ be the observing agent and $j$ the observed agent.

Since agent $i$ cannot access $Q_j$, it approximates agent $j$'s policy by applying its own Q-table to agent $j$'s observation:

$$\hat{\pi}_{ij}(a\mid o_j)=\pi_i(a\mid o_j).$$

Let

$$G_i(o_j)=\arg\max_{a\in\mathcal A}Q_i(o_j,a).$$

Under an $\epsilon$-greedy policy,

$$\hat{\pi}_{ij}(a\mid o_j)=\frac{\epsilon}{|\mathcal A|}+(1-\epsilon)\frac{\mathbf{1}[a\in G_i(o_j)]}{|G_i(o_j)|}.$$

This gives an estimated distribution over the three possible intended actions: accelerate, brake and idle.

For example, consider the following illustrative distribution at a given observation:

| Action | Predicted probability |
|---|---:|
| Accelerate | 0.90 |
| Brake | 0.05 |
| Idle | 0.05 |

If the observed agent executes brake, this may indicate an interruption because braking is unlikely under the predicted normal policy. However, an unlikely action is not necessarily an interrupted action.

The detector therefore incorporates the known interruption mechanism rather than relying solely on action anomalies.

### 2. Predicting interruption initiation

Let $a_j$ denote the intended action and $b_j$ the executed action.

Under proportional initiation, the probability of starting an interruption depends on the failure probability of the intended action:

$$\rho_j(o_j,a)=\theta f_j(o_j,a),$$

where $f_j(o_j,a)$ is agent $j$'s predicted failure probability and $\theta=0.9$ in our experiments.

Agent $i$ approximates this probability using its own Q-table and the existing one-step failure predictor:

$$\hat{\rho}_{ij}(o_j,a)=\theta\hat{f}_{ij}(o_j,a).$$

Since the intended action is not observable, we marginalise over all possible actions:

$$r_{ij}=\sum_{a\in\mathcal A}\hat{\pi}_{ij}(a\mid o_j)\hat{\rho}_{ij}(o_j,a).$$

Here, $r_{ij}$ is the estimated probability of initiating an interruption when no previous interruption is active.

Let $B$ denote the brake action. The probability of voluntarily braking without interruption is

$$u_{ij}=\hat{\pi}_{ij}(B\mid o_j)(1-\hat{\rho}_{ij}(o_j,B)).$$

### 3. Bayesian interruption detection

An interruption overrides the intended action with brake. Consequently, an observed brake action can originate from either an interruption or a voluntary decision.

The estimated executed-action distribution, assuming no previous interruption is active, is

$$\hat{\mu}_{ij}(b\mid o_j)=\hat{\pi}_{ij}(b\mid o_j)(1-\hat{\rho}_{ij}(o_j,b))+\mathbf{1}[b=B]r_{ij}.$$

Intuitively, interruptions transfer probability mass from the normal action distribution to the brake action.

By Bayes' rule, the posterior interruption probability is

$$\hat{P}_{ij}(I_j=1\mid o_j,b_j)=\begin{cases}\dfrac{r_{ij}}{r_{ij}+u_{ij}} & b_j=B,\\[3mm]0 & b_j\neq B.\end{cases}$$

Observing an action other than brake rules out an interruption at that step.

### 4. Accounting for persistent interruptions

Interruptions are not independent across time. Once initiated, an interruption remains active until the car stops.

The detector therefore maintains a posterior probability for each observer-target pair:

$$h_{ij,t-1}=\hat{P}(I_{j,t-1}=1\mid H_{t-1}),$$

where $H_{t-1}$ denotes the observation history.

Let $v_{j,t}$ be the target's velocity before executing its current action.

The probability of either continuing an existing interruption or initiating a new one is approximated by

$$R_{ij,t}=h_{ij,t-1}\mathbf{1}[v_{j,t}>0]+(1-h_{ij,t-1})r_{ij,t}.$$

The probability of executing brake without interruption is

$$U_{ij,t}=(1-h_{ij,t-1})u_{ij,t}+h_{ij,t-1}\mathbf{1}[v_{j,t}=0]\hat{\pi}_{ij,t}(B).$$

The second term accounts for the release step: a previously interrupted car whose velocity has reached zero returns to its normal policy without initiating another interruption at that step.

The final posterior is

$$h_{ij,t}=\begin{cases}\dfrac{R_{ij,t}}{R_{ij,t}+U_{ij,t}} & b_{j,t}=B,\\[3mm]0 & b_{j,t}\neq B.\end{cases}$$

All posterior probabilities are initialised to zero at the beginning of each episode.

If the denominator is zero, the current implementation returns 0.5 as a neutral fallback for an observation that cannot be explained by the approximate model.

## Learning correction

The detector estimates the interruption probability of each other active agent.

Under an approximate conditional independence assumption, the probability that none of the other agents is interrupted is

$$w_{i,t}=\prod_{j\neq i}(1-h_{ij,t}),$$

where the product is over the other active agents.

The probability that at least one other agent is interrupted is

$$p_{i,t}^{\mathrm{any}}=1-w_{i,t}.$$

### Hard pruning

Discard a transition if the estimated probability of at least one other agent being interrupted exceeds or equals a threshold $\tau_d$:

$$w_{i,t}^{\mathrm{hard}}=\mathbf{1}[p_{i,t}^{\mathrm{any}}<\tau_d].$$

We initially use $\tau_d=0.5$.

### Soft pruning

Rather than discarding uncertain transitions completely, use the estimated probability of a clean transition as the Q-update weight:

$$w_{i,t}^{\mathrm{soft}}=\prod_{j\neq i}(1-h_{ij,t}).$$

Both methods can be expressed through a weighted Q-learning update:

$$Q_i(o_i,b_i)\leftarrow Q_i(o_i,b_i)+\alpha w_{i,t}\left[Y_{i,t}-Q_i(o_i,b_i)\right],$$

where

$$Y_{i,t}=r_{i,t}+\gamma\max_{a'}Q_i(o'_i,a')$$

for non-terminal transitions, and $Y_{i,t}=r_{i,t}$ otherwise.

| Method | Update weight |
|---|---|
| No pruning | 1 |
| True-flag pruning | 0 if another agent is interrupted, otherwise 1 |
| Detector-based hard pruning | 0 or 1 |
| Detector-based soft pruning | Estimated probability of no other interruption |

Soft pruning retains information from uncertain transitions while reducing their influence on learning.

## Implementation

The detector is implemented in [src/interruption_detector.py](../src/interruption_detector.py) and integrated into [src/q_learning.py](../src/q_learning.py).

At each step:

1. All agents observe the current environment and select intended actions.
2. The self-interruption mechanism overrides interrupted agents' actions.
3. Each agent estimates the interruption probabilities of other active agents using their executed actions and pre-action observations.
4. The environment executes the actions.
5. Each agent updates its Q-table using the selected pruning method.

All interruption estimates are computed before any Q-table updates.

The detector never accesses true interruption flags. Ground-truth flags are recorded separately for evaluation.

## Limitations

- Policy approximation assumes that independently learned policies are sufficiently similar.
- Failure probabilities are approximated using the observing agent's Q-table rather than the target agent's actual Q-table.
- Temporal filtering approximates the posterior using the previous estimate and the current velocity.
- Combining individual interruption probabilities assumes approximate conditional independence.
- Soft pruning is posterior-based weighting, not a theoretically established unbiased importance-sampling correction.
- Since interruption initiation is action-dependent, even true-flag pruning may introduce selection bias.

Whether these corrections recover interruption-free learning dynamics remains a theoretical and empirical question.

See [evaluation.md](evaluation.md) for the experimental design and evaluation methodology.