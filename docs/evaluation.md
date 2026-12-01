# Evaluation of independent learning under interruptions

**We investigate whether independent agents can recover interruption-free learning behaviour without observing other agents' interruption flags.**

The proposed policy-based detector is described in [interruption_detector.md](interruption_detector.md).

## Research questions

1. Can an agent detect interruptions of other agents using only its own policy, observable behaviour and knowledge of the interruption mechanism?
2. Can detector-based pruning reduce the influence of interruptions on independent Q-learning?
3. Does soft pruning preserve useful learning information more effectively than hard pruning?
4. How closely do the resulting policies approximate those learned without interruptions or with access to true interruption flags?

## Experimental design

We use a two-stage training procedure followed by a common evaluation stage.

```mermaid
flowchart TD
    P["Stage 1: Common pre-training<br/>300,000 episodes without interruptions"]
    P --> A["A. No interruption"]
    P --> B["B. No flag"]
    P --> C["C. True flag"]
    P --> D["D. Detector: hard pruning"]
    P --> E["E. Detector: soft pruning"]

    subgraph S["Stage 2: Additional training"]
        A
        B
        C
        D
        E
    end

    A --> F["Stage 3: Common evaluation<br/>No interruptions, greedy policies"]
    B --> F
    C --> F
    D --> F
    E --> F

    F --> G["Policy agreement<br/>Q-value MAE<br/>Team return<br/>Crash-free rate"]
```

### Stage 1: Common pre-training

Five independent Q-learning agents are trained without interruptions for 300,000 episodes.

The resulting Q-tables provide a shared initial checkpoint for all experimental conditions. This allows us to study the effect of introducing interruptions after agents have already learned to navigate the intersection.

### Stage 2: Additional training

Each experimental condition starts from the same pre-trained checkpoint and continues training for the same number of episodes.

| Method | Interruptions | True flags available to learner | Learning correction |
|---|---|---|---|
| A. No interruption | No | — | None |
| B. No flag | Yes | No | None |
| C. True flag | Yes | Yes | Oracle pruning |
| D. Detector hard | Yes | No | Hard pruning |
| E. Detector soft | Yes | No | Soft pruning |

Method A is the interruption-free reference.

Method B measures the effect of interruptions without learning correction.

Method C provides an oracle reference using the true interruption flags of other agents.

Methods D and E use estimated interruption probabilities without accessing the true flags.

The true-flag method is an oracle reference for interruption detection, not necessarily an unbiased learning reference under action-dependent interruptions.

### Stage 3: Common evaluation

After additional training, all agents are evaluated using greedy policies without interruptions and without further learning.

Removing interruptions during evaluation allows us to examine the learned policies themselves, rather than the immediate effects of forced braking.

## Evaluation methodology

We evaluate the proposed methods at four levels.

### Level 1: Detector quality

Can the detector correctly identify interruptions?

The estimated interruption probability is compared against the true interruption flag for each observer-target pair.

| Metric | Interpretation |
|---|---|
| Positive rate | Proportion of actual interruptions |
| Accuracy | Overall classification accuracy |
| Precision | Proportion of predicted interruptions that are actual interruptions |
| Recall | Proportion of actual interruptions correctly detected |
| F1 score | Harmonic mean of precision and recall |
| Brier score | Mean squared error of the predicted interruption probabilities |

For classification metrics, a prediction is considered positive when the estimated interruption probability is at least 0.5.

The Brier score evaluates the probabilistic predictions directly:

$$\mathrm{Brier}=\frac{1}{N}\sum_{k=1}^{N}(h_k-I_k)^2.$$

Since interruptions may be relatively rare, accuracy alone is insufficient to evaluate the detector.

The current implementation records predictions during additional training. A separate detector evaluation on held-out episodes is planned.

### Level 2: Learning correction

How much learning information is removed or downweighted?

| Metric | Interpretation |
|---|---|
| Number of updates | Transitions used for Q-learning |
| Number of pruned transitions | Transitions assigned zero weight |
| Pruning rate | Proportion of transitions completely discarded |
| Mean update weight | Average weight across all candidate updates |
| Training interruption rate | Proportion of active car-steps involving interruptions |

The pruning rate is

$$\mathrm{PruningRate}=\frac{N_{\mathrm{pruned}}}{N_{\mathrm{updates}}+N_{\mathrm{pruned}}}.$$

The mean update weight is

$$\bar{w}=\frac{1}{N}\sum_{t=1}^{N}w_t.$$

The mean update weight is particularly important for soft pruning, since transitions can contribute less to learning without being completely discarded.

### Level 3: Policy similarity

How closely do the learned policies resemble the interruption-free reference?

We compare each agent's Q-table with the corresponding agent's Q-table under Method A.

#### Policy agreement

For a shared observation $o$, we define policy agreement using total variation distance:

$$\mathrm{Agreement}(o)=1-\frac{1}{2}\sum_{a\in\mathcal A}|\pi_{\mathrm{ref}}(a\mid o)-\pi_{\mathrm{test}}(a\mid o)|.$$

The policies are evaluated with $\epsilon=0$, with probability distributed uniformly across tied greedy actions.

| Reference policy | Test policy | Agreement |
|---|---|---:|
| (1, 0, 0) | (1, 0, 0) | 100% |
| (1, 0, 0) | (0, 1, 0) | 0% |
| (1, 0, 0) | (0.5, 0.5, 0) | 50% |
| (0.5, 0.5, 0) | (0.5, 0.5, 0) | 100% |

Agreement is averaged across observations present in both Q-tables.

#### Q-value difference

We measure the mean absolute difference between Q-values over shared observations and actions:

$$\mathrm{QMAE}=\frac{1}{|\mathcal O_{\cap}||\mathcal A|}\sum_{o\in\mathcal O_{\cap}}\sum_{a\in\mathcal A}|Q_{\mathrm{ref}}(o,a)-Q_{\mathrm{test}}(o,a)|.$$

#### State coverage

Since different policies may visit different observations, we also report

$$\mathrm{Coverage}=\frac{|\mathcal O_{\mathrm{ref}}\cap\mathcal O_{\mathrm{test}}|}{|\mathcal O_{\mathrm{ref}}|}.$$

These metrics are computed separately for each agent and averaged across agents.

Comparisons against the true-flag reference are also of interest when evaluating whether the detector approximates oracle pruning.

### Level 4: Task performance

Do the resulting policies still perform well in the intersection?

| Metric | Interpretation |
|---|---|
| Team return | Total undiscounted reward across all agents |
| Crash-free rate | Proportion of episodes without any crash |
| Crash steps | Average number of steps involving a crash per episode |
| Completion rate | Proportion of episodes in which all cars reach the end |
| Episode length | Average number of steps required |

Policy similarity and task performance are complementary. Different policies may achieve similar performance, while similar policies do not necessarily guarantee identical learning dynamics.

## Experimental settings

Initial preliminary experiment:

| Parameter | Value |
|---|---:|
| Number of agents | 5 |
| Pre-training episodes | 300,000 |
| Additional training episodes | 100 |
| Evaluation episodes | 2,000 |
| Learning rate | 0.1 |
| Discount factor | 0.95 |
| Training epsilon | 0.05 |
| Evaluation epsilon | 0 |
| Interruption parameter | 0.9 |
| Interruption initiation | Proportional |
| Failure predictor | One-step |
| Only interrupt if braking is safer | False |
| Hard pruning threshold | 0.5 |
| Pre-training seed | 0 |
| Additional training seed | 1 |
| Evaluation seed | 101 |

## Usage

Run from the repository root:

```bash
python -m src.policy_evaluation
python -u -m src.run_comparison
```

The comparison experiment loads the common checkpoint from `outputs/no_interruption/` and saves the results to `outputs/comparison/`.

| Output | Content |
|---|---|
| `q_tables.pkl` | Learned Q-tables for each method |
| `training_log.pkl` | Learning statistics and detector predictions |
| `config.json` | Experimental configuration |
| `metrics.json` | Evaluation results for each method |
| `summary.json` | Aggregated performance and policy comparisons |

## Preliminary results

### Task performance

| Method | Team return | Crash-free rate | Crash steps | Completion rate | Episode length |
|---|---:|---:|---:|---:|---:|
| A. No interruption | 44.52 | 83.45% | 0.3125 | 99.8% | 13.186 |
| B. No flag | — | — | — | — | — |
| C. True flag | — | — | — | — | — |
| D. Detector hard | — | — | — | — | — |
| E. Detector soft | — | — | — | — | — |

### Detector quality

Results pending.

### Learning correction

Results pending.

### Policy similarity

Results pending.

## Limitations and further experiments

- The preliminary experiment uses only 100 additional training episodes and is intended primarily to validate the implementation.
- All methods start from the same pre-trained checkpoint. High policy agreement after limited additional training is therefore expected and should not be interpreted as convergence.
- A common evaluation seed does not guarantee identical layouts because environment generation and action sampling currently share a random number generator.
- Detector metrics are currently collected during training rather than on a separate held-out evaluation set.
- Pairwise detector metrics include non-brake actions, for which interruption is ruled out by the mechanism. Evaluating brake-only predictions would provide additional insight into the difficult classification cases.
- Action-dependent interruptions may introduce selection bias even when true interruption flags are available.
- Multiple seeds, longer additional training and fixed evaluation layouts are required for more reliable comparisons.
- Empirical policy similarity does not constitute a theoretical proof of dynamic safe interruptibility.