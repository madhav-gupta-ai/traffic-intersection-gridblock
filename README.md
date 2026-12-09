# Traffic Intersection Gridblock

**A gridworld road intersection where each car learns to drive through with its own tabular Q-learning.**

Two roads with two lanes each, in opposite directions, cross on a block of 2 × 2 cells. Five cars enter at random times in a random lane, and each one has to reach the end of its lane without hitting the others. Every car is an independent learner: it keeps its own Q-table and its own $\epsilon$-greedy policy, and nothing is shared between cars. The environment is the test bed for a project on safe interruptibility of independent learners. Cars can predict their risk of a crash and be interrupted, when a crash is likely or when they drive fast, braking until they stop ([Failure prediction and interruptions](#failure-prediction-and-interruptions)).

Course project for **APM_53453_EP Fundamentals of Alignment, Security and Robustness for AI (2026)** at **École Polytechnique, Palaiseau**, taught by **Professor El Mahdi El Mhamdi**.

## How it works

| Before training (random actions) | After training (greedy actions) |
|:---:|:---:|
| ![Untrained cars acting at random](assets/random_actions.gif) | ![Trained cars on a random layout](assets/trained_layout_1.gif) |

A car with a red border is in a crash at that step.

**Roads and cars.** A vertical and a horizontal road cross in the middle of the grid. Each road has two lanes in opposite directions, with right-hand traffic, so there are four lanes (northbound, westbound, southbound, eastbound) of 12 cells each, and the two roads share a block of 2 × 2 cells. At the start of every episode each car draws a random lane and a random release time between $t = 0$ and $t = 7$. Several cars can be released at the same step, but never two in the same lane, so every car has its own cell. A car enters at cell 0 of its lane with velocity 0. The original one-lane intersection (two roads of 11 cells crossing in one cell, `IntersectionEnv`) is still available.

**State.** The state of a car is its lane, its position $p_t$ (cell index along its lane) and its velocity $v_t$ (cells per step). The lane is constant during an episode. Every car sees the state of all cars, with lanes numbered from its own lane. A car that has not been released yet shows $p = -1$ and a car that has finished shows $p = -2$; release times are hidden.

**Actions.** At each step, every car on the road picks one of three actions, and then moves by $p_{t+1} = p_t + v_{t+1}$.

| Action | Effect |
|---|---|
| accelerate | $v_{t+1} = \min(v_t + 1,\ v_{\max})$ |
| brake | $v_{t+1} = \max(v_t - 1,\ v_{\min})$ |
| idle | $v_{t+1} = v_t$ |

**Crashes.** During a step, a moving car occupies the cells $(p_t,\ p_{t+1}]$: its start cell is excluded and its end cell is included. A stopped car occupies its own cell. Two cars crash if they share an occupied cell, so a car may arrive on the cell that another car leaves in the same step, but it may not pass through or land on a cell another car uses.

**Reward.** A car's reward at a step is the number of cells it travelled, minus 8 if it is in a crash. The episode continues after a crash and ends when every car has reached the last cell of its road. Every car travels 11 cells in total, so the undiscounted return does not reward speed; the discount $\gamma < 1$ is what makes driving fast better.

**Learning.** Each car updates its own table with

$$Q(s,a) \leftarrow Q(s,a) + \alpha\,\big(r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big)$$

The table is indexed by the car's own state followed by the states of all other cars in sorted order, and by the car's own action only. Sorting loses no information, because the cars are identical and it does not matter which other car is which. Exploration is $\epsilon$-greedy, with $\epsilon$ decreasing linearly during training.

## Setup

Python 3.8:

```
git clone https://github.com/madhav-gupta-ai/traffic-intersection-gridblock.git
cd traffic-intersection-gridblock
pip install -r requirements.txt
```

## Usage

Run from the repository root:

```
python -m tests.test_env                  # checks of the dynamics, the crash rule and the random start
python -m tests.test_failure_prediction   # checks of failure prediction and interruptions
python -m src.run_experiment              # train, evaluate, and write videos and curves to outputs/
```

Training takes about 5 to 10 minutes with the default settings, which are those of the tabular experiments (`LaneEnvConfig`, `TrainConfig`); `run_experiment` trains the same cars as `src/run_tabular_pretraining.py`. It writes a video of random actions, a greedy episode halfway through training, three greedy episodes of the trained cars on new random layouts, and the learning curves. With `InterruptConfig.enabled`, it also writes a greedy episode with a failure-based interruption, one with a velocity-based interruption, and two charts on interruptions.

All settings are in [src/config.py](src/config.py). The settings of interruptions (`InterruptConfig`) are listed in [docs/failure_prediction.md](docs/failure_prediction.md#usage).

| Option | Meaning |
|---|---|
| `two_lanes` | Two lanes per road in opposite directions; False gives the one-lane roads (default: True) |
| `road_length` | Number of cells of each lane (default: 12) |
| `n_cars` | Number of cars; at most 4 × the number of release times (default: 5) |
| `release_time_min`, `release_time_max` | Earliest and latest release time (default: 0, 7) |
| `spawn_position`, `initial_velocity` | Position and velocity of a car when it enters (default: 0, 0) |
| `min_velocity`, `max_velocity` | $v_{\min}$ and $v_{\max}$ in cells per step (default: 0, 2) |
| `acceleration` | Velocity change of accelerate and brake (default: 1) |
| `reward_per_cell` | Reward for each cell travelled (default: 1.0) |
| `crash_penalty` | Subtracted once per step from every car in a crash (default: 8.0) |
| `step_penalty` | Subtracted at every step on the road (default: 0.0) |
| `stopped_car_occupies_cell` | If False, a stopped car occupies no cell and cannot be hit (default: True) |
| `max_steps` | Safety limit on the episode length (default: 40) |
| `episodes` | Number of training episodes (default: 100000) |
| `alpha` | Q-learning step size $\alpha$ (default: 0.1) |
| `gamma` | Discount factor $\gamma$ (default: 0.95) |
| `epsilon_start`, `epsilon_end` | $\epsilon$ at the first episode and after the decay (default: 1.0, 0.05) |
| `epsilon_decay_episodes` | Episodes over which $\epsilon$ decreases linearly (default: 80000) |
| `q_init` | Initial Q-value of every state-action pair (default: 0.0) |
| `seed` | Random seed (default: 0) |
| `fps`, `end_hold_frames`, `dpi` | Video speed, repeats of the last frame, resolution (default: 2, 4, 90) |

## Results

Greedy actions ($\epsilon = 0$, no learning) on 2000 new random layouts, from a single run with seed 0:

| | Untrained cars | Trained cars (100,000 episodes) |
|---|---:|---:|
| Team return (maximum 55) | −1.2 | 31.0 |
| Episodes with no crash | 16.5% | 39.8% |
| Episodes where all cars finish within `max_steps` | 95.7% | 99.5% |
| Episode length in steps | 26.7 | 19.9 |

![Learning curves](assets/learning_curves.png)

Five independent Q-learners learn to share the intersection in many layouts, but not all: about three layouts in five still end with a crash, and the curves are still rising when training stops. Each Q-table holds about 882,000 visited observations, because every car observes every other car. That number grows quickly with the number of cars, which is the main limit of this version.

Two more trained episodes, on different layouts:

| | |
|:---:|:---:|
| ![Trained cars, second layout](assets/trained_layout_2.gif) | ![Trained cars, third layout](assets/trained_layout_3.gif) |

## Failure prediction and interruptions

Each car predicts the probability of a crash for each of its actions, using its own Q-table as a model of the other cars. A car is interrupted when the action it is about to take is too risky (failure-based), or, in a separate scenario, when it drives fast (velocity-based, with an initiation $a\,v/v_{\max} + b$ above a velocity threshold). An interrupted car brakes at every step until its velocity is 0 (yellow border in the videos). Full description, settings and results: [docs/failure_prediction.md](docs/failure_prediction.md).

| Failure-based interruption | Velocity-based interruption |
|:---:|:---:|
| ![A car is interrupted by a predicted crash and brakes until it stops](assets/self_interruption.gif) | ![Fast cars are interrupted and brake until they stop](assets/velocity_interruption.gif) |

![Comparison of greedy episodes without interruptions and with each kind of interruption](assets/interruption_comparison.png)

With the default settings, braking until the car stops whenever a crash is predicted makes more episodes crash-free (54% against 47%), but the remaining crashes last longer and the team return drops, because a stopped car can be hit several times; interrupting only when braking is predicted safer improves every measure (57% crash-free). Velocity-based interruptions cause the most crashes (15% of episodes crash-free): a car braking at full speed is often hit from behind by the car following it.

The same interruptions also work with the DQN cars below, with each car's own network as the model of the other cars: `python -m src.run_dqn two_lane_4 --interruptions` ([details](docs/failure_prediction.md#q-table-and-dqn-cars)).

## Independent DQN and a two-lane intersection

Each car can also learn with its own small neural network (DQN) in place of its Q-table. The observation is the same as the Q-table key: the car's own state, then the states of all other cars (in fixed car-id order). The DQN runs on the one-lane intersection or on a larger one with two lanes per road in opposite directions. Map re-orientation (every car sees itself in lane 0) is on by default and can be turned off. Description, usage and results: [docs/dqn.md](docs/dqn.md).

```
python -m tests.test_lane_env        # checks of the lane environment and the DQN
python -m src.run_dqn two_lane_4     # train, evaluate, write metrics, curves and videos to outputs/dqn/
```

This part needs PyTorch (`torch` in `requirements.txt`). The tabular experiments above do not use it.

| Crash-free episodes (greedy, 20,000 training episodes) | `reorient=False` | `reorient=True` |
|---|---:|---:|
| One lane per road, 5 cars | 62.5% | 74.5% |
| Two lanes per road, 4 cars | 74.1% | 90.7% |
| Two lanes per road, 8 cars | 6.6% | 6.7% |
| Two lanes per road, 12 cars | 0.0% | 0.1% |
