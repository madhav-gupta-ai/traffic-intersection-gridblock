# Independent DQN on the list of all cars

This part replaces the Q-table of each car with a small neural network (DQN). The observation is the same as the Q-table key: the state of the car itself, then the states of all other cars. The environment can have one lane per road (the original intersection) or two lanes per road in opposite directions. There are no interruptions in these experiments.

Code:

| File | Content |
|---|---|
| [src/lane_env.py](../src/lane_env.py) | Environment with one or two lanes per road; observation `car_obs` |
| [src/dqn.py](../src/dqn.py) | Independent DQN: training, greedy evaluation |
| [src/run_dqn.py](../src/run_dqn.py) | Experiments: train, evaluate, write metrics, curves and videos |
| [src/config.py](../src/config.py) | `LaneEnvConfig` (environment) and `DQNConfig` (learner) |
| [tests/test_lane_env.py](../tests/test_lane_env.py) | Checks of the geometry, crashes, observation and independence of the networks |

## Environment

Dynamics, crash rule and reward are the same as in [src/intersection_env.py](../src/intersection_env.py) (see the [README](../README.md#how-it-works)).

| Item | One lane per road (`two_lanes=False`) | Two lanes per road (`two_lanes=True`, default) |
|---|---|---|
| Lanes | 2: up, right | 4: north, west, south, east (right-hand traffic) |
| Cells per lane | 11 | 12 |
| Intersection | 1 cell (index 5) | 2 × 2 cells. A lane crosses the lane from its left at index 5 and the lane from its right at index 6 |
| Cars, release times | 5 cars, 0..4 | 12 cars, 0..7 (4 or 8 cars in some experiments) |

- Every car draws a random lane and a random release time at the start of an episode. Two cars in the same lane never have the same release time.
- There are no lane changes.
- Actions: accelerate, brake, idle. Velocity between 0 and 2.
- Reward: number of cells travelled, minus 8 at every step in a crash. Every car travels (cells per lane − 1) cells, so the maximum team return is 50 (5 cars, one lane), 44, 88 or 132 (4, 8 or 12 cars, two lanes).
- The episode ends when all cars reached the end of their lane, or after 40 steps.

## Observation: the list of all cars

The state of a car is (lane, $p$, $v$): its lane, its position $p$ (cell index along its lane) and its velocity $v$. The lane is constant during an episode and always visible. A car that is not released yet has $p = -1$, a finished car has $p = -2$ (as in the Q-table).

The observation of car $i$ is

$$o_i = \big(s_i,\ s_0, s_1, \dots, s_{i-1}, s_{i+1}, \dots, s_{N-1}\big)$$

the car's own state first, then the states of the other cars in car-id order. Each state $s_j$ is written as `n_lanes + 2` numbers: the lane one-hot, then $p$, then $v$. Input size: $N \cdot (\text{n\_lanes} + 2)$, so 20 for 5 cars on one lane per road and 72 for 12 cars on two lanes per road.

Differences from the Q-table key:

| | Q-table | DQN |
|---|---|---|
| Own state | first | first |
| Other cars | sorted (cars are identical) | fixed car-id order |
| Lane | an integer | one-hot |
| Number of cars | fixed | fixed (the input size depends on it) |

The fixed order is fine for independent learners: network $i$ only ever sees observations of car $i$, so the slot of every other car always means the same car.

### Map re-orientation (`reorient`, on by default)

- `reorient=False` (as the Q-table): every car numbers the lanes in the same way.
- `reorient=True` (default): every car numbers the lanes from its own lane, $\text{lane}' = (\text{lane} - \text{own lane}) \bmod \text{n\_lanes}$. This is the map turned (two lanes per road) or mirrored (one lane per road) so that the car always drives in lane 0. Positions and velocities do not change. A car never changes lane, so the re-orientation of a car is fixed during an episode and is chosen again at the next episode with its new lane.

With re-orientation, a car sees the same input in the same traffic situation whatever its lane, so its network does not have to learn every lane separately.

## Learner

Every car has its own network, its own target network and its own replay buffer. Nothing is shared between cars. For speed, the networks of all cars are stored together and evaluated in one call, but the gradient of network $i$ only comes from the data of car $i$ ([tests/test_lane_env.py](../tests/test_lane_env.py) checks this).

For each car $i$, the network $Q_i(o, a)$ is trained on its own replay buffer with the DQN target

$$y = r + \gamma \max_{a'} \bar Q_i(o', a')\quad (\,y = r \text{ when the car has finished}),$$

where $\bar Q_i$ is the target network of car $i$. Exploration is $\epsilon$-greedy with $\epsilon$ decreasing linearly.

| Setting (`DQNConfig`) | Value |
|---|---|
| `hidden` | 2 hidden layers of 128 units, ReLU |
| `learning_rate` | 5e-4 (Adam), Huber loss |
| `gamma` | 0.95 |
| `batch_size`, `buffer_size` | 64, 20,000 transitions per car |
| `warmup_steps`, `update_every` | 2,000 environment steps before learning, then one update every 2 steps |
| `target_update_every` | target networks copied every 500 updates |
| `epsilon_start`, `epsilon_end`, `epsilon_decay_episodes` | 1.0 to 0.05 over 16,000 episodes |
| `episodes` | 20,000 |
| `reorient` | True |
| `seed` | 0 |

## Results: map re-orientation off and on

All numbers use greedy actions ($\epsilon = 0$, no learning) on 2,000 new random layouts, after 20,000 training episodes, seed 0 (one run per line). "Crash-free" is the share of episodes with no crash. "Always accelerate" is a baseline where every car accelerates at every step.

### Summary

| Environment | `reorient=False` | `reorient=True` | Always accelerate |
|---|---:|---:|---:|
| One lane per road, 5 cars | 62.5% | 74.5% | 12.7% |
| Two lanes per road, 4 cars | 74.1% | 90.7% | 67.0% |
| Two lanes per road, 8 cars | 6.6% | 6.7% | 12.2% |
| Two lanes per road, 12 cars | 0.0% | 0.1% | 0.4% |

(crash-free episodes)

- Re-orientation helps with 5 and 4 cars: 12 and 17 more points of crash-free episodes.
- With 8 and 12 cars both versions fail: the trained cars are worse than "always accelerate". With 8 cars, re-orientation gives fewer crash steps and a higher team return, but not more crash-free episodes.
- This is one seed per line. The differences with 5 and 4 cars are large, but not checked over several seeds.

### One lane per road, 5 cars

| | Crash-free | Team return (max 50) | Crash steps per episode | All reach the end | Steps |
|---|---:|---:|---:|---:|---:|
| `reorient=False` | 62.5% | 40.8 | 0.56 | 91.5% | 13.6 |
| `reorient=True` | 74.5% | 43.9 | 0.38 | 98.5% | 11.4 |
| Untrained network | 12.2% | −25.9 | 4.01 | 32.7% | 31.7 |
| Always accelerate | 12.7% | 32.4 | 1.10 | 100% | 9.8 |

For comparison (other code, same one-lane environment): the Q-table with the same information reached 83.9% after 300,000 episodes. The README now reports the Q-table on the two-lane intersection with 100,000 episodes, the setting of the tabular experiments.

| `reorient=False` | `reorient=True` |
|:---:|:---:|
| ![One lane, 5 cars, re-orientation off](../assets/dqn/one_lane_5_no_reorient_trained.gif) | ![One lane, 5 cars, re-orientation on](../assets/dqn/one_lane_5_trained.gif) |

### Two lanes per road, 4 cars

| | Crash-free | Team return (max 44) | Crash steps per episode | All reach the end | Steps |
|---|---:|---:|---:|---:|---:|
| `reorient=False` | 74.1% | 38.9 | 0.31 | 93.2% | 14.6 |
| `reorient=True` | 90.7% | 41.4 | 0.16 | 88.7% | 15.6 |
| Untrained network | 63.5% | 21.7 | 0.97 | 18.4% | 35.9 |
| Always accelerate | 67.0% | 38.2 | 0.36 | 100% | 11.9 |

- With 4 cars on 4 lanes, many layouts have no conflict, so even "always accelerate" is crash-free in 67% of the layouts.
- Without re-orientation, the trained cars are only slightly better than "always accelerate" (74.1% against 67.0%).
- In about 1 episode in 10, some car does not reach the end within 40 steps: it stops and waits.

| `reorient=False` | `reorient=True` |
|:---:|:---:|
| ![Two lanes, 4 cars, re-orientation off](../assets/dqn/two_lane_4_no_reorient_trained.gif) | ![Two lanes, 4 cars, re-orientation on](../assets/dqn/two_lane_4_trained.gif) |

![Learning curves, two lanes, 4 cars, re-orientation on](../assets/dqn/two_lane_4_curves.png)

### Two lanes per road, 8 cars

| | Crash-free | Team return (max 88) | Crash steps per episode | All reach the end | Steps |
|---|---:|---:|---:|---:|---:|
| `reorient=False` | 6.6% | 12.4 | 4.10 | 68.0% | 24.0 |
| `reorient=True` | 6.7% | 24.3 | 3.56 | 85.5% | 20.1 |
| Untrained network | 2.1% | −232.4 | 15.63 | 0% | 40.0 |
| Always accelerate | 12.2% | 62.4 | 1.52 | 100% | 12.6 |

- 8 cars are not learned. The trained cars crash at more than twice as many steps as "always accelerate", and often a car stops and does not reach the end within 40 steps.
- Re-orientation helps a little: fewer crash steps (3.56 against 4.10), and more episodes where all cars reach the end (85.5% against 68.0%).

![Two lanes, 8 cars, re-orientation on](../assets/dqn/two_lane_8_trained.gif)

### Two lanes per road, 12 cars

| | Crash-free | Team return (max 132) | Crash steps per episode | All reach the end | Steps |
|---|---:|---:|---:|---:|---:|
| `reorient=False` | 0.0% | −59.1 | 8.44 | 46.7% | 30.2 |
| `reorient=True` | 0.1% | −56.1 | 8.38 | 42.9% | 31.1 |
| Untrained network | 0.0% | −308.6 | 16.62 | 0.9% | 39.9 |
| Always accelerate | 0.4% | 72.1 | 3.20 | 100% | 12.9 |

- 12 cars are not learned. The trained cars are worse than "always accelerate": more than twice as many crash steps, and in more than half of the episodes some car does not reach the end within 40 steps.
- The learning curve is flat after $\epsilon$ reaches its final value (episode 16,000), so more episodes with the same settings will probably not help.

| Trained, `reorient=False` | Learning curves, `reorient=False` |
|:---:|:---:|
| ![Two lanes, 12 cars](../assets/dqn/two_lane_12_no_reorient_trained.gif) | ![Learning curves, 12 cars](../assets/dqn/two_lane_12_no_reorient_curves.png) |

The videos show the first recorded layouts; they were not selected.

### Comparison with the full-grid DQN (branch `dqn-full-grid`)

The branch `dqn-full-grid` has the same environment and learner, but every car observes the full grid (one input per cell) and re-orientation is on. Crash-free episodes after 20,000 episodes, seed 0:

| Environment | List of cars, `reorient=True` | Full grid |
|---|---:|---:|
| One lane per road, 5 cars | 74.5% | 85.7% |
| Two lanes per road, 4 cars | 90.7% | 98.5% |
| Two lanes per road, 12 cars | 0.1% | 9.2% |

The full grid learns better in all three cases. A possible reason (not tested): in the list of cars, a crash depends on exact differences of positions ($p$ is a single number), which a small network learns slowly, while on the grid every cell is its own input.

## Limits

- One seed per experiment. No hyperparameter was tuned for this observation: the settings are those of the full-grid DQN.
- Positions and velocities are given as raw numbers (from −2 to 11), not scaled.
- The number of cars is fixed: a network trained with 12 cars cannot be used with 8 cars, because the input size depends on the number of cars.
- Training time on a laptop CPU: 33 to 37 minutes for 4 and 5 cars (six runs in parallel), 34 to 35 minutes for 8 cars (two runs in parallel), 81 to 83 minutes for 12 cars (six runs in parallel).

## Usage

Install the requirements (Python 3.8; the DQN needs PyTorch, the Q-table code does not):

```
pip install -r requirements.txt
```

Run from the repository root:

```
python -m tests.test_lane_env              # checks of the lane environment and the DQN
python -m src.run_dqn two_lane_4           # train, evaluate, write metrics, curves and videos
python -m src.run_dqn two_lane_4 --interruptions          # also evaluate interruptions
python -m src.run_dqn two_lane_4 --interruptions --load   # interruptions with the saved model.pt
```

Failure prediction and interruptions with DQN cars are described in [docs/failure_prediction.md](failure_prediction.md#q-table-and-dqn-cars).

Experiments in [src/run_dqn.py](../src/run_dqn.py) (each one trains 20,000 episodes):

| Name | Environment | `reorient` |
|---|---|---|
| `one_lane_5` | one lane per road, 5 cars | True |
| `one_lane_5_no_reorient` | one lane per road, 5 cars | False |
| `two_lane_4` | two lanes per road, 4 cars | True |
| `two_lane_4_no_reorient` | two lanes per road, 4 cars | False |
| `two_lane_8` | two lanes per road, 8 cars | True |
| `two_lane_8_no_reorient` | two lanes per road, 8 cars | False |
| `two_lane_12` | two lanes per road, 12 cars | True |
| `two_lane_12_no_reorient` | two lanes per road, 12 cars | False |

Each run writes to `outputs/dqn/<name>/`:

| File | Content |
|---|---|
| `metrics.json` | settings, training time, and the greedy results of the trained cars, untrained cars and "always accelerate" |
| `model.pt` | weights of all networks (`agents.net.state_dict()`) |
| `learning_curves.png` | team return, crash steps, episode length and $\epsilon$ during training |
| `trained_1.gif`, `trained_2.gif` | greedy episodes of the trained cars on new random layouts |
| `random_1.gif` | an episode before training |

To add an experiment, add a line to `EXPERIMENTS` in [src/run_dqn.py](../src/run_dqn.py): a name, then the `LaneEnvConfig` settings and the `DQNConfig` settings that differ from the defaults. For example, 6 cars and 40,000 episodes:

```python
"two_lane_6_long": (dict(n_cars=6), dict(episodes=40000, epsilon_decay_episodes=32000)),
```

From Python:

```python
from src.config import DQNConfig, LaneEnvConfig
from src.dqn import evaluate, train

env_cfg = LaneEnvConfig(n_cars=4)                       # two lanes per road, 4 cars
cfg = DQNConfig(episodes=20000, reorient=True)
agents, log = train(env_cfg, cfg, progress_every=1000)  # log: team return, crash steps, ... per episode
print(evaluate(env_cfg, agents, episodes=2000, seed=2, reorient=cfg.reorient))
```

`evaluate` plays greedy episodes ($\epsilon = 0$, no learning) on new random layouts and returns the mean team return, the share of crash-free episodes, the mean number of crash steps, the share of episodes where all cars reach the end, and the mean episode length.
