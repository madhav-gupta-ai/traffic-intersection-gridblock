# Independent DQN on the full grid

Branch `dqn-full-grid`. This report covers a two-lane intersection and independent DQN learners that observe the full grid. There are no interruptions in these experiments.

## Summary

- 4 cars on the two-lane intersection: solved (98.5% of layouts with no crash).
- 5 cars on the one-lane intersection: 85.7% with no crash after 20,000 episodes. The Q-table with the same state reached 83.9% after 300,000 episodes.
- 12 cars on the two-lane intersection: **not solved**. 9% with no crash after 20,000 episodes, 22% after 40,000 episodes. The training curve was flat when training stopped.
- The rotated view is necessary: 9.2% with no crash against 0.6% with the fixed view.
- The same networks with only 8 cars on the road: 70% with no crash.

## Environment

Code: [src/lane_env.py](../src/lane_env.py). Dynamics, crash rule and reward are the same as in the one-lane environment (see the [README](../README.md)).

| Item | Value |
|---|---|
| Roads | 2 roads, each with 2 lanes in opposite directions (right-hand traffic) |
| Lanes | 4 lanes of 12 cells: north, west, south, east |
| Intersection | 2 × 2 cells. Each lane crosses the lane from its left at cell 5 and the lane from its right at cell 6 |
| Lane changes | None |
| Cars | 12 (default). Each car draws a random lane and a random release time in 0..7 |
| Release rule | Never two cars with the same lane and the same release time |
| Actions | accelerate, brake, idle. Velocity between 0 and 2 |
| Reward | Cells travelled, minus 8 at every step in a crash |
| Maximum team return | 11 per car (132 for 12 cars) |
| Episode end | All cars reached the end of their lane, or 40 steps |

## Observation

Each car sees the full grid. For every lane and every cell of the lane, there are 3 numbers:

1. 1 if a car is on the cell, else 0.
2. The velocity of that car.
3. 1 if that car is the observing car, else 0.

The input has 4 × 12 × 3 = 144 numbers (66 for the one-lane layout).

**Rotated view** (default): the lanes are listed starting from the car's own lane. This is the grid turned so that every car sees itself in the same lane. **Fixed view**: the lanes are always listed in the same order.

## Learner

Code: [src/dqn.py](../src/dqn.py). Every car has its own network, its own target network and its own replay buffer. Nothing is shared between cars. A test checks that data of one car does not change the network of another car ([tests/test_lane_env.py](../tests/test_lane_env.py)).

| Setting | Value |
|---|---|
| Network | 144 → 128 → 128 → 3, ReLU |
| Loss, optimizer | Huber loss, Adam, learning rate 5e-4 |
| Discount $\gamma$ | 0.95 |
| Replay buffer | 20,000 transitions per car, batch 64 |
| Updates | One update every 2 environment steps, after 2,000 warm-up steps |
| Target network | Copied every 500 updates |
| Exploration | $\epsilon$-greedy, $\epsilon$ from 1.0 to 0.05, linear over 80% of the episodes |
| Episodes | 20,000 (40,000 in the long run) |

All settings are in `LaneEnvConfig` and `DQNConfig` in [src/config.py](../src/config.py).

## Results

All numbers use greedy actions ($\epsilon = 0$, no learning) on 2,000 new random layouts. "Always accelerate" is a baseline where every car accelerates at every step. "Untrained" is a network before training.

### Experiment 1: one lane, 5 cars (check against the Q-table)

| | Crash-free | Team return (max 50) | All reach the end |
|---|---:|---:|---:|
| Trained DQN (20,000 episodes) | 85.7% | 44.4 | 99.6% |
| Always accelerate | 12.7% | 32.4 | 100% |
| Untrained | 15.0% | −41.3 | 0% |
| Q-table, same state (300,000 episodes, from the README) | 83.9% | 44.3 | 99.9% |

The DQN reaches the level of the Q-table with 15 times fewer episodes.

![One lane, 5 cars](../assets/dqn/one_lane_5_trained.gif)

### Experiment 2: two lanes, 4 cars

| | Crash-free | Team return (max 44) | All reach the end |
|---|---:|---:|---:|
| Trained DQN | 98.5% | 43.6 | 99.9% |
| Always accelerate | 67.0% | 38.2 | 100% |
| Untrained | 42.2% | −250.1 | 0% |

| Trained cars | Learning curves |
|:---:|:---:|
| ![Two lanes, 4 cars](../assets/dqn/two_lane_4_trained.gif) | ![Curves, 4 cars](../assets/dqn/two_lane_4_curves.png) |

### Experiments 3 and 5: two lanes, 12 cars, three seeds

| | Crash-free | Team return (max 132) | All reach the end | Steps |
|---|---:|---:|---:|---:|
| Trained, seed 0 | 9.2% | 62.8 | 99.5% | 17.9 |
| Trained, seed 1 | 8.5% | 60.7 | 98.6% | 17.9 |
| Trained, seed 2 | 8.9% | 59.3 | 99.8% | 17.3 |
| Always accelerate | 0.4% | 72.1 | 100% | 12.9 |
| Untrained | 0.0% | −1438.8 | 0% | 40.0 |

- The result is stable over the seeds, and it is weak. More than 90% of the layouts have at least one crash.
- The team return of the trained cars is lower than the return of "always accelerate". The cars are much better than untrained cars, but they have not learned a good policy.

### Long run: two lanes, 12 cars, 40,000 episodes (seed 0)

| | Crash-free | Team return (max 132) | Crash steps per episode | Steps |
|---|---:|---:|---:|---:|
| Trained, 40,000 episodes | 22.1% | 82.3 | 2.78 | 16.2 |
| Trained, 20,000 episodes | 9.2% | 62.8 | | 17.9 |
| Always accelerate | 0.4% | 72.1 | 3.20 | 12.9 |

- Twice the training gives a clear gain, and the trained cars are now better than "always accelerate".
- 78% of the layouts still have a crash. The training curve improves while $\epsilon$ decreases and is flat after $\epsilon$ reaches 0.05 (about 3.4 crash steps per episode in the last 7,000 episodes). More episodes with the same settings will probably not solve it.
- This is one seed.

| Before training (random actions) | Trained, 40,000 episodes |
|:---:|:---:|
| ![12 cars, random](../assets/dqn/two_lane_12_random.gif) | ![12 cars, trained](../assets/dqn/two_lane_12_long_trained.gif) |

| Trained, 40,000 episodes, second layout | Learning curves, 40,000 episodes |
|:---:|:---:|
| ![12 cars, trained, second layout](../assets/dqn/two_lane_12_long_trained_2.gif) | ![Curves, 12 cars](../assets/dqn/two_lane_12_long_curves.png) |

The videos show the first recorded layouts. They were not selected.

### Experiment 4: rotated view against fixed view (12 cars, 20,000 episodes, seed 0)

| View | Crash-free | Team return (max 132) | All reach the end |
|---|---:|---:|---:|
| Rotated (own lane first) | 9.2% | 62.8 | 99.5% |
| Fixed lane order | 0.6% | 5.0 | 95.9% |

With the fixed view, a network must learn the four driving directions separately. The fixed view has one seed only.

### Experiment 6: fewer cars than during training

The networks trained with 12 cars drive with only 8 cars on the road (cars 0 to 7 keep their networks, no new training).

| | Crash-free | Team return (max 88) |
|---|---:|---:|
| Trained 20,000 episodes, 8 cars | 53.5% | 67.3 |
| Trained 40,000 episodes, 8 cars | 70.0% | 74.9 |
| Always accelerate, 8 cars | 12.2% | 62.4 |

The full-grid input accepts a different number of cars without any change. The networks work better with fewer cars, but this only tests fewer cars, not more.

## Limits

- 12 cars are not solved. We did not tune any hyperparameter.
- One seed for all experiments, except three seeds for 12 cars at 20,000 episodes.
- Possible reasons for the weak 12-car result (not tested): 12 learners that explore at the same time make the environment non-stationary for each learner; the crash penalty (8 per step) is small against the 11 cells of reward; the network sees the whole grid, where most cells do not matter for the car.
- Training time on a laptop CPU: 17 minutes for 4 cars, 63 to 69 minutes for 12 cars, 88 minutes for the long run.

## To do (not done yet)

1. Q-table, option B: three role slots (car ahead, nearest car from the left, nearest car from the right).
2. Q-table with a local window around the car.
3. DQN with a local grid in place of the full grid.

## How to run

```
python -m tests.test_lane_env        # checks of the lane environment and the DQN
python -m src.run_dqn two_lane_4     # or: one_lane_5, two_lane_12, two_lane_12_fixed_view,
                                     #     two_lane_12_seed1, two_lane_12_seed2, two_lane_12_long
```

Results go to `outputs/dqn/<experiment>/` (metrics, model, learning curves, videos).
