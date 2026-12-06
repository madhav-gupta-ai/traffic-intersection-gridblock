"""Checks of the lane environment and the independent DQN.
Run from the repository root: python -m tests.test_lane_env"""
import numpy as np
import torch

from src.config import DQNConfig, LaneEnvConfig
from src.dqn import IndependentDQN
from src.intersection_env import ACCELERATE, ACTIVE, IDLE, POS_WAITING, WAITING
from src.lane_env import LaneEnv, make_lanes

N, W, S, E = 0, 1, 2, 3       # lanes of the two-lane layout


def make(cars, **cfg_kwargs):
    """Two-lane env with the given cars [(lane, p, v), ...] on the road."""
    env = LaneEnv(LaneEnvConfig(n_cars=len(cars), **cfg_kwargs))
    env.reset([(lane, 0) for lane, _, _ in cars])
    for i, (_, p, v) in enumerate(cars):
        env.status[i], env.pos[i], env.vel[i] = ACTIVE, p, v
    return env


def crashed(env):
    return env.step({i: IDLE for i in env.active()})[2]["crashed"]


# Geometry: 4 lanes of 12 cells, the two lanes of a road are next to each other.
lanes = make_lanes(LaneEnvConfig())
assert [len(lane) for lane in lanes] == [12] * 4
assert lanes[N][0] == (6, 0) and lanes[S][0] == (5, 11) and lanes[E][0] == (0, 5) and lanes[W][0] == (11, 6)
# The intersection is 2 x 2 cells. Lanes of the same road share no cell.
assert set(lanes[N]) & set(lanes[E]) == {(6, 5)} and set(lanes[N]) & set(lanes[W]) == {(6, 6)}
assert set(lanes[S]) & set(lanes[W]) == {(5, 6)} and set(lanes[S]) & set(lanes[E]) == {(5, 5)}
assert not set(lanes[N]) & set(lanes[S]) and not set(lanes[E]) & set(lanes[W])
# Turning the grid by 90 degrees, (x, y) -> (11 - y, x), moves lane k onto lane k + 1.
for k in range(4):
    assert [(11 - y, x) for x, y in lanes[k]] == lanes[(k + 1) % 4]
# Every lane crosses the lane from its left first (index 5), then the lane from its right (index 6).
for k in range(4):
    assert lanes[k][5] in lanes[(k + 3) % 4] and lanes[k][6] in lanes[(k + 1) % 4]

# One-lane layout equals src/intersection_env.py.
assert make_lanes(LaneEnvConfig(two_lanes=False, road_length=11))[1][3] == (3, 5)

# Crashes. Northbound and eastbound cars both end on the cell (6, 5) -> crash.
assert crashed(make([(N, 4, 1), (E, 5, 1)])) == [0, 1]
# Northbound car passes over (6, 5) and (6, 6); the westbound car ends on (6, 6) -> crash.
assert crashed(make([(N, 4, 2), (W, 4, 1)])) == [0, 1]
# Opposite lanes of the same road pass each other -> no crash.
assert crashed(make([(N, 4, 2), (S, 4, 2)])) == []
# Northbound car leaves (6, 5) while the eastbound car arrives on it -> allowed.
assert crashed(make([(N, 5, 1), (E, 5, 1)])) == []
# Same lane: the car behind lands on the cell where the car ahead ends -> crash.
assert crashed(make([(N, 3, 1), (N, 2, 2)])) == [0, 1]
# A stopped car on (6, 5) is hit by the eastbound car.
assert crashed(make([(N, 5, 0), (E, 5, 1)])) == [0, 1]

# Reward and end of the lane.
env = make([(N, 9, 2)])
rewards, done, info = env.step({0: IDLE})
assert rewards == {0: 2.0} and done and info["all_reached_end"]

# Random start: 12 cars, release times 0..7, never two cars with the same (lane, time).
env = LaneEnv(LaneEnvConfig(), np.random.default_rng(0))
for _ in range(500):
    env.reset()
    slots = list(zip(env.lane, env.spawn_time))
    assert len(set(slots)) == env.n_cars and all(0 <= t <= 7 and 0 <= lane <= 3 for lane, t in slots)
    assert [s == ACTIVE for s in env.status] == [t == 0 for t in env.spawn_time]

# Observation: list of all cars. Each car is [lane one-hot (N, W, S, E), p, v].
# Car 0 northbound at cell 3 with velocity 2, car 1 eastbound at cell 5 with velocity 1,
# car 2 waiting in the southbound lane (p = -1).
def scene(lanes):
    env = make([(lanes[0], 3, 2), (lanes[1], 5, 1), (lanes[2], 0, 0)])
    env.status[2], env.pos[2], env.vel[2] = WAITING, POS_WAITING, 0
    return env

env = scene([N, E, S])
fixed = env.car_obs(reorient=False).reshape(3, 3, 6).tolist()
assert fixed[0] == [[1, 0, 0, 0, 3, 2], [0, 0, 0, 1, 5, 1], [0, 0, 1, 0, -1, 0]]  # own car first
assert fixed[1] == [[0, 0, 0, 1, 5, 1], [1, 0, 0, 0, 3, 2], [0, 0, 1, 0, -1, 0]]  # then car-id order
assert (env.car_obs(reorient=True) == env.car_obs()).all()                       # on by default
# Re-oriented: lanes are numbered from the car's own lane, so every car drives in lane 0.
rot = env.car_obs(reorient=True).reshape(3, 3, 6).tolist()
assert rot[0] == fixed[0]                                       # car 0 already drives in lane 0
assert rot[1] == [[1, 0, 0, 0, 5, 1],                           # own lane -> 0
                  [0, 1, 0, 0, 3, 2],                           # northbound = lane from the right of east
                  [0, 0, 0, 1, -1, 0]]                          # southbound = lane from the left of east
# Turning the whole scene by 90 degrees changes the fixed view but not the re-oriented view.
turned = scene([W, N, E])
assert (turned.car_obs(reorient=True) == env.car_obs(reorient=True)).all()
assert not (turned.car_obs(reorient=False) == env.car_obs(reorient=False)).all()
# One-lane layout: 2 lanes, so 4 numbers per car.
assert LaneEnv(LaneEnvConfig(two_lanes=False, road_length=11, n_cars=5)).car_obs().shape == (5, 20)

# The networks are independent: an update with data of car 0 only changes network 0 only.
torch.manual_seed(0)
agents = IndependentDQN(3, 8, DQNConfig(batch_size=4, hidden=16))
before = [w.detach().clone() for w in agents.net.weights]
rng = np.random.default_rng(0)
for car in range(3):
    agents.buffers.add(car, np.zeros(8), 0, 0.0, np.zeros(8), True)     # target 0 for all cars
agents.buffers.add(0, np.ones(8), ACCELERATE, 5.0, np.zeros(8), True)   # extra data for car 0 only
agents.update(rng)
assert (agents.net.weights[0][0] != before[0][0]).any()                 # network 0 changed
# Car 0's extra data did not reach networks 1 and 2:
# rerun without car 0's extra transition and compare networks 1 and 2.
torch.manual_seed(0)
twin = IndependentDQN(3, 8, DQNConfig(batch_size=4, hidden=16))
for car in range(3):
    twin.buffers.add(car, np.zeros(8), 0, 0.0, np.zeros(8), True)
twin.update(np.random.default_rng(0))
for w, tw in zip(agents.net.weights, twin.net.weights):
    assert torch.equal(w[1], tw[1]) and torch.equal(w[2], tw[2])

print("all checks passed")
