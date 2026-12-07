"""Checks of the lane environment and the independent DQN.
Run from the repository root: python -m tests.test_lane_env"""
import os
import tempfile

import numpy as np
import torch

from src.config import DQNConfig, InterruptConfig, LaneEnvConfig
from src.dqn import DQNTeammateModel, IndependentDQN, evaluate, run_episode
from src.failure_prediction import (SelfInterruption, clone_env, one_step_failure_probs,
                                    rollout_failure_probs, step_info)
from src.intersection_env import ACCELERATE, ACTIVE, BRAKE, IDLE, POS_WAITING, WAITING
from src.lane_env import LaneEnv, make_lanes
from src.run_dqn import dqn_interruption_outputs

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

# ---------------------------------------------------------------- interruptions with DQN
def fixed_action(agents, car, action):
    """Network `car` always prefers `action`: zero last-layer weights, bias = one-hot."""
    with torch.no_grad():
        agents.net.weights[-1][car].zero_()
        agents.net.biases[-1][car].zero_()
        agents.net.biases[-1][car][0, action] = 1.0


# q_values(k, obs) is network k alone, equal to row k of the stacked forward pass.
torch.manual_seed(1)
env = make([(N, 4, 1), (E, 4, 1), (S, 2, 2)])
obs = env.car_obs()
agents = IndependentDQN(3, obs.shape[1], DQNConfig(hidden=16))
stacked = agents.net(torch.from_numpy(obs).float().unsqueeze(0).expand(3, -1, -1)).detach().numpy()
for k in range(3):
    assert np.allclose(agents.q_values(k, obs), stacked[k], atol=1e-6)

# Teammate model: car `me` predicts the others with its OWN network. Network 0 always
# accelerates, network 1 always brakes.
env = make([(N, 4, 1), (E, 4, 1)])
agents = IndependentDQN(2, env.car_obs().shape[1], DQNConfig(hidden=16))
fixed_action(agents, 0, ACCELERATE)
fixed_action(agents, 1, BRAKE)
model = DQNTeammateModel(agents, reorient=True)
assert np.allclose(model.action_probs(env, 0, [1], 0.0), [[1, 0, 0]])   # car 1 seen by network 0
assert np.allclose(model.action_probs(env, 1, [0], 0.0), [[0, 1, 0]])   # car 0 seen by network 1
assert np.allclose(model.action_probs(env, 0, [1], 0.3), [[0.8, 0.1, 0.1]])
assert model.action_probs(env, 0, [], 0.0).shape == (0, 3)

# Copies of the lane env: stepping a copy leaves the original unchanged.
copy_env = clone_env(env)
step_info(copy_env, {0: ACCELERATE, 1: ACCELERATE})
assert (env.pos, env.vel, env.t) == ([4, 4], [1, 1], 0) and copy_env.t == 1

# One-step failure prediction on the lane env. Car 0 (north, cell 4, v = 1), car 1 (east,
# cell 4, v = 1). Network 0 predicts that car 1 accelerates to cells 5..6 of the east lane,
# through (6, 5): car 0 crashes if it moves onto (6, 5) (accelerate or idle), not if it
# brakes and stays on (6, 4). Network 1 (brake) must not be used for car 0's prediction.
assert np.allclose(one_step_failure_probs(env, 0, model, 0.0), [1, 0, 1])
fixed_action(agents, 0, BRAKE)                                          # now network 0 says brake
assert np.allclose(one_step_failure_probs(env, 0, model, 0.0), [0, 0, 0])
fixed_action(agents, 0, ACCELERATE)
mc, se = rollout_failure_probs(env, 0, model, 0.0, horizon=1, n_rollouts=50,
                               rng=np.random.default_rng(0))
assert np.allclose(mc, [1, 0, 1])
try:                                                                    # no failure table for DQN
    SelfInterruption(InterruptConfig(predictor="table")).override(env, model, {0: IDLE}, 0.0,
                                                                  np.random.default_rng(0))
    raise AssertionError("expected ValueError")
except ValueError:
    pass

# Interruptions in DQN episodes. Velocity-based with I = 1 for every moving car (threshold 0,
# a = 0, b = 1, theta = 1): the cars always choose accelerate, so every BRAKE in the replay
# buffer is an interruption, and the buffer stores the executed action.
small = LaneEnvConfig(two_lanes=False, road_length=11, n_cars=3, release_time_max=4)
n_inputs = LaneEnv(small).car_obs().shape[1]
agents = IndependentDQN(3, n_inputs, DQNConfig(hidden=16, warmup_steps=10 ** 9))
for car in range(3):
    fixed_action(agents, car, ACCELERATE)
always = InterruptConfig(initiation="velocity", theta=1.0, velocity_threshold=0.0,
                         velocity_a=0.0, velocity_b=1.0)
ep = run_episode(LaneEnv(small, np.random.default_rng(0)), agents, 0.0, np.random.default_rng(0),
                 reorient=True, learn=True, record=True, interrupter=SelfInterruption(always))
filled = [agents.buffers.action[k, :agents.buffers.size[k]] for k in range(3)]
assert ep["overridden_steps"] > 0
assert sum(int((a == BRAKE).sum()) for a in filled) == ep["overridden_steps"]
assert any(f["interrupted"] for f in ep["frames"])

# End to end: greedy evaluation with each kind of interruption (untrained networks).
torch.manual_seed(0)
agents = IndependentDQN(3, n_inputs, DQNConfig(hidden=16))
for cfg in (InterruptConfig(), InterruptConfig(initiation="velocity")):
    ev = evaluate(small, agents, 3, seed=0, reorient=True, interrupter=SelfInterruption(cfg))
    assert 0.0 <= ev["overridden"] <= ev["interrupted"] <= 1.0
# The experiment outputs (chart, calibration plot, videos) run with DQN cars.
with tempfile.TemporaryDirectory() as tmp:
    dqn_interruption_outputs(small, DQNConfig(hidden=16), agents, InterruptConfig(eval_episodes=3), tmp)
    for name in ("interruption_comparison.png", "failure_calibration.png"):
        assert os.path.getsize(os.path.join(tmp, name)) > 0

print("all checks passed")
