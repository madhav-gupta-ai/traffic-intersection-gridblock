"""Checks of the dynamics, the crash rule and the random start. Run from the repository root: python -m tests.test_env"""
import numpy as np

from src.config import EnvConfig
from src.intersection_env import (ACCELERATE, ACTIVE, BRAKE, HORIZONTAL, IDLE, VERTICAL, WAITING,
                              IntersectionEnv)

V, H = VERTICAL, HORIZONTAL


def make(pos, vel, **cfg_kwargs):
    """Env with 4 cars on roads V, H, V, H at the given positions and velocities.
    Use None to keep a car off the road."""
    env = IntersectionEnv(EnvConfig(n_cars=4, **cfg_kwargs))
    env.reset([(V, 0), (H, 0), (V, 1), (H, 1)])
    for i, (p, v) in enumerate(zip(pos, vel)):
        if p is None:
            env.status[i] = WAITING
            env.spawn_time[i] = 10 ** 9      # never enters
        else:
            env.status[i], env.pos[i], env.vel[i] = ACTIVE, p, v
    return env


def crashed(env, actions):
    return env.step(actions)[3]["crashed"]


# Dynamics: accelerate, idle, brake, and the velocity limits.
env = make([0, None, None, None], [0, 0, 0, 0])
env.step({0: ACCELERATE}); assert (env.pos[0], env.vel[0]) == (1, 1)
env.step({0: ACCELERATE}); assert (env.pos[0], env.vel[0]) == (3, 2)
env.step({0: ACCELERATE}); assert (env.pos[0], env.vel[0]) == (5, 2)   # max velocity
env.step({0: IDLE});       assert (env.pos[0], env.vel[0]) == (7, 2)
env.step({0: BRAKE});      assert (env.pos[0], env.vel[0]) == (8, 1)
env.step({0: BRAKE});      assert (env.pos[0], env.vel[0]) == (8, 0)
env.step({0: BRAKE});      assert (env.pos[0], env.vel[0]) == (8, 0)   # min velocity

# Reward = cells travelled.
env = make([0, None, None, None], [1, 0, 0, 0])
assert env.step({0: ACCELERATE})[1] == {0: 2.0}

# Same road: car 2 arrives at the cell car 0 just left -> allowed.
assert crashed(make([3, None, 2, None], [1, 0, 1, 0]), {0: IDLE, 2: IDLE}) == []

# Same road: car 2 (2 -> 4) ends on the cell where car 0 (3 -> 4) ends -> crash.
assert crashed(make([3, None, 2, None], [1, 0, 2, 0]), {0: IDLE, 2: IDLE}) == [0, 2]

# Crossing: both cars end on the intersection cell (index 5) -> crash, penalty for both.
env = make([4, 4, None, None], [1, 1, 0, 0])
_, rewards, _, info = env.step({0: IDLE, 1: IDLE})
assert info["crashed"] == [0, 1] and rewards == {0: 1 - 8, 1: 1 - 8}

# Crossing: car 0 passes over the intersection (4 -> 6) while car 1 ends on it -> crash.
assert crashed(make([4, 4, None, None], [2, 1, 0, 0]), {0: IDLE, 1: IDLE}) == [0, 1]

# Crossing: car 0 leaves the intersection (5 -> 6) while car 1 arrives on it (4 -> 5) -> allowed.
assert crashed(make([5, 4, None, None], [1, 1, 0, 0]), {0: IDLE, 1: IDLE}) == []

# Stopped car on the intersection, other car drives onto it.
stopped = dict(pos=[5, 4, None, None], vel=[0, 1, 0, 0])
assert crashed(make(**stopped), {0: IDLE, 1: IDLE}) == [0, 1]                       # default rule
assert crashed(make(stopped_car_occupies_cell=False, **stopped), {0: IDLE, 1: IDLE}) == []  # literal rule

# Random start: 5 cars, release times in 0..4, never two cars with the same (road, time).
env = IntersectionEnv(EnvConfig(), np.random.default_rng(0))
seen_roads, seen_times = set(), set()
for _ in range(2000):
    env.reset()
    slots = list(zip(env.road, env.spawn_time))
    assert len(slots) == 5 and len(set(slots)) == 5
    assert all(0 <= t <= 4 for t in env.spawn_time)
    seen_roads.update(env.road)
    seen_times.update(env.spawn_time)
    # Cars are on the road at t = 0 exactly when their release time is 0.
    assert [s == ACTIVE for s in env.status] == [t == 0 for t in env.spawn_time]
assert seen_roads == {V, H} and seen_times == {0, 1, 2, 3, 4}

# Observation: own (road, p, v), then the other cars' (road, p, v), sorted.
# The road of a car is visible and constant, also while it waits or after it finishes.
env = IntersectionEnv(EnvConfig(n_cars=3, road_length=3))
env.reset([(V, 0), (H, 0), (V, 1)])
assert env.observation(0) == ((V, 0, 0), ((H, 0, 0), (V, -1, 0)))          # car 2 is waiting
env.step({0: ACCELERATE, 1: IDLE})
assert env.observation(2) == ((V, 0, 0), ((H, 0, 0), (V, 1, 1)))
env.step({0: ACCELERATE, 1: IDLE, 2: IDLE})                                # car 0 reaches the end
assert env.observation(1) == ((H, 0, 0), ((V, -2, 0), (V, 0, 0)))          # car 0 is finished

# A full episode ends when all cars reach the end; each car enters at its release time.
env = IntersectionEnv(EnvConfig())
env.reset([(V, 0), (H, 0), (V, 2), (H, 3), (V, 4)])
entered, done = {}, False
while not done:
    for i in env.active():
        entered.setdefault(i, env.t)
    _, _, done, info = env.step({i: ACCELERATE for i in env.active()})
assert entered == {0: 0, 1: 0, 2: 2, 3: 3, 4: 4} and info["all_reached_end"]

print("all checks passed")
