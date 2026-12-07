"""Checks of failure prediction and self-interruption.
Run from the repository root: python -m tests.test_failure_prediction"""
import os
import tempfile
from dataclasses import replace

import numpy as np

from src.config import EnvConfig, InterruptConfig, TrainConfig
from src.failure_prediction import (FailureTable, SelfInterruption, clone_env,
                                    epsilon_greedy_probs, one_step_failure_probs,
                                    rollout_failure_probs)
from src.intersection_env import (ACCELERATE, ACTIVE, BRAKE, HORIZONTAL, IDLE, VERTICAL, WAITING,
                                  IntersectionEnv)
from src.q_learning import QAgent, evaluate, run_episode, train
from src.render import plot_calibration, plot_interruption_comparison, save_gif

V, H = VERTICAL, HORIZONTAL
rng = np.random.default_rng(0)


def make(pos, vel, **cfg_kwargs):
    """Env with 4 cars on roads V, H, V, H (same helper as tests/test_env.py)."""
    env = IntersectionEnv(EnvConfig(n_cars=4, **cfg_kwargs))
    env.reset([(V, 0), (H, 0), (V, 1), (H, 1)])
    for i, (p, v) in enumerate(zip(pos, vel)):
        if p is None:
            env.status[i] = WAITING
            env.spawn_time[i] = 10 ** 9
        else:
            env.status[i], env.pos[i], env.vel[i] = ACTIVE, p, v
    return env


# Epsilon-greedy probabilities match QAgent.act: greedy 1 - eps + eps/3, others eps/3.
assert np.allclose(epsilon_greedy_probs(np.array([1.0, 0.0, 0.0]), 0.3), [0.8, 0.1, 0.1])
assert np.allclose(epsilon_greedy_probs(np.zeros(3), 0.0), [1 / 3] * 3)    # ties: uniform

# Exact one-step probabilities. Cars 0 (V) and 1 (H) both at 4 with velocity 1, one cell
# before the intersection (index 5). Empty Q-table: car 1 is predicted uniform. Car 0:
# brake -> stays on 4, never hit; idle or accelerate -> enters cell 5, crash if car 1 idles
# or accelerates (2 of 3 actions).
env = make([4, 4, None, None], [1, 1, 0, 0])
agent = QAgent(TrainConfig())
p = one_step_failure_probs(env, 0, [agent] * 4, epsilon=0.0)
assert np.allclose(p[[ACCELERATE, BRAKE, IDLE]], [2 / 3, 0.0, 2 / 3]), p

# Prediction changes neither the live environment nor the Q-table.
assert (env.pos, env.vel, env.t) == ([4, 4, -1, -1], [1, 1, 0, 0], 0) and len(agent.q) == 0
clone_env(env).step({0: ACCELERATE, 1: BRAKE})
assert (env.pos[0], env.t) == (4, 0)

# Teammate model from the Q-table: if car 1 always brakes, car 0 is safe whatever it does.
agent.q[env.observation(1)] = np.array([0.0, 1.0, 0.0])
assert np.allclose(one_step_failure_probs(env, 0, [agent] * 4, epsilon=0.0), 0.0)

# Exact one-step = Monte Carlo with horizon 1.
agent = QAgent(TrainConfig())
env = make([4, 4, 3, None], [1, 1, 1, 0])
exact = one_step_failure_probs(env, 0, [agent] * 4, epsilon=0.2)
mc, se = rollout_failure_probs(env, 0, [agent] * 4, epsilon=0.2, horizon=1, n_rollouts=3000, rng=rng)
assert np.all(np.abs(exact - mc) <= 4 * se + 1e-9), (exact, mc, se)

# Failure table update: crash -> target 1; end of road -> 0; otherwise discounted.
ft = FailureTable(alpha=0.5, gamma_f=0.9)
ft.update("s", BRAKE, True, "s2", np.ones(3) / 3, terminal=False)
assert np.isclose(ft.row("s")[BRAKE], 0.5)
ft.table["s2"] = np.array([1.0, 0.0, 0.0])
assert np.isclose(ft.update("s", IDLE, False, "s2", np.array([0.5, 0.25, 0.25]), False), 0.45)
assert np.isclose(ft.row("s")[IDLE], 0.225)

# QAgent learns its failure table with the same update call as its Q-table.
agent = QAgent(TrainConfig(alpha=0.5), failure_gamma=0.9)
agent.update("s", IDLE, -7.0, "s2", terminal=False, crashed=True, epsilon=0.1)
assert np.isclose(agent.failure.row("s")[IDLE], 0.5) and agent.q["s"][IDLE] < 0

# Self-interruption: brake until velocity 0, then released. The failure table is set so
# that idling looks dangerous only in the first state.
env = make([0, None, None, None], [2, 0, 0, 0])
agent = QAgent(TrainConfig(), failure_gamma=0.9)
agent.failure.table[env.observation(0)] = np.array([0.0, 0.0, 0.9])
inter = SelfInterruption(InterruptConfig(theta=1.0, tau=0.2, predictor="table"))
steps = []
for t in range(4):
    actions = {0: IDLE}
    interrupted = inter.override(env, [agent] + [None] * 3, actions, 0.0, rng)
    steps.append((actions[0], 0 in interrupted))
    inter.record_outcome(env.step(actions)[3]["crashed"])
assert steps[:2] == [(BRAKE, True), (BRAKE, True)]        # velocity 2 -> 1 -> 0
assert env.vel[0] == 0 and steps[2] == (IDLE, False)      # released once stopped
assert [e["crashed"] for e in inter.log] == [False] * 4

# No start below the threshold; only_if_safer blocks braking when braking is riskier.
agent.failure.table[env.observation(0)] = np.array([0.0, 0.9, 0.5])
for cfg in (InterruptConfig(theta=1.0, tau=0.6, predictor="table"),
            InterruptConfig(theta=1.0, tau=0.2, predictor="table", only_if_safer=True)):
    actions = {0: IDLE}
    assert SelfInterruption(cfg).override(env, [agent] + [None] * 3, actions, 0.0, rng) == set()
    assert actions == {0: IDLE}

# Velocity-based initiation, x = v / max_velocity (max_velocity = 2): 0 at or below the
# threshold, then a * x + b clipped to [0, 1].
inter = SelfInterruption(InterruptConfig(velocity_threshold=0.5, velocity_a=0.5, velocity_b=0.0))
assert [inter.velocity_initiation(v, 2) for v in (0, 1, 2)] == [0.0, 0.0, 0.5]
inter = SelfInterruption(InterruptConfig(velocity_threshold=0.0, velocity_a=2.0, velocity_b=-0.5))
assert [inter.velocity_initiation(v, 2) for v in (0, 1, 2)] == [0.0, 0.5, 1.0]

# Velocity mode: the fast car (v = 2) is interrupted, the moderate one (v = 1) is not, and no
# crash prediction is made (agents are not even needed).
env = make([0, 0, None, None], [2, 1, 0, 0])
cfg = InterruptConfig(initiation="velocity", theta=1.0, velocity_threshold=0.5,
                      velocity_a=1.0, velocity_b=0.0)
inter = SelfInterruption(cfg)
actions = {0: ACCELERATE, 1: IDLE}
assert inter.override(env, [None] * 4, actions, 0.0, rng) == {0}
assert actions == {0: BRAKE, 1: IDLE} and inter.log[0]["p_executed"] is None
inter.record_outcome(env.step(actions)[3]["crashed"])
actions = {0: ACCELERATE, 1: IDLE}                    # car 0: v = 1, still braking until 0
assert inter.override(env, [None] * 4, actions, 0.0, rng) == {0} and actions[0] == BRAKE

# No interruption starts at velocity 0, even when the chosen action looks dangerous:
# braking would only hold the car in place (two stopped cars on one cell crash every step).
env = make([0, None, None, None], [0, 0, 0, 0])
agent = QAgent(TrainConfig(), failure_gamma=0.9)
agent.failure.table[env.observation(0)] = np.array([0.9, 0.9, 0.9])
actions = {0: ACCELERATE}
inter = SelfInterruption(InterruptConfig(theta=1.0, tau=0.2, predictor="table"))
assert inter.override(env, [agent] + [None] * 3, actions, 0.0, rng) == set()
assert actions[0] == ACCELERATE and not inter.log[-1]["overridden"]

# An interruption that starts when the car already chose BRAKE is not an override.
inter = SelfInterruption(InterruptConfig(initiation="velocity", theta=1.0, velocity_a=1.0))
env = make([0, None, None, None], [2, 0, 0, 0])
assert inter.override(env, [None] * 4, {0: BRAKE}, 0.0, rng) == {0}
assert inter.log[-1]["interrupted"] and not inter.log[-1]["overridden"]

# only_if_safer does not apply to velocity-based interruptions (the driver's decision,
# no prediction is made).
env = make([0, None, None, None], [2, 0, 0, 0])
cfg = InterruptConfig(initiation="velocity", theta=1.0, only_if_safer=True,
                      velocity_threshold=0.5, velocity_a=1.0, velocity_b=0.0)
assert SelfInterruption(cfg).override(env, [None] * 4, {0: IDLE}, 0.0, rng) == {0}

# End to end: training with failure tables, then greedy episodes with each predictor,
# a recorded episode, and the two charts.
small = EnvConfig(n_cars=2, release_time_max=1)
agents, _, _ = train(small, TrainConfig(episodes=300, seed=1), failure_gamma=0.9)
cfg = InterruptConfig(theta=1.0, tau=0.05, rollout_samples=10)
results = {"none": evaluate(small, agents, 5, seed=2)}
for predictor in ("one_step", "rollout", "table"):
    results[predictor] = evaluate(small, agents, 5, seed=2,
                                  interrupter=SelfInterruption(replace(cfg, predictor=predictor)))
    assert 0.0 <= results[predictor]["overridden"] <= results[predictor]["interrupted"] <= 1.0
results["velocity"] = evaluate(small, agents, 5, seed=2,
                               interrupter=SelfInterruption(replace(cfg, initiation="velocity")))
assert 0.0 <= results["velocity"]["overridden"] <= results["velocity"]["interrupted"] <= 1.0
env = IntersectionEnv(small, np.random.default_rng(3))
watcher = SelfInterruption(replace(cfg, theta=0.0))
ep = run_episode(env, agents, 0.0, rng, learn=False, record=True, interrupter=watcher)
assert ep["interrupted_steps"] == 0 and all(f["interrupted"] == [] for f in ep["frames"])
assert all(e["crashed"] is not None for e in watcher.log)
with tempfile.TemporaryDirectory() as tmp:
    save_gif(ep["frames"], small, os.path.join(tmp, "episode.gif"), "test")
    plot_interruption_comparison(results, os.path.join(tmp, "comparison.png"))
    plot_calibration({"one_step predictor": watcher.log}, os.path.join(tmp, "calibration.png"))
    assert len(os.listdir(tmp)) == 3

print("all checks passed")
