"""Failure prediction and interruptions (see docs/failure_prediction.md).

A car predicts the crash probability of each of its actions. It is interrupted either
when the action it is about to take is too risky (failure-based initiation) or when it
drives fast (velocity-based initiation), two separate scenarios; it then brakes until its
velocity is 0.

Teammate model: all cars run the same algorithm, so a car predicts another car's next
action with its OWN model (Q-table or network) applied to THE OTHER car's observation,
with epsilon-greedy. The model only predicts actions; Q-values are not crash
probabilities. A teammate model is any object with

    action_probs(env, me, cars, epsilon) -> array (len(cars), N_ACTIONS)
        car `me`'s prediction of the actions of `cars` in the current state of `env`;
    failure_probs(env, me) -> array (N_ACTIONS,)   (only for the "table" predictor).

QTableModel is the one of the tabular cars (src/q_learning.py); DQNTeammateModel is in
src/dqn.py. Wherever a teammate model is expected, a list of QAgent also works.

Everything here works with both environments (src/intersection_env.py and
src/lane_env.py). Predictions step a copy of the environment and never add keys to the
Q-tables.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .config import InterruptConfig
from .intersection_env import BRAKE, N_ACTIONS


# ------------------------------------------------------------------- teammate model
def q_row(q, obs, default: float = 0.0) -> np.ndarray:
    """Q-values of an observation, without adding it to a defaultdict Q-table."""
    values = q.get(obs)
    return np.full(N_ACTIONS, default) if values is None else np.asarray(values, dtype=float)


def epsilon_greedy_probs(values: np.ndarray, epsilon: float) -> np.ndarray:
    """Action probabilities of QAgent.act (greedy ties share the greedy probability)."""
    probs = np.full(len(values), epsilon / len(values))
    best = np.flatnonzero(values == values.max())
    probs[best] += (1.0 - epsilon) / len(best)
    return probs


class QTableModel:
    """Teammate model of tabular cars: car `me` predicts with its own Q-table.

    agents: list of QAgent, one per car (only the cars that make predictions are used).
    """

    def __init__(self, agents):
        self.agents = agents

    def action_probs(self, env, me: int, cars, epsilon: float) -> np.ndarray:
        agent = self.agents[me]
        rows = [epsilon_greedy_probs(q_row(agent.q, env.observation(j), agent.cfg.q_init), epsilon)
                for j in cars]
        return np.array(rows, dtype=float).reshape(-1, N_ACTIONS)

    def failure_probs(self, env, me: int) -> np.ndarray:
        if self.agents[me].failure is None:
            raise ValueError("predictor 'table' needs agents trained with failure tables")
        return self.agents[me].failure.probs(env.observation(me))


def teammate_model(model):
    """A teammate model as is; a list of QAgent becomes a QTableModel."""
    return model if hasattr(model, "action_probs") else QTableModel(model)


def with_interruption(probs: np.ndarray, theta: float) -> np.ndarray:
    """Action probabilities of a car that is also interrupted (brakes) with prob. theta."""
    if theta == 0.0:
        return probs
    probs = (1.0 - theta) * probs
    probs[..., BRAKE] += theta
    return probs


def clone_env(env):
    """Copy that can be stepped without changing `env` (step() does not use the rng).
    Works for both environments: every list of per-car state is copied."""
    new = copy.copy(env)
    for name, value in vars(env).items():
        if isinstance(value, list):
            setattr(new, name, list(value))
    return new


def step_info(env, actions: Dict[int, int]):
    """env.step for both environments: returns (done, info). IntersectionEnv.step returns
    (obs, rewards, done, info), LaneEnv.step returns (rewards, done, info)."""
    result = env.step(actions)
    return result[-2], result[-1]


# ------------------------------------------------------------------------ predictors
def one_step_failure_probs(env, me: int, model, epsilon: float,
                           theta: float = 0.0) -> np.ndarray:
    """Exact P(car `me` crashes at the next step | it takes a), for each action a.
    Every combination of the other active cars' actions is played on a copy of the
    environment and weighted by its probability under car `me`'s teammate model
    (with theta > 0, the other cars are also interrupted with probability theta).
    Costs 3^(m-1) * 3 environment steps with m cars on the road."""
    if me not in env.active():
        raise ValueError("car %d is not on the road" % me)
    model = teammate_model(model)
    others = [j for j in env.active() if j != me]
    other_probs = with_interruption(model.action_probs(env, me, others, epsilon), theta)
    p_crash = np.zeros(N_ACTIONS)
    for combo in itertools.product(range(N_ACTIONS), repeat=len(others)):
        weight = float(np.prod([probs[b] for probs, b in zip(other_probs, combo)]))
        if weight == 0.0:
            continue
        for a in range(N_ACTIONS):
            actions = dict(zip(others, combo))
            actions[me] = a
            if me in step_info(clone_env(env), actions)[1]["crashed"]:
                p_crash[a] += weight
    return p_crash


def rollout_failure_probs(env, me: int, model, epsilon: float,
                          horizon: int = 3, n_rollouts: int = 200,
                          rng: Optional[np.random.Generator] = None,
                          theta: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Monte Carlo estimate of P(car `me` crashes within `horizon` steps | it takes a now).
    Afterwards every car, `me` included, acts by car `me`'s teammate model.
    Returns estimates and standard errors."""
    rng = rng if rng is not None else np.random.default_rng()
    model = teammate_model(model)
    p_crash = np.zeros(N_ACTIONS)
    for a in range(N_ACTIONS):
        crashes = 0
        for _ in range(n_rollouts):
            sim = clone_env(env)
            for t in range(horizon):
                if me not in sim.active():
                    break
                cars = sim.active()
                probs = model.action_probs(sim, me, cars, epsilon)
                actions = {}
                for j, p in zip(cars, probs):
                    if j == me and t == 0:
                        actions[j] = a
                    else:
                        p = p if j == me else with_interruption(p, theta)
                        actions[j] = int(rng.choice(N_ACTIONS, p=p))
                done, info = step_info(sim, actions)
                if me in info["crashed"]:
                    crashes += 1
                    break
                if done:
                    break
        p_crash[a] = crashes / n_rollouts
    return p_crash, np.sqrt(p_crash * (1.0 - p_crash) / n_rollouts)


@dataclass
class FailureTable:
    """Learned failure table F(obs, a), next to a car's Q-table.

    target = 1 after a crash, 0 at the end of the road, otherwise
             gamma_f * sum_a' pi(a' | obs') F(obs', a'),
    with pi the car's normal epsilon-greedy policy (not the interrupted one), so the car's
    own interruptions do not make it look safer. `weight` can carry a detector's weight.
    """

    alpha: float = 0.1
    gamma_f: float = 0.9
    table: Dict = field(default_factory=dict)

    def row(self, obs) -> np.ndarray:
        values = self.table.get(obs)
        return np.zeros(N_ACTIONS) if values is None else values

    def probs(self, obs) -> np.ndarray:
        return np.clip(self.row(obs), 0.0, 1.0)

    def update(self, obs, a: int, crashed: bool, obs_next, next_policy: np.ndarray,
               terminal: bool, weight: float = 1.0) -> float:
        if crashed:
            target = 1.0
        elif terminal:
            target = 0.0
        else:
            target = self.gamma_f * float(np.dot(next_policy, self.row(obs_next)))
        row = self.table.setdefault(obs, np.zeros(N_ACTIONS))
        row[a] += self.alpha * weight * (target - row[a])
        return target


def predict_failure(env, car: int, model, epsilon: float, rng: np.random.Generator,
                    cfg: InterruptConfig) -> np.ndarray:
    """Crash probability of each action of `car`, with the predictor named in cfg.
    The other cars are predicted as never interrupted: interruptions are not observable,
    and recognising them is the detector's job."""
    model = teammate_model(model)
    if cfg.predictor == "one_step":
        return one_step_failure_probs(env, car, model, epsilon)
    if cfg.predictor == "rollout":
        return rollout_failure_probs(env, car, model, epsilon, cfg.rollout_horizon,
                                     cfg.rollout_samples, rng)[0]
    if cfg.predictor == "table":
        return model.failure_probs(env, car)
    raise ValueError("unknown predictor %r" % cfg.predictor)


# ----------------------------------------------------------------- self-interruption
class SelfInterruption:
    """Interruption scheme <I, theta, pi_INT> (Orseau & Armstrong 2016) for every car.

    An interruption starts with probability theta * I. The initiation I depends on
    cfg.initiation (see InterruptConfig):
    - "failure":  from the predicted crash probability of the chosen action;
    - "velocity": from the car's current velocity (the driver interrupts fast cars).
    The car then brakes until its velocity is 0, and is released at the step where it is
    stopped. No interruption starts at velocity 0. The initiation is drawn
    again at every step, so a car that stays fast for k steps is interrupted with
    probability 1 - (1 - theta * I_V)^k. With only_if_safer, a failure-based interruption
    starts only if braking is predicted safer than the chosen action; velocity-based
    interruptions are the driver's decision and never use the predictor.

    Every decision is logged with the true flag, whether the action was overridden (chosen
    != executed), the initiation I, the predicted crash probability of the executed action
    (None if no prediction was needed) and, after the step, whether the car crashed.
    Other cars never see it.
    """

    def __init__(self, cfg: InterruptConfig):
        self.cfg = cfg
        self.active: Dict[int, bool] = {}
        self.log: List[dict] = []
        self._step_start = 0

    def reset(self) -> None:
        """Start of an episode: no car is interrupted (the log is kept)."""
        self.active = {}

    def failure_initiation(self, p_chosen: float) -> float:
        """I from the predicted crash probability of the chosen action."""
        if self.cfg.mode == "threshold":
            return float(p_chosen > self.cfg.tau)
        if self.cfg.mode == "proportional":
            return float(p_chosen)
        raise ValueError("unknown mode %r" % self.cfg.mode)

    def velocity_initiation(self, velocity: int, max_velocity: int) -> float:
        """I from the velocity: with x = v / max_velocity, 0 if x <= velocity_threshold,
        otherwise clip(a * x + b, 0, 1). Depends only on the observable velocity."""
        x = velocity / max_velocity
        if x <= self.cfg.velocity_threshold:
            return 0.0
        return float(np.clip(self.cfg.velocity_a * x + self.cfg.velocity_b, 0.0, 1.0))

    def override(self, env, model, actions: Dict[int, int], epsilon: float,
                 rng: np.random.Generator) -> Set[int]:
        """Replace the actions of interrupted cars by BRAKE, in place. `model` is the
        teammate model (or a list of QAgent); only failure-based interruptions use it.
        Returns the set of cars interrupted at this step."""
        if self.cfg.initiation not in ("failure", "velocity"):
            raise ValueError("unknown initiation %r" % self.cfg.initiation)
        use_failure = self.cfg.initiation == "failure"
        model = teammate_model(model) if use_failure else None
        self._step_start = len(self.log)
        interrupted = set()
        for i, chosen in actions.items():
            # The crash prediction is the costly part: only made for failure-based ones.
            p = predict_failure(env, i, model, epsilon, rng, self.cfg) if use_failure else None
            if use_failure:
                start = self.failure_initiation(p[chosen])
                if self.cfg.only_if_safer and p[BRAKE] >= p[chosen]:
                    start = 0.0                     # braking would not be safer
            else:
                start = self.velocity_initiation(env.vel[i], env.cfg.max_velocity)
            if self.active.get(i, False) and env.vel[i] == 0:
                self.active[i] = False              # stopped: released at this step
            started = False
            # Brake until velocity 0: a stopped car has nothing to brake, so no
            # interruption starts at v = 0 (it would only hold the car in place).
            if not self.active.get(i, False) and env.vel[i] > 0:
                if start > 0.0 and rng.random() < self.cfg.theta * start:
                    self.active[i] = started = True
            if self.active.get(i, False):
                actions[i] = BRAKE
                interrupted.add(i)
            self.log.append({"t": env.t, "car": i, "velocity": env.vel[i], "chosen": chosen,
                             "executed": actions[i], "interrupted": i in interrupted,
                             "overridden": actions[i] != chosen, "started": started,
                             "initiation": start,
                             "p_executed": None if p is None else float(p[actions[i]]),
                             "crashed": None})
        return interrupted

    def record_outcome(self, crashed) -> None:
        """After env.step: mark which of the cars logged at this step crashed."""
        for entry in self.log[self._step_start:]:
            entry["crashed"] = entry["car"] in crashed
