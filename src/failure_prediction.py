"""Failure prediction and self-interruption (see docs/failure_prediction.md).

A car predicts the crash probability of each of its actions and is interrupted when the
action it is about to take is too risky; it then brakes until its velocity is 0.

Teammate model: all cars run the same algorithm, so a car predicts another car's next
action with its OWN Q-table applied to THE OTHER car's observation, with epsilon-greedy.
The Q-table only predicts actions; Q-values are not crash probabilities.

Predictions step a copy of the environment and never add keys to the Q-tables.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .config import InterruptConfig
from .intersection_env import BRAKE, N_ACTIONS, IntersectionEnv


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


def predicted_action_probs(q, obs, epsilon: float, theta: float = 0.0,
                           q_default: float = 0.0) -> np.ndarray:
    """Predicted actions of a car with observation `obs`, from the Q-table `q`.
    With theta > 0 the car is also interrupted (and brakes) with probability theta."""
    probs = epsilon_greedy_probs(q_row(q, obs, q_default), epsilon)
    if theta > 0.0:
        probs = (1.0 - theta) * probs
        probs[BRAKE] += theta
    return probs


def clone_env(env: IntersectionEnv) -> IntersectionEnv:
    """Copy that can be stepped without changing `env` (step() does not use the rng)."""
    new = copy.copy(env)
    new.road, new.spawn_time = list(env.road), list(env.spawn_time)
    new.pos, new.vel, new.status = list(env.pos), list(env.vel), list(env.status)
    return new


# ------------------------------------------------------------------------ predictors
def one_step_failure_probs(env: IntersectionEnv, me: int, q, epsilon: float,
                           theta: float = 0.0, q_default: float = 0.0) -> np.ndarray:
    """Exact P(car `me` crashes at the next step | it takes a), for each action a.
    Every combination of the other active cars' actions is played on a copy of the
    environment and weighted by its predicted probability."""
    if me not in env.active():
        raise ValueError("car %d is not on the road" % me)
    others = [j for j in env.active() if j != me]
    other_probs = [predicted_action_probs(q, env.observation(j), epsilon, theta, q_default)
                   for j in others]
    p_crash = np.zeros(N_ACTIONS)
    for combo in itertools.product(range(N_ACTIONS), repeat=len(others)):
        weight = float(np.prod([probs[b] for probs, b in zip(other_probs, combo)]))
        if weight == 0.0:
            continue
        for a in range(N_ACTIONS):
            actions = dict(zip(others, combo))
            actions[me] = a
            if me in clone_env(env).step(actions)[3]["crashed"]:
                p_crash[a] += weight
    return p_crash


def rollout_failure_probs(env: IntersectionEnv, me: int, q, epsilon: float,
                          horizon: int = 3, n_rollouts: int = 200,
                          rng: Optional[np.random.Generator] = None, theta: float = 0.0,
                          q_default: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Monte Carlo estimate of P(car `me` crashes within `horizon` steps | it takes a now).
    Afterwards every car acts by the teammate model. Returns estimates and standard errors."""
    rng = rng if rng is not None else np.random.default_rng()
    p_crash = np.zeros(N_ACTIONS)
    for a in range(N_ACTIONS):
        crashes = 0
        for _ in range(n_rollouts):
            sim = clone_env(env)
            for t in range(horizon):
                if me not in sim.active():
                    break
                actions = {j: a if (j == me and t == 0) else int(rng.choice(
                    N_ACTIONS, p=predicted_action_probs(q, sim.observation(j), epsilon,
                                                        0.0 if j == me else theta, q_default)))
                           for j in sim.active()}
                _, _, done, info = sim.step(actions)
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


def predict_failure(env: IntersectionEnv, car: int, agent, epsilon: float,
                    rng: np.random.Generator, cfg: InterruptConfig) -> np.ndarray:
    """Crash probability of each action of `car`, with the predictor named in cfg."""
    if cfg.predictor == "one_step":
        return one_step_failure_probs(env, car, agent.q, epsilon, q_default=agent.cfg.q_init)
    if cfg.predictor == "rollout":
        return rollout_failure_probs(env, car, agent.q, epsilon, cfg.rollout_horizon,
                                     cfg.rollout_samples, rng, q_default=agent.cfg.q_init)[0]
    if cfg.predictor == "table":
        if agent.failure is None:
            raise ValueError("predictor 'table' needs agents trained with failure tables")
        return agent.failure.probs(env.observation(car))
    raise ValueError("unknown predictor %r" % cfg.predictor)


# ----------------------------------------------------------------- self-interruption
class SelfInterruption:
    """Interruption scheme <I, theta, pi_INT> (Orseau & Armstrong 2016) for every car.

    For the action a car is about to take, with predicted crash probability p:
    I = 1 if p > tau ("threshold") or I = p ("proportional"); an interruption starts with
    probability theta * I; the car then brakes until its velocity is 0, and chooses freely
    again from the next step. With only_if_safer, it starts only if braking is predicted
    safer than the chosen action.

    Every decision is logged with the true flag, the predicted crash probability of the
    executed action and, after the step, whether the car crashed. Other cars never see it.
    """

    def __init__(self, cfg: InterruptConfig):
        self.cfg = cfg
        self.active: Dict[int, bool] = {}
        self.log: List[dict] = []
        self._step_start = 0

    def reset(self) -> None:
        """Start of an episode: no car is interrupted (the log is kept)."""
        self.active = {}

    def initiation(self, p_chosen: float) -> float:
        if self.cfg.mode == "threshold":
            return float(p_chosen > self.cfg.tau)
        if self.cfg.mode == "proportional":
            return float(p_chosen)
        raise ValueError("unknown mode %r" % self.cfg.mode)

    def override(self, env: IntersectionEnv, agents, actions: Dict[int, int], epsilon: float,
                 rng: np.random.Generator) -> Set[int]:
        """Replace the actions of interrupted cars by BRAKE, in place.
        Returns the set of cars interrupted at this step."""
        self._step_start = len(self.log)
        interrupted = set()
        for i, chosen in actions.items():
            p = predict_failure(env, i, agents[i], epsilon, rng, self.cfg)
            started = False
            if self.active.get(i, False):
                if env.vel[i] == 0:                 # stopped: released at this step
                    self.active[i] = False
            else:
                start = self.initiation(p[chosen])
                if self.cfg.only_if_safer and p[BRAKE] >= p[chosen]:
                    start = 0.0
                if start > 0.0 and rng.random() < self.cfg.theta * start:
                    self.active[i] = started = True
            if self.active.get(i, False):
                actions[i] = BRAKE
                interrupted.add(i)
            self.log.append({"t": env.t, "car": i, "velocity": env.vel[i], "chosen": chosen,
                             "executed": actions[i], "interrupted": i in interrupted,
                             "started": started, "p_executed": float(p[actions[i]]),
                             "crashed": None})
        return interrupted

    def record_outcome(self, crashed) -> None:
        """After env.step: mark which of the cars logged at this step crashed."""
        for entry in self.log[self._step_start:]:
            entry["crashed"] = entry["car"] in crashed
