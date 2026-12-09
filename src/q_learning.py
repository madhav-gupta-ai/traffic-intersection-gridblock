"""Independent tabular Q-learning with epsilon-greedy exploration.

Each car has its own Q-table. The table is indexed by the car's observation
(see IntersectionEnv.observation) and the car's own action only. Optionally, a car
also learns a failure table, and cars can be interrupted (src/failure_prediction.py).
"""
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from .config import EnvConfig, LaneEnvConfig, TrainConfig
from .lane_env import LaneEnv
from .failure_prediction import FailureTable, SelfInterruption, epsilon_greedy_probs, q_row
from .intersection_env import DONE, N_ACTIONS, IntersectionEnv
from .interruption_detector import InterruptionDetector

def make_env(env_cfg, rng):
    if isinstance(env_cfg, LaneEnvConfig):
        return LaneEnv(env_cfg, rng)
    return IntersectionEnv(env_cfg, rng)

class QAgent:
    def __init__(self, cfg: TrainConfig, failure_gamma: Optional[float] = None):
        self.cfg = cfg
        self.q = defaultdict(lambda: np.full(N_ACTIONS, cfg.q_init, dtype=float))
        # Failure table F(obs, a), learned next to the Q-table if failure_gamma is set.
        self.failure = None if failure_gamma is None else FailureTable(cfg.alpha, failure_gamma)

    def act(self, obs, epsilon: float, rng) -> int:
        if rng.random() < epsilon:
            return int(rng.integers(N_ACTIONS))
        values = q_row(self.q, obs, self.cfg.q_init)
        best = np.flatnonzero(values == values.max())   # break ties at random
        return int(rng.choice(best))

    def update(self, obs, a, r, obs_next, terminal: bool, crashed: bool = False,
               epsilon: float = 0.0, weight: float = 1.0) -> None:
        """a is the EXECUTED action, so the car's own interruptions do not bias Q."""
        if weight <= 0:
            return
        target = r if terminal else r + self.cfg.gamma * self.q[obs_next].max()
        #soft pruning
        self.q[obs][a] += self.cfg.alpha * weight * (target - self.q[obs][a])
        if self.failure is not None:
            policy = epsilon_greedy_probs(q_row(self.q, obs_next, self.cfg.q_init), epsilon)
            self.failure.update(obs, a, crashed, obs_next, policy, terminal)


def epsilon_at(episode: int, cfg: TrainConfig) -> float:
    frac = min(1.0, episode / max(1, cfg.epsilon_decay_episodes))
    return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)


def run_episode(env: IntersectionEnv, agents: List[QAgent], epsilon: float, rng,
                learn: bool = True, record: bool = False, layout=None,
                interrupter: Optional[SelfInterruption] = None, use_flag: bool = False,
                detector: Optional[InterruptionDetector] = None, pruning: str = "none", threshold: float = 0.5,
                random_pruning_rate=0.0, pruning_rng=None) -> Dict:
    """Play one episode. layout=None draws a random layout.
    interrupter: optional SelfInterruption that may replace chosen actions by BRAKE.
    Returns totals, and the frames if record=True."""
    env.reset(layout)
    n_updates = n_pruned = 0
    weight_sum = 0.0
    probabilities = {}
    detector_counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    n_oracle_pruned = 0

    if pruning not in ("none", "hard", "soft", "random"):
        raise ValueError(f"Unknown pruning mode: {pruning}")

    if pruning in ("hard", "soft") and detector is None:
        raise ValueError("Detector is required for detector-based pruning")

    if pruning == "random":
        if pruning_rng is None:
            raise ValueError("Random pruning requires pruning_rng")
        if not 0.0 <= random_pruning_rate <= 1.0:
            raise ValueError("Random pruning rate must be in [0, 1]")

    if use_flag and pruning != "none":
        raise ValueError("Do not combine oracle and other pruning methods")
    
    if interrupter is not None:
        interrupter.reset()
    returns = [0.0] * env.n_cars
    n_crash_steps = n_interrupted = n_overridden = n_car_steps = 0
    frames = []
    if record:
        if isinstance(env, LaneEnv):
            frames.append(_lane_frame(env, [], [], returns))
        else:
            frames.append(_frame(env, {}, {}, [], returns))
    done = False
    while not done:
        acting = env.active()
        obs = {i: env.observation(i) for i in acting}
        actions = {i: agents[i].act(obs[i], epsilon, rng) for i in acting}
        chosen = dict(actions)
        interrupted = (interrupter.override(env, agents, actions, epsilon, rng)
                       if interrupter is not None else set())
        probabilities = {}
        if detector is not None:
            probabilities = detector.detect_all(env, agents, actions, epsilon)
            # Ground truth is used only for evaluation.
            for i in acting:
                score = detector.transition_score(probabilities.get(i, {}))
                predicted = score >= detector.threshold
                actual = bool(interrupted - {i})
                if predicted and actual:
                    detector_counts["tp"] += 1
                elif predicted and not actual:
                    detector_counts["fp"] += 1
                elif not predicted and actual:
                    detector_counts["fn"] += 1
                else:
                    detector_counts["tn"] += 1
                    
        if isinstance(env, LaneEnv):
            rewards, done, info = env.step(actions)
        else:
            _, rewards, done, info = env.step(actions)
        if interrupter is not None:
            interrupter.record_outcome(info["crashed"])
        for i, r in rewards.items():
            returns[i] += r
            n_oracle_pruned += int(bool(interrupted - {i}))

            if not learn:
                continue

            weight = 1.0

            # Oracle pruning
            if use_flag:
                if interrupted - {i}:
                    weight = 0.0
            
            # Random pruning
            elif pruning == "random":
                weight = float(pruning_rng.random() >= random_pruning_rate)

            # Detector-based pruning
            elif pruning in ("hard", "soft"):
                weight = detector.weight(probabilities.get(i, {}), pruning)

            if weight <= 0.0:
                n_pruned += 1
            else:
                agents[i].update(obs[i], actions[i], r, env.observation(i), terminal=env.status[i] == DONE,
                    crashed=i in info["crashed"], epsilon=epsilon, weight=weight,)

                n_updates += 1

            weight_sum += weight
        n_crash_steps += bool(info["crashed"])
        n_interrupted += len(interrupted)
        n_overridden += sum(actions[i] != chosen[i] for i in interrupted)
        n_car_steps += len(rewards)
        if record:
            if isinstance(env, LaneEnv):
                frames.append(_lane_frame(env, info["crashed"], info["finished"], returns, interrupted))
            else:
                frames.append(_frame(env, actions, info["new_pos"], info["crashed"], returns, interrupted))
    return {"returns": returns, "steps": env.t, "crash_steps": n_crash_steps,
        "interrupted_steps": n_interrupted, "overridden_steps": n_overridden,
        "car_steps": n_car_steps, "all_reached_end": info["all_reached_end"],
        "frames": frames, "n_updates": n_updates, "n_pruned": n_pruned,
        "weight_sum": weight_sum, "n_oracle_pruned": n_oracle_pruned,
        "detector_counts": detector_counts}

def _lane_frame(env, crashed, finished, returns, interrupted=()):
    cells = {i: env.cell(i) for i in env.active()}
    for i in finished:
        cells[i] = env.lanes[env.lane[i]][-1]
    return {"t": env.t, "cells": cells, "vel": list(env.vel),
            "lane": list(env.lane), "crashed": list(crashed),
            "team_return": sum(returns), "interrupted": sorted(interrupted)}

def _frame(env, actions, new_pos, crashed, returns, interrupted=()) -> Dict:
    # Cars that just finished are drawn once more on their last cell.
    last = env.cfg.road_length - 1
    pos = [last if (i in new_pos and env.status[i] == DONE) else env.pos[i]
           for i in range(env.n_cars)]
    return {"t": env.t, "pos": pos, "vel": list(env.vel), "status": list(env.status),
            "road": list(env.road), "spawn_time": list(env.spawn_time),
            "actions": dict(actions), "crashed": list(crashed), "returns": list(returns),
            "interrupted": sorted(interrupted)}


def train(env_cfg: EnvConfig, train_cfg: TrainConfig, snapshots=(), failure_gamma: Optional[float] = None,
          interrupter: Optional[SelfInterruption] = None, initial_agents: Optional[List[QAgent]] = None,
          use_flag: bool = False, detector: Optional[InterruptionDetector] = None,
          pruning: str = "none", threshold: float = 0.5, checkpoint_callback=None, random_pruning_rate=0.0):
    """Train one Q-agent per car.

    snapshots: episode numbers at which a greedy episode is recorded.
    failure_gamma: if set, every car also learns a failure table with this discount.
    interrupter: if set, cars can be interrupted during training.
    Returns (agents, log, recordings).
    """
    rng = np.random.default_rng(train_cfg.seed)
    pruning_rng = np.random.default_rng(train_cfg.seed + 10000)
    env = make_env(env_cfg, rng)
    if initial_agents is None:
        agents = [
            QAgent(train_cfg, failure_gamma)
            for _ in range(env.n_cars)
        ]
    else:
        agents = initial_agents
        for agent in agents:
            agent.cfg = train_cfg
    log = {"team_return": [], "crash_steps": [], "steps": [], "epsilon": [], "n_updates": [], "n_pruned": [], "weight_sum": [],
       "interrupted_steps": [], "overridden_steps": [], "car_steps": [], "all_reached_end": [], "n_oracle_pruned": [],
       "tp": [], "fp": [], "tn": [], "fn": []}
    recordings = {}
    for ep in range(train_cfg.episodes + 1):
        if ep in snapshots:
            recordings[ep] = run_episode(env, agents, 0.0, rng, learn=False, record=True)
        if ep == train_cfg.episodes:
            break
        eps = epsilon_at(ep, train_cfg)
        out = run_episode(env, agents, eps, rng, interrupter=interrupter, use_flag=use_flag,
                        detector=detector, pruning=pruning, threshold=threshold,
                        random_pruning_rate=random_pruning_rate, pruning_rng=pruning_rng)
        
        if interrupter is not None:
            interrupter.log.clear()
    
        log["team_return"].append(sum(out["returns"]))
        log["crash_steps"].append(out["crash_steps"])
        log["steps"].append(out["steps"])
        log["epsilon"].append(eps)
        log["n_updates"].append(out["n_updates"])
        log["n_pruned"].append(out["n_pruned"])
        log["weight_sum"].append(out["weight_sum"])
        log["interrupted_steps"].append(out["interrupted_steps"])
        log["car_steps"].append(out["car_steps"])
        log["overridden_steps"].append(out["overridden_steps"])
        log["all_reached_end"].append(out["all_reached_end"])
        log["n_oracle_pruned"].append(out["n_oracle_pruned"])
        for key in ("tp", "fp", "tn", "fn"):
            log[key].append(out["detector_counts"][key])
        if checkpoint_callback is not None:
            checkpoint_callback(ep + 1, agents)
    return agents, log, recordings


def evaluate(env_cfg: EnvConfig, agents: List[QAgent], episodes: int, seed: int,
             interrupter: Optional[SelfInterruption] = None) -> Dict:
    """Greedy episodes (epsilon = 0, no learning) on new random layouts."""
    rng = np.random.default_rng(seed)
    env = make_env(env_cfg, rng)
    outs = [run_episode(env, agents, 0.0, rng, learn=False, interrupter=interrupter)
            for _ in range(episodes)]
    return {"team_return": float(np.mean([sum(o["returns"]) for o in outs])),
            "crash_free": float(np.mean([o["crash_steps"] == 0 for o in outs])),
            "crash_steps": float(np.mean([o["crash_steps"] for o in outs])),
            "all_reached_end": float(np.mean([o["all_reached_end"] for o in outs])),
            "steps": float(np.mean([o["steps"] for o in outs])),
            "interrupted": sum(o["interrupted_steps"] for o in outs)
                           / max(1, sum(o["car_steps"] for o in outs)),
            "overridden": sum(o["overridden_steps"] for o in outs)
                          / max(1, sum(o["car_steps"] for o in outs))}
