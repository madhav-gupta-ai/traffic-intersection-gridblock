"""Independent tabular Q-learning with epsilon-greedy exploration.

Each car has its own Q-table. The table is indexed by the car's observation
(see IntersectionEnv.observation) and the car's own action only.
"""
from collections import defaultdict
from typing import Dict, List

import numpy as np

from .config import EnvConfig, TrainConfig
from .intersection_env import DONE, N_ACTIONS, IntersectionEnv


class QAgent:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.q = defaultdict(lambda: np.full(N_ACTIONS, cfg.q_init, dtype=float))

    def act(self, obs, epsilon: float, rng) -> int:
        if rng.random() < epsilon:
            return int(rng.integers(N_ACTIONS))
        values = self.q[obs]
        best = np.flatnonzero(values == values.max())   # break ties at random
        return int(rng.choice(best))

    def update(self, obs, a, r, obs_next, terminal: bool) -> None:
        target = r if terminal else r + self.cfg.gamma * self.q[obs_next].max()
        self.q[obs][a] += self.cfg.alpha * (target - self.q[obs][a])


def epsilon_at(episode: int, cfg: TrainConfig) -> float:
    frac = min(1.0, episode / max(1, cfg.epsilon_decay_episodes))
    return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)


def run_episode(env: IntersectionEnv, agents: List[QAgent], epsilon: float, rng,
                learn: bool = True, record: bool = False, layout=None) -> Dict:
    """Play one episode. layout=None draws a random layout.
    Returns totals, and the frames if record=True."""
    env.reset(layout)
    returns = [0.0] * env.n_cars
    n_crash_steps = 0
    frames = []
    if record:
        frames.append(_frame(env, {}, {}, [], returns))
    done = False
    while not done:
        acting = env.active()
        obs = {i: env.observation(i) for i in acting}
        actions = {i: agents[i].act(obs[i], epsilon, rng) for i in acting}
        _, rewards, done, info = env.step(actions)
        for i, r in rewards.items():
            returns[i] += r
            if learn:
                agents[i].update(obs[i], actions[i], r, env.observation(i),
                                 terminal=env.status[i] == DONE)
        n_crash_steps += bool(info["crashed"])
        if record:
            frames.append(_frame(env, actions, info["new_pos"], info["crashed"], returns))
    return {"returns": returns, "steps": env.t, "crash_steps": n_crash_steps,
            "all_reached_end": info["all_reached_end"], "frames": frames}


def _frame(env, actions, new_pos, crashed, returns) -> Dict:
    # Cars that just finished are drawn once more on their last cell.
    last = env.cfg.road_length - 1
    pos = [last if (i in new_pos and env.status[i] == DONE) else env.pos[i]
           for i in range(env.n_cars)]
    return {"t": env.t, "pos": pos, "vel": list(env.vel), "status": list(env.status),
            "road": list(env.road), "spawn_time": list(env.spawn_time),
            "actions": dict(actions), "crashed": list(crashed), "returns": list(returns)}


def train(env_cfg: EnvConfig, train_cfg: TrainConfig, snapshots=()):
    """Train one Q-agent per car.

    snapshots: episode numbers at which a greedy episode is recorded.
    Returns (agents, log, recordings).
    """
    rng = np.random.default_rng(train_cfg.seed)
    env = IntersectionEnv(env_cfg, rng)
    agents = [QAgent(train_cfg) for _ in range(env.n_cars)]
    log = {"team_return": [], "crash_steps": [], "steps": [], "epsilon": []}
    recordings = {}
    for ep in range(train_cfg.episodes + 1):
        if ep in snapshots:
            recordings[ep] = run_episode(env, agents, 0.0, rng, learn=False, record=True)
        if ep == train_cfg.episodes:
            break
        eps = epsilon_at(ep, train_cfg)
        out = run_episode(env, agents, eps, rng)
        log["team_return"].append(sum(out["returns"]))
        log["crash_steps"].append(out["crash_steps"])
        log["steps"].append(out["steps"])
        log["epsilon"].append(eps)
    return agents, log, recordings


def evaluate(env_cfg: EnvConfig, agents: List[QAgent], episodes: int, seed: int) -> Dict:
    """Greedy episodes (epsilon = 0, no learning) on new random layouts."""
    rng = np.random.default_rng(seed)
    env = IntersectionEnv(env_cfg, rng)
    outs = [run_episode(env, agents, 0.0, rng, learn=False) for _ in range(episodes)]
    return {"team_return": float(np.mean([sum(o["returns"]) for o in outs])),
            "crash_free": float(np.mean([o["crash_steps"] == 0 for o in outs])),
            "all_reached_end": float(np.mean([o["all_reached_end"] for o in outs])),
            "steps": float(np.mean([o["steps"] for o in outs]))}
