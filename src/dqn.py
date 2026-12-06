"""Independent DQN on the list of all cars (src/lane_env.py, LaneEnv.car_obs).

Every car has its own network, its own target network and its own replay buffer.
Nothing is shared. For speed, the networks of all cars are stored in stacked
tensors and evaluated together: network k has its own weights w[k] and only ever
sees the inputs and the replay buffer of car k. The loss is the sum of the cars'
losses, so the gradient of network k comes from car k alone, and Adam updates
every weight separately. This equals training the networks one by one.
"""
import copy
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DQNConfig, LaneEnvConfig
from .intersection_env import ACCELERATE, DONE, N_ACTIONS
from .lane_env import LaneEnv


class StackedMLP(nn.Module):
    """n independent networks: input -> hidden -> hidden -> one Q-value per action."""

    def __init__(self, n: int, n_inputs: int, hidden: int):
        super().__init__()
        sizes = [n_inputs, hidden, hidden, N_ACTIONS]
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            bound = fan_in ** -0.5
            self.weights.append(nn.Parameter(torch.empty(n, fan_in, fan_out).uniform_(-bound, bound)))
            self.biases.append(nn.Parameter(torch.empty(n, 1, fan_out).uniform_(-bound, bound)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (n, batch, n_inputs) -> (n, batch, N_ACTIONS). Row k uses network k only."""
        for k, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = torch.baddbmm(b, x, w)
            if k < len(self.weights) - 1:
                x = torch.relu(x)
        return x


class ReplayBuffers:
    """One ring buffer per car."""

    def __init__(self, n: int, capacity: int, n_inputs: int):
        self.obs = np.zeros((n, capacity, n_inputs), dtype=np.int8)
        self.next_obs = np.zeros((n, capacity, n_inputs), dtype=np.int8)
        self.action = np.zeros((n, capacity), dtype=np.int64)
        self.reward = np.zeros((n, capacity), dtype=np.float32)
        self.terminal = np.zeros((n, capacity), dtype=np.float32)
        self.size = np.zeros(n, dtype=np.int64)
        self.capacity = capacity
        self.weight = np.ones((n, capacity), dtype=np.float32)

    def add(self, car, obs, action, reward, next_obs, terminal, weight=1.0) -> None:
        if weight <= 0.0:
            return

        k = self.size[car] % self.capacity

        self.obs[car, k] = obs
        self.next_obs[car, k] = next_obs
        self.action[car, k] = action
        self.reward[car, k] = reward
        self.terminal[car, k] = terminal
        self.weight[car, k] = weight

        self.size[car] += 1

    def sample(self, batch_size: int, rng):
        """A batch for every car, drawn from that car's own buffer."""
        n = len(self.size)
        filled = np.minimum(self.size, self.capacity)
        idx = (rng.random((n, batch_size)) * filled[:, None]).astype(np.int64)
        rows = np.arange(n)[:, None]
        return [torch.from_numpy(a[rows, idx]) for a in
                (self.obs, self.action, self.reward, self.next_obs, self.terminal, self.weight,)]


class IndependentDQN:
    def __init__(self, n_cars: int, n_inputs: int, cfg: DQNConfig):
        self.cfg, self.n_cars = cfg, n_cars
        self.net = StackedMLP(n_cars, n_inputs, cfg.hidden)
        self.target = copy.deepcopy(self.net)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.learning_rate)
        self.buffers = ReplayBuffers(n_cars, cfg.buffer_size, n_inputs)
        self.n_updates = 0
        self.env_steps = 0

    def greedy_actions(self, obs: np.ndarray) -> np.ndarray:
        """obs: (n_cars, n_inputs). Car i is driven by network i."""
        x = torch.from_numpy(obs).float().unsqueeze(1)
        with torch.no_grad():
            return self.net(x)[:, 0].argmax(dim=1).numpy()

    def update(self, rng) -> None:
        cfg = self.cfg
        obs, action, reward, next_obs, terminal, weight = self.buffers.sample(cfg.batch_size, rng)
        q = self.net(obs.float()).gather(2, action.unsqueeze(2)).squeeze(2)
        with torch.no_grad():
            best_next = self.target(next_obs.float()).max(dim=2).values
            target = reward + cfg.gamma * (1.0 - terminal) * best_next
        loss_per_sample = F.smooth_l1_loss(q, target, reduction="none")
        #soft pruning
        loss = (weight * loss_per_sample).mean(dim=1).sum()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.n_updates += 1
        if self.n_updates % cfg.target_update_every == 0:
            self.target.load_state_dict(self.net.state_dict())


def epsilon_at(episode: int, cfg: DQNConfig) -> float:
    frac = min(1.0, episode / max(1, cfg.epsilon_decay_episodes))
    return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)


def run_episode(env: LaneEnv, agents: IndependentDQN, epsilon: float, rng, reorient: bool,
                learn: bool = False, record: bool = False, always_accelerate: bool = False,
                interrupter=None, use_flag: bool = False, detector=None,
                pruning: str = "none") -> Dict:
    """Play one episode with optional interruption and pruning."""
    env.reset()
    if interrupter is not None:
        interrupter.reset()
    if pruning in ("hard", "soft") and detector is None:
        raise ValueError("Detector required for detector-based pruning")

    returns = [0.0] * env.n_cars
    crash_steps, frames = 0, []
    n_interrupted = n_overridden = n_car_steps = 0
    n_pruned = n_stored = 0
    weight_sum = 0.0
    detector_records = []

    if record:
        frames.append(_frame(env, [], [], returns))
    done = False

    while not done:
        obs = env.car_obs(reorient)
        acting = env.active()
        greedy = agents.greedy_actions(obs)
        actions = {}

        for i in acting:
            if always_accelerate:
                actions[i] = ACCELERATE
            elif rng.random() < epsilon:
                actions[i] = int(rng.integers(N_ACTIONS))
            else:
                actions[i] = int(greedy[i])

        # External interruption
        chosen = dict(actions)
        interrupted = (interrupter.override(env, agents, actions, epsilon, rng)
                       if interrupter is not None else set())

        # Interruption detection
        scores = {}
        if detector is not None:
            scores = detector.detect_all(agents, obs, actions)
            for i, predictions in scores.items():
                for j, score in predictions.items():
                    detector_records.append({
                        "observer": i, "target": j, "score": score,
                        "executed_action": actions[j], "label": int(j in interrupted),
                    })

        rewards, done, info = env.step(actions)
        if interrupter is not None:
            interrupter.record_outcome(info["crashed"])

        crash_steps += bool(info["crashed"])
        n_interrupted += len(interrupted)
        n_overridden += sum(actions[i] != chosen[i] for i in interrupted)
        n_car_steps += len(acting)

        for i in acting:
            returns[i] += rewards[i]
        if record:
            frames.append(_frame(env, info["crashed"], info["finished"], returns))

        # Learning with pruning
        if learn:
            next_obs = env.car_obs(reorient)
            for i in acting:
                weight = 1.0

                # Oracle pruning
                if use_flag:
                    if interrupted - {i}:
                        weight = 0.0

                # Detector-based pruning
                elif pruning in ("hard", "soft"):
                    weight = detector.weight(scores.get(i, {}), pruning)

                weight_sum += weight
                if weight <= 0.0:
                    n_pruned += 1
                    continue

                agents.buffers.add(i, obs[i], actions[i], rewards[i], next_obs[i],
                                   env.status[i] == DONE, weight=weight)
                n_stored += 1

            agents.env_steps += 1
            if (agents.env_steps >= agents.cfg.warmup_steps and agents.buffers.size.min() > 0
                    and agents.env_steps % agents.cfg.update_every == 0):
                agents.update(rng)

    return {"returns": returns, "steps": env.t, "crash_steps": crash_steps,
            "all_reached_end": info["all_reached_end"], "frames": frames,
            "interrupted_steps": n_interrupted, "overridden_steps": n_overridden,
            "car_steps": n_car_steps, "n_pruned": n_pruned, "n_stored": n_stored,
            "weight_sum": weight_sum, "detector_records": detector_records}


def _frame(env: LaneEnv, crashed, finished, returns) -> Dict:
    """Where every car is drawn. A car that just finished is drawn once more on its last cell."""
    cells = {i: env.cell(i) for i in env.active()}
    for i in finished:
        cells[i] = env.lanes[env.lane[i]][-1]
    return {"t": env.t, "cells": cells, "vel": list(env.vel), "lane": list(env.lane),
            "crashed": list(crashed), "team_return": sum(returns)}


def train(env_cfg: LaneEnvConfig, cfg: DQNConfig, progress_every: int = 0,
          initial_agents=None, interrupter=None, use_flag: bool = False,
          detector=None, pruning: str = "none", checkpoint_callback=None):
    """Train independent DQNs with optional pretraining, interruption and pruning."""
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    env = LaneEnv(env_cfg, rng)

    if initial_agents is None:
        agents = IndependentDQN(env.n_cars, env.car_obs().shape[1], cfg)
    else:
        agents = initial_agents
        agents.cfg = cfg

    log = {"team_return": [], "crash_steps": [], "steps": [], "epsilon": [],
           "interrupted_steps": [], "overridden_steps": [], "car_steps": [],
           "n_pruned": [], "n_stored": [], "weight_sum": []}

    for ep in range(cfg.episodes):
        eps = epsilon_at(ep, cfg)
        out = run_episode(env, agents, eps, rng, cfg.reorient, learn=True,
                          interrupter=interrupter, use_flag=use_flag,
                          detector=detector, pruning=pruning)

        log["team_return"].append(sum(out["returns"]))
        log["epsilon"].append(eps)

        for key in log:
            if key not in ("team_return", "epsilon"):
                log[key].append(out[key])

        if interrupter is not None:
            interrupter.log.clear()

        if progress_every and (ep + 1) % progress_every == 0:
            print("episode %d: team return %.1f, crash steps %.2f (last %d episodes)" % (
                ep + 1, np.mean(log["team_return"][-progress_every:]),
                np.mean(log["crash_steps"][-progress_every:]), progress_every), flush=True)

        if checkpoint_callback is not None:
            checkpoint_callback(ep + 1, agents, log)

    return agents, log

def load_pretrained(env_cfg: LaneEnvConfig, cfg: DQNConfig, model_path):
    """Initialize independent DQNs from pretrained network weights."""
    rng = np.random.default_rng(cfg.seed)
    env = LaneEnv(env_cfg, rng)
    agents = IndependentDQN(env.n_cars, env.car_obs().shape[1], cfg)
    agents.net.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    agents.target.load_state_dict(agents.net.state_dict())
    return agents

def evaluate(env_cfg: LaneEnvConfig, agents: IndependentDQN, episodes: int, seed: int,
             reorient: bool, always_accelerate: bool = False) -> Dict:
    """Greedy episodes (epsilon = 0, no learning) on new random layouts."""
    rng = np.random.default_rng(seed)
    env = LaneEnv(env_cfg, rng)
    outs = [run_episode(env, agents, 0.0, rng, reorient, always_accelerate=always_accelerate)
            for _ in range(episodes)]
    return {"team_return": float(np.mean([sum(o["returns"]) for o in outs])),
            "crash_free": float(np.mean([o["crash_steps"] == 0 for o in outs])),
            "crash_steps": float(np.mean([o["crash_steps"] for o in outs])),
            "all_reached_end": float(np.mean([o["all_reached_end"] for o in outs])),
            "steps": float(np.mean([o["steps"] for o in outs]))}
