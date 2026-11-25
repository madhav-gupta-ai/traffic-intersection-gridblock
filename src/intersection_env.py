"""Two perpendicular one-lane roads that cross in one cell. No interruptions."""
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from .config import EnvConfig

# Actions
ACCELERATE, BRAKE, IDLE = 0, 1, 2
ACTION_NAMES = ("accelerate", "brake", "idle")
N_ACTIONS = 3

# Car status
WAITING, ACTIVE, DONE = 0, 1, 2
# Position value shown for cars that are not on the road
POS_WAITING, POS_DONE = -1, -2

VERTICAL, HORIZONTAL = "V", "H"

Layout = Sequence[Tuple[str, int]]    # (road, release time) of every car


def cell_xy(road: str, index: int, intersection_index: int) -> Tuple[int, int]:
    """Grid cell (x, y) of position `index` on a road."""
    return (intersection_index, index) if road == VERTICAL else (index, intersection_index)


class IntersectionEnv:
    def __init__(self, cfg: EnvConfig = None, rng=None):
        self.cfg = cfg or EnvConfig()
        self.rng = rng if rng is not None else np.random.default_rng()
        self.n_cars = self.cfg.n_cars
        self.reset()

    # ------------------------------------------------------------------
    def sample_layout(self) -> Layout:
        """Random road and release time for every car.
        No two cars share the same (road, release time)."""
        cfg = self.cfg
        slots = [(road, t) for road in (VERTICAL, HORIZONTAL)
                 for t in range(cfg.release_time_min, cfg.release_time_max + 1)]
        picked = self.rng.choice(len(slots), size=self.n_cars, replace=False)
        return [slots[k] for k in picked]

    def reset(self, layout: Layout = None):
        """Start an episode. layout=None draws a random layout."""
        layout = self.sample_layout() if layout is None else layout
        self.road: List[str] = [road for road, _ in layout]
        self.spawn_time: List[int] = [t for _, t in layout]
        self.t = 0
        self.pos = [POS_WAITING] * self.n_cars
        self.vel = [0] * self.n_cars
        self.status = [WAITING] * self.n_cars
        self._spawn()
        return self.state()

    def _spawn(self) -> None:
        for i in range(self.n_cars):
            if self.status[i] == WAITING and self.spawn_time[i] == self.t:
                self.status[i] = ACTIVE
                self.pos[i] = self.cfg.spawn_position
                self.vel[i] = self.cfg.initial_velocity

    def state(self):
        """(road, p, v) of every car, in car-id order."""
        return tuple((self.road[i], self.pos[i], self.vel[i]) for i in range(self.n_cars))

    def observation(self, car: int):
        """What car `car` uses as its Q-table key.

        The state of a car is (road, p, v). The road is constant during an
        episode and always visible, also for cars that are waiting
        (p = -1) or finished (p = -2).
        The observation is the car's own state, then the states of all
        other cars. The other cars are sorted, because the cars are
        identical: it does not matter which of them is which.
        """
        state = self.state()
        return state[car], tuple(sorted(state[:car] + state[car + 1:]))

    def active(self) -> List[int]:
        return [i for i in range(self.n_cars) if self.status[i] == ACTIVE]

    # ------------------------------------------------------------------
    def step(self, actions: Dict[int, int]):
        """actions: {car id: action} for every active car.

        Returns (state, rewards, done, info). rewards is {car id: reward}
        for the cars that were active during this step.
        """
        cfg = self.cfg
        acting = self.active()
        new_pos: Dict[int, int] = {}
        cells: Dict[int, Set[Tuple[int, int]]] = {}
        last = cfg.road_length - 1
        c = cfg.intersection_index

        for i in acting:
            change = {ACCELERATE: cfg.acceleration, BRAKE: -cfg.acceleration, IDLE: 0}[actions[i]]
            self.vel[i] = max(cfg.min_velocity, min(cfg.max_velocity, self.vel[i] + change))
            p0 = self.pos[i]
            p1 = min(p0 + self.vel[i], last)          # the road ends at the last cell
            new_pos[i] = p1
            # Cells travelled this step: (p0, p1]  (open at p0, closed at p1)
            occupied = set(cell_xy(self.road[i], k, c) for k in range(p0 + 1, p1 + 1))
            if p1 == p0 and cfg.stopped_car_occupies_cell:
                occupied = {cell_xy(self.road[i], p0, c)}
            cells[i] = occupied

        # Crash: two cars share at least one occupied cell during this step.
        crashed: Set[int] = set()
        for a in acting:
            for b in acting:
                if a < b and cells[a] & cells[b]:
                    crashed.update((a, b))

        rewards: Dict[int, float] = {}
        for i in acting:
            rewards[i] = (cfg.reward_per_cell * (new_pos[i] - self.pos[i])
                          - cfg.step_penalty
                          - (cfg.crash_penalty if i in crashed else 0.0))
            self.pos[i] = new_pos[i]
            if new_pos[i] >= last:                    # reached the end: leaves the road
                self.status[i] = DONE
                self.pos[i] = POS_DONE
                self.vel[i] = 0

        self.t += 1
        self._spawn()
        all_done = all(s == DONE for s in self.status)
        done = all_done or self.t >= cfg.max_steps
        info = {"crashed": sorted(crashed), "cells": cells, "new_pos": new_pos,
                "all_reached_end": all_done}
        return self.state(), rewards, done, info
