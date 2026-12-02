"""Intersection with lanes: one lane per road, or two lanes in opposite directions.

Same dynamics, crash rule and reward as src/intersection_env.py. A lane is a list
of grid cells in driving direction. The lanes are numbered so that turning the
grid by 90 degrees moves lane k onto lane k + 1 (and the last lane onto lane 0).
"""
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from .config import LaneEnvConfig
from .intersection_env import ACCELERATE, ACTIVE, BRAKE, DONE, IDLE, POS_DONE, POS_WAITING, WAITING

Layout = Sequence[Tuple[int, int]]    # (lane, release time) of every car
LANE_NAMES_TWO = ("north", "west", "south", "east")   # driving direction of lanes 0..3
LANE_NAMES_ONE = ("up", "right")


def make_lanes(cfg: LaneEnvConfig) -> List[List[Tuple[int, int]]]:
    """Grid cells (x, y) of every lane, in driving direction."""
    n = cfg.road_length
    if not cfg.two_lanes:
        c = cfg.intersection_index
        return [[(c, i) for i in range(n)],            # 0: bottom to top
                [(i, c) for i in range(n)]]            # 1: left to right
    hi, lo = n // 2, n // 2 - 1                        # right-hand traffic
    return [[(hi, i) for i in range(n)],               # 0: northbound
            [(n - 1 - i, hi) for i in range(n)],       # 1: westbound
            [(lo, n - 1 - i) for i in range(n)],       # 2: southbound
            [(i, lo) for i in range(n)]]               # 3: eastbound


class LaneEnv:
    def __init__(self, cfg: LaneEnvConfig = None, rng=None):
        self.cfg = cfg or LaneEnvConfig()
        self.rng = rng if rng is not None else np.random.default_rng()
        self.lanes = make_lanes(self.cfg)
        self.n_lanes = len(self.lanes)
        self.n_cars = self.cfg.n_cars
        self.reset()

    # ------------------------------------------------------------------
    def sample_layout(self) -> Layout:
        """Random lane and release time for every car.
        No two cars share the same (lane, release time)."""
        cfg = self.cfg
        slots = [(lane, t) for lane in range(self.n_lanes)
                 for t in range(cfg.release_time_min, cfg.release_time_max + 1)]
        picked = self.rng.choice(len(slots), size=self.n_cars, replace=False)
        return [slots[k] for k in picked]

    def reset(self, layout: Layout = None) -> None:
        """Start an episode. layout=None draws a random layout."""
        layout = self.sample_layout() if layout is None else layout
        self.lane: List[int] = [lane for lane, _ in layout]
        self.spawn_time: List[int] = [t for _, t in layout]
        self.t = 0
        self.pos = [POS_WAITING] * self.n_cars
        self.vel = [0] * self.n_cars
        self.status = [WAITING] * self.n_cars
        self._spawn()

    def _spawn(self) -> None:
        for i in range(self.n_cars):
            if self.status[i] == WAITING and self.spawn_time[i] == self.t:
                self.status[i] = ACTIVE
                self.pos[i] = self.cfg.spawn_position
                self.vel[i] = self.cfg.initial_velocity

    def active(self) -> List[int]:
        return [i for i in range(self.n_cars) if self.status[i] == ACTIVE]

    def cell(self, car: int) -> Tuple[int, int]:
        """Grid cell (x, y) of a car that is on the road."""
        return self.lanes[self.lane[car]][self.pos[car]]

    # ------------------------------------------------------------------
    def grid_obs(self, rotate: bool = True) -> np.ndarray:
        """Full-grid observation of every car, shape (n_cars, n_lanes * road_length * 3).

        For every lane and every cell of the lane, three numbers:
          1 if a car is on the cell, the velocity of that car, 1 if that car is me.
        rotate = True : the lanes are listed starting from the car's own lane. This is
                        the grid turned so that every car sees itself in the same lane.
        rotate = False: the lanes are always listed in the order 0, 1, 2, ...
        Cars that are waiting or finished are not on the grid.
        """
        grid = np.zeros((self.n_lanes, self.cfg.road_length, 3), dtype=np.int8)
        for j in self.active():
            grid[self.lane[j], self.pos[j], 0] = 1
            grid[self.lane[j], self.pos[j], 1] = self.vel[j]
        obs = np.zeros((self.n_cars,) + grid.shape, dtype=np.int8)
        for i in self.active():
            obs[i] = grid
            obs[i, self.lane[i], self.pos[i], 2] = 1
            if rotate:
                obs[i] = np.roll(obs[i], -self.lane[i], axis=0)
        return obs.reshape(self.n_cars, -1)

    # ------------------------------------------------------------------
    def step(self, actions: Dict[int, int]):
        """actions: {car id: action} for every active car.
        Returns (rewards, done, info). rewards is {car id: reward} for the active cars."""
        cfg = self.cfg
        acting = self.active()
        new_pos: Dict[int, int] = {}
        cells: Dict[int, Set[Tuple[int, int]]] = {}
        last = cfg.road_length - 1

        for i in acting:
            change = {ACCELERATE: cfg.acceleration, BRAKE: -cfg.acceleration, IDLE: 0}[actions[i]]
            self.vel[i] = max(cfg.min_velocity, min(cfg.max_velocity, self.vel[i] + change))
            p0 = self.pos[i]
            p1 = min(p0 + self.vel[i], last)          # the lane ends at the last cell
            new_pos[i] = p1
            lane = self.lanes[self.lane[i]]
            # Cells travelled this step: (p0, p1]  (open at p0, closed at p1)
            occupied = set(lane[k] for k in range(p0 + 1, p1 + 1))
            if p1 == p0 and cfg.stopped_car_occupies_cell:
                occupied = {lane[p0]}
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
        info = {"crashed": sorted(crashed), "all_reached_end": all_done,
                "finished": [i for i in acting if self.status[i] == DONE]}
        return rewards, done, info
