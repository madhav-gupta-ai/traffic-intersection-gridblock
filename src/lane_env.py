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
    def car_obs(self, reorient: bool = True) -> np.ndarray:
        """Observation of every car, shape (n_cars, n_cars * (n_lanes + 2)).

        The same information as the Q-table key of src/intersection_env.py:
        the car's own (lane, p, v), then (lane, p, v) of every other car in car-id order.
        Each car is n_lanes + 2 numbers: the lane one-hot, then p, then v.
        A waiting car has p = -1 and a finished car p = -2; its lane is always visible.
        reorient = True : lanes are numbered from the observing car's lane,
                          (lane - own lane) modulo n_lanes. This is the map turned so
                          that every car drives in lane 0. It is fixed for a car
                          during an episode, because a car never changes lane.
        reorient = False: the lanes have the same numbers for every car.
        """
        n_lanes = self.n_lanes
        obs = np.zeros((self.n_cars, self.n_cars, n_lanes + 2), dtype=np.int8)
        for i in range(self.n_cars):
            order = [i] + [j for j in range(self.n_cars) if j != i]
            for k, j in enumerate(order):
                lane = (self.lane[j] - self.lane[i]) % n_lanes if reorient else self.lane[j]
                obs[i, k, lane] = 1
                obs[i, k, n_lanes] = self.pos[j]
                obs[i, k, n_lanes + 1] = self.vel[j]
        return obs.reshape(self.n_cars, -1)
    
    def observation(self, car: int, reorient: bool = True) -> tuple:
        """Hashable observation for tabular Q-learning."""
        def car_state(j):
            lane = (self.lane[j] - self.lane[car]) % self.n_lanes if reorient else self.lane[j]
            return (lane, self.pos[j], self.vel[j])

        own = car_state(car)
        others = sorted(car_state(j) for j in range(self.n_cars) if j != car)
        return (own, *others)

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
