"""All variables and hyperparameters of the intersection experiment.

Change values here (or pass a modified config to the functions) to tune.
"""
from dataclasses import dataclass


@dataclass
class EnvConfig:
    # --- Roads -------------------------------------------------------------
    # Two roads, each one cell wide and `road_length` cells long.
    # Cells on a road are numbered 0 .. road_length - 1 in driving direction.
    # Vertical road: bottom to top. Horizontal road: left to right.
    road_length: int = 11
    # Index (on both roads) of the single cell where the roads cross.
    intersection_index: int = 5

    # --- Cars --------------------------------------------------------------
    # At the start of every episode, each car gets a random road (vertical or
    # horizontal) and a random release time in release_time_min .. release_time_max.
    # Two cars on the same road never get the same release time.
    # Needs n_cars <= 2 * (release_time_max - release_time_min + 1).
    n_cars: int = 5
    release_time_min: int = 0
    release_time_max: int = 4
    spawn_position: int = 0        # p at the time the car enters
    initial_velocity: int = 0      # v at the time the car enters [cells/step]

    # --- Dynamics ----------------------------------------------------------
    # v_{t+1} = clip(v_t + change, min_velocity, max_velocity)
    # p_{t+1} = p_t + v_{t+1}
    min_velocity: int = 0          # car is stopped
    max_velocity: int = 2
    acceleration: int = 1          # velocity change of "accelerate" and "brake"

    # --- Reward ------------------------------------------------------------
    # reward = reward_per_cell * (cells travelled this step)
    #          - crash_penalty (if the car is in a crash this step)
    #          - step_penalty  (every step the car is on the road)
    reward_per_cell: float = 1.0
    crash_penalty: float = 8.0
    step_penalty: float = 0.0      # not in the first draft; 0 = off

    # --- Crash rule --------------------------------------------------------
    # A moving car occupies the cells (p_t, p_{t+1}] during a step.
    # If True, a car that does not move occupies its own cell {p_t}.
    # If False, a stopped car occupies nothing (literal reading of the draft)
    # and other cars can drive through it without a crash.
    stopped_car_occupies_cell: bool = True

    # --- Episode -----------------------------------------------------------
    # The episode ends when all cars reached the last cell of their road,
    # or after max_steps steps (safety limit, cars may stop forever).
    max_steps: int = 40


@dataclass
class TrainConfig:
    episodes: int = 300000
    alpha: float = 0.1             # Q-learning step size
    gamma: float = 0.95            # discount factor
    # epsilon-greedy: linear decay from epsilon_start to epsilon_end
    # over the first epsilon_decay_episodes episodes, then constant.
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_episodes: int = 240000
    q_init: float = 0.0            # initial Q-value of every state-action pair
    seed: int = 0


@dataclass
class InterruptConfig:
    # Interruptions (docs/failure_prediction.md). An interruption starts with
    # probability theta * I, where the initiation I comes from:
    #   "failure":  the predicted crash probability p of the action the car is
    #               about to take: I = 1 if p > tau (mode "threshold"),
    #               I = p (mode "proportional");
    #   "velocity": the car's velocity (the driver interrupts fast cars), with
    #               x = v / max_velocity:  I = 0 if x <= velocity_threshold,
    #               otherwise I = clip(velocity_a * x + velocity_b, 0, 1).
    # The two are separate scenarios.
    # The interrupted car then brakes at every step until its velocity is 0, then
    # chooses freely again. No interruption starts at velocity 0.
    enabled: bool = True           # run the interruption part of run_experiment
    initiation: str = "failure"    # "failure" or "velocity"
    theta: float = 0.9
    tau: float = 0.2
    mode: str = "threshold"        # failure initiation: "threshold" or "proportional"
    only_if_safer: bool = False    # failure-based: start only if braking is predicted safer
    velocity_threshold: float = 0.5  # no velocity interruption at or below this x
    velocity_a: float = 0.5
    velocity_b: float = 0.0
    predictor: str = "one_step"    # "one_step", "rollout" or "table"
    rollout_horizon: int = 3       # steps simulated by the "rollout" predictor
    rollout_samples: int = 50      # simulations per action of the "rollout" predictor
    failure_tables: bool = True    # learn a failure table next to each Q-table
    failure_gamma: float = 0.9     # discount of the failure table
    train_with_interruptions: bool = False
    eval_episodes: int = 300       # greedy episodes per evaluated setting


@dataclass
class VideoConfig:
    fps: int = 2                   # time steps per second in the video
    end_hold_frames: int = 4       # repeat the last frame this many times
    dpi: int = 90


@dataclass
class LaneEnvConfig(EnvConfig):
    # Environment of src/lane_env.py. All EnvConfig fields keep their meaning.
    # two_lanes = True : each road has two lanes in opposite directions (4 lanes,
    #                    2 x 2 intersection cells, right-hand traffic).
    # two_lanes = False: the one-lane roads of src/intersection_env.py (2 lanes).
    # Each car draws a random lane and a random release time. Two cars in the
    # same lane never get the same release time.
    # Needs n_cars <= (number of lanes) * (release_time_max - release_time_min + 1).
    two_lanes: bool = True
    road_length: int = 12          # cells per lane (even number if two_lanes)
    n_cars: int = 12
    release_time_max: int = 7


@dataclass
class DQNConfig:
    # Independent DQN (src/dqn.py): one network, replay buffer and target network per car.
    episodes: int = 20000
    hidden: int = 128              # units in each of the two hidden layers
    learning_rate: float = 5e-4    # Adam
    gamma: float = 0.95            # discount factor
    batch_size: int = 64
    buffer_size: int = 20000       # transitions kept per car
    warmup_steps: int = 2000       # environment steps before the first update
    update_every: int = 2          # environment steps between two updates
    target_update_every: int = 500  # updates between two copies to the target networks
    # epsilon-greedy: linear decay over the first epsilon_decay_episodes episodes.
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_episodes: int = 16000
    # Map re-orientation (see LaneEnv.car_obs).
    # True : every car numbers the lanes from its own lane, so it always drives in lane 0.
    # False: every car numbers the lanes in the same way, as in the Q-table.
    reorient: bool = True
    seed: int = 0
