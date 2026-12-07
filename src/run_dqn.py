"""Experiments with independent DQNs on the list of all cars (docs/dqn.md).

Run from the repository root: python -m src.run_dqn <experiment> [--interruptions] [--load]
Results go to outputs/dqn/<experiment>/: metrics.json, model.pt, learning_curves.png, videos.
--interruptions: also evaluate failure-based and velocity-based interruptions
                 (docs/failure_prediction.md), with the settings of InterruptConfig.
--load:          use the model.pt of an earlier run of the same experiment instead of
                 training (for --interruptions).
"""
import json
import os
import sys
import time
from dataclasses import asdict, replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from .config import DQNConfig, InterruptConfig, LaneEnvConfig, VideoConfig
from .dqn import IndependentDQN, evaluate, run_episode, train
from .failure_prediction import SelfInterruption
from .lane_env import LaneEnv
from .render import INTERRUPTED_COLOR, plot_learning_curves
from .run_experiment import first_interrupted_episode, interruption_outputs

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "dqn")
EVAL_EPISODES = 2000       # greedy episodes used for the final numbers
N_VIDEOS = 2               # greedy episodes of the trained cars that are recorded

ONE_LANE = dict(two_lanes=False, road_length=11, n_cars=5, release_time_max=4)
# name: (environment settings, DQN settings)
EXPERIMENTS = {
    "one_lane_5":              (ONE_LANE, {}),
    "one_lane_5_no_reorient":  (ONE_LANE, dict(reorient=False)),
    "two_lane_4":              (dict(n_cars=4), {}),
    "two_lane_4_no_reorient":  (dict(n_cars=4), dict(reorient=False)),
    "two_lane_8":              (dict(n_cars=8), {}),
    "two_lane_8_no_reorient":  (dict(n_cars=8), dict(reorient=False)),
    "two_lane_12":             ({}, {}),
    "two_lane_12_no_reorient": ({}, dict(reorient=False)),
}


def save_gif(frames, env: LaneEnv, path: str, title: str, video_cfg: VideoConfig = None) -> None:
    video_cfg = video_cfg or VideoConfig()
    n = env.cfg.road_length
    colors = plt.get_cmap("tab20").colors
    fig, ax = plt.subplots(figsize=(5.6, 6))

    def draw(k):
        f = frames[min(k, len(frames) - 1)]
        ax.clear()
        for lane in env.lanes:
            for x, y in lane:
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="#e6e6e6", edgecolor="#b0b0b0"))
        for i, (x, y) in f["cells"].items():
            crashed = i in f["crashed"]
            interrupted = i in f.get("interrupted", ())
            ax.add_patch(Rectangle((x - 0.36, y - 0.36), 0.72, 0.72, facecolor=colors[i % 20],
                                   edgecolor="red" if crashed else
                                   INTERRUPTED_COLOR if interrupted else "black",
                                   linewidth=3.5 if crashed or interrupted else 1.0, zorder=3))
            ax.text(x, y, "%d\nv%d" % (i, f["vel"][i]), ha="center", va="center", fontsize=6.5, zorder=4)
        ax.set_xlim(-0.7, n - 0.3)
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("%s\nt = %d   team return = %.0f%s" % (
            title, f["t"], f["team_return"], "   CRASH" if f["crashed"] else ""),
            fontsize=10, color="red" if f["crashed"] else "black")

    anim = FuncAnimation(fig, draw, frames=len(frames) + video_cfg.end_hold_frames)
    anim.save(path, writer=PillowWriter(fps=video_cfg.fps), dpi=video_cfg.dpi)
    plt.close(fig)


def record_videos(env_cfg, agents, reorient, out_dir, prefix, title, seed, epsilon=0.0, n=N_VIDEOS):
    rng = np.random.default_rng(seed)
    env = LaneEnv(env_cfg, rng)
    for k in range(n):
        ep = run_episode(env, agents, epsilon, rng, reorient, record=True)
        save_gif(ep["frames"], env, os.path.join(out_dir, "%s_%d.gif" % (prefix, k + 1)), title)


def main(name: str, interruptions: bool = False, load: bool = False,
         int_cfg: InterruptConfig = None) -> None:
    env_kwargs, dqn_kwargs = EXPERIMENTS[name]
    env_cfg, cfg = LaneEnvConfig(**env_kwargs), DQNConfig(**dqn_kwargs)
    out_dir = os.path.join(OUT, name)
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(1)
    if load:
        agents = IndependentDQN(env_cfg.n_cars, LaneEnv(env_cfg).car_obs().shape[1], cfg)
        agents.net.load_state_dict(torch.load(os.path.join(out_dir, "model.pt")))
    else:
        agents = train_and_report(name, env_cfg, cfg, out_dir)
    if interruptions:
        dqn_interruption_outputs(env_cfg, cfg, agents, int_cfg or InterruptConfig(), out_dir)
    print("outputs in", out_dir)


def dqn_interruption_outputs(env_cfg, cfg, agents, int_cfg, out_dir):
    """Interruptions with DQN cars: the same settings, chart, calibration plot and videos as
    for the Q-table cars (src/run_experiment.py). The failure table exists only for the
    Q-table cars, so failure-based interruptions use the one-step or rollout predictor."""
    if int_cfg.predictor == "table":
        int_cfg = replace(int_cfg, predictor="one_step")

    def run_greedy(interrupter, episodes, seed):
        return evaluate(env_cfg, agents, episodes, seed, cfg.reorient, interrupter=interrupter)

    def save_interrupted(icfg, seed, path, title):
        rng = np.random.default_rng(seed)
        env = LaneEnv(env_cfg, rng)
        ep = first_interrupted_episode(lambda: run_episode(
            env, agents, 0.0, rng, cfg.reorient, record=True, interrupter=SelfInterruption(icfg)))
        if ep is not None:
            save_gif(ep["frames"], env, path, title)

    interruption_outputs(run_greedy, save_interrupted, int_cfg, False, out_dir, cfg.seed)


def train_and_report(name, env_cfg, cfg, out_dir) -> IndependentDQN:
    """Train, save the model and learning curves, evaluate and record videos."""
    start = time.time()
    agents, log = train(env_cfg, cfg, progress_every=1000)
    minutes = (time.time() - start) / 60
    torch.save(agents.net.state_dict(), os.path.join(out_dir, "model.pt"))
    plot_learning_curves(log, os.path.join(out_dir, "learning_curves.png"))

    torch.manual_seed(cfg.seed + 100)
    untrained = IndependentDQN(env_cfg.n_cars, agents.buffers.obs.shape[2], cfg)
    ev = dict(seed=cfg.seed + 2, reorient=cfg.reorient)
    metrics = {
        "experiment": name, "train_minutes": minutes, "env": asdict(env_cfg), "dqn": asdict(cfg),
        "trained": evaluate(env_cfg, agents, EVAL_EPISODES, **ev),
        "untrained": evaluate(env_cfg, untrained, EVAL_EPISODES, **ev),
        "always_accelerate": evaluate(env_cfg, agents, EVAL_EPISODES, always_accelerate=True, **ev),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    for key, value in metrics.items():
        if isinstance(value, dict) and "crash_free" in value:
            print("%-26s team return %7.2f, crash-free %5.1f%%, crash steps %5.2f, "
                  "all reached end %5.1f%%, length %5.2f" % (
                      key, value["team_return"], 100 * value["crash_free"], value["crash_steps"],
                      100 * value["all_reached_end"], value["steps"]))
    print("training took %.1f minutes" % minutes)

    record_videos(env_cfg, agents, cfg.reorient, out_dir, "trained", "Trained (greedy actions)", cfg.seed + 1)
    record_videos(env_cfg, untrained, cfg.reorient, out_dir, "random", "Before training (random actions)",
                  cfg.seed + 1, epsilon=1.0, n=1)
    return agents


if __name__ == "__main__":
    main(sys.argv[1], interruptions="--interruptions" in sys.argv[2:], load="--load" in sys.argv[2:])
