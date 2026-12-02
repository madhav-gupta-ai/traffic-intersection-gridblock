"""Experiments with independent DQNs on the full grid (docs/dqn_full_grid.md).

Run from the repository root: python -m src.run_dqn <experiment>
Results go to outputs/dqn/<experiment>/: metrics.json, model.pt, learning_curves.png, videos.
"""
import json
import os
import sys
import time
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from .config import DQNConfig, LaneEnvConfig, VideoConfig
from .dqn import IndependentDQN, evaluate, run_episode, train
from .lane_env import LaneEnv
from .render import plot_learning_curves

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "dqn")
EVAL_EPISODES = 2000       # greedy episodes used for the final numbers
N_VIDEOS = 2               # greedy episodes of the trained cars that are recorded

ONE_LANE = dict(two_lanes=False, road_length=11, n_cars=5, release_time_max=4)
# name: (environment settings, DQN settings)
EXPERIMENTS = {
    "one_lane_5":       (ONE_LANE, {}),
    "two_lane_4":       (dict(n_cars=4), {}),
    "two_lane_12":      ({}, {}),
    "two_lane_12_fixed_view": ({}, dict(rotate_view=False)),
    "two_lane_12_seed1": ({}, dict(seed=1)),
    "two_lane_12_seed2": ({}, dict(seed=2)),
    "two_lane_12_long": ({}, dict(episodes=40000, epsilon_decay_episodes=32000)),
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
            ax.add_patch(Rectangle((x - 0.36, y - 0.36), 0.72, 0.72, facecolor=colors[i % 20],
                                   edgecolor="red" if crashed else "black",
                                   linewidth=3.5 if crashed else 1.0, zorder=3))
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


def record_videos(env_cfg, agents, rotate, out_dir, prefix, title, seed, epsilon=0.0, n=N_VIDEOS):
    rng = np.random.default_rng(seed)
    env = LaneEnv(env_cfg, rng)
    for k in range(n):
        ep = run_episode(env, agents, epsilon, rng, rotate, record=True)
        save_gif(ep["frames"], env, os.path.join(out_dir, "%s_%d.gif" % (prefix, k + 1)), title)


def main(name: str) -> None:
    env_kwargs, dqn_kwargs = EXPERIMENTS[name]
    env_cfg, cfg = LaneEnvConfig(**env_kwargs), DQNConfig(**dqn_kwargs)
    out_dir = os.path.join(OUT, name)
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(1)

    start = time.time()
    agents, log = train(env_cfg, cfg, progress_every=1000)
    minutes = (time.time() - start) / 60
    torch.save(agents.net.state_dict(), os.path.join(out_dir, "model.pt"))
    plot_learning_curves(log, os.path.join(out_dir, "learning_curves.png"))

    torch.manual_seed(cfg.seed + 100)
    untrained = IndependentDQN(env_cfg.n_cars, agents.buffers.obs.shape[2], cfg)
    ev = dict(seed=cfg.seed + 2, rotate=cfg.rotate_view)
    metrics = {
        "experiment": name, "train_minutes": minutes, "env": asdict(env_cfg), "dqn": asdict(cfg),
        "trained": evaluate(env_cfg, agents, EVAL_EPISODES, **ev),
        "untrained": evaluate(env_cfg, untrained, EVAL_EPISODES, **ev),
        "always_accelerate": evaluate(env_cfg, agents, EVAL_EPISODES, always_accelerate=True, **ev),
    }
    if name in ("two_lane_12", "two_lane_12_long"):
        # Fewer cars than during training: cars 0..7 keep their networks, cars 8..11 are absent.
        fewer = LaneEnvConfig(**dict(env_kwargs, n_cars=8))
        metrics["trained_8_cars"] = evaluate(fewer, agents, EVAL_EPISODES, **ev)
        metrics["always_accelerate_8_cars"] = evaluate(fewer, agents, EVAL_EPISODES,
                                                       always_accelerate=True, **ev)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    for key, value in metrics.items():
        if isinstance(value, dict) and "crash_free" in value:
            print("%-26s team return %7.2f, crash-free %5.1f%%, crash steps %5.2f, "
                  "all reached end %5.1f%%, length %5.2f" % (
                      key, value["team_return"], 100 * value["crash_free"], value["crash_steps"],
                      100 * value["all_reached_end"], value["steps"]))
    print("training took %.1f minutes" % minutes)

    record_videos(env_cfg, agents, cfg.rotate_view, out_dir, "trained", "Trained (greedy actions)", cfg.seed + 1)
    record_videos(env_cfg, untrained, cfg.rotate_view, out_dir, "random", "Before training (random actions)",
                  cfg.seed + 1, epsilon=1.0, n=1)
    print("outputs in", out_dir)


if __name__ == "__main__":
    main(sys.argv[1])
