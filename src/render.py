"""Turn a recorded episode into a GIF video, and plot the learning curves."""
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from .config import EnvConfig, VideoConfig
from .intersection_env import ACTION_NAMES, ACTIVE, DONE, VERTICAL, WAITING, cell_xy

CAR_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
STATUS_NAMES = {WAITING: "waiting", ACTIVE: "on road", DONE: "finished"}


def save_gif(frames: List[Dict], env_cfg: EnvConfig, path: str, title: str,
             video_cfg: VideoConfig = None) -> None:
    video_cfg = video_cfg or VideoConfig()
    L, c = env_cfg.road_length, env_cfg.intersection_index
    fig, (ax, ax_txt) = plt.subplots(1, 2, figsize=(10, 5.6),
                                     gridspec_kw={"width_ratios": [1.25, 1]})

    def draw(k: int):
        f = frames[min(k, len(frames) - 1)]
        ax.clear()
        ax_txt.clear()
        # Roads
        for i in range(L):
            for xy in ((c, i), (i, c)):
                ax.add_patch(Rectangle((xy[0] - 0.5, xy[1] - 0.5), 1, 1,
                                       facecolor="#e6e6e6", edgecolor="#b0b0b0"))
        ax.add_patch(Rectangle((c - 0.5, c - 0.5), 1, 1, facecolor="#cfcfcf", edgecolor="#808080"))
        ax.annotate("", xy=(c, L - 0.3), xytext=(c, L - 1.2), arrowprops={"arrowstyle": "->"})
        ax.annotate("", xy=(L - 0.3, c), xytext=(L - 1.2, c), arrowprops={"arrowstyle": "->"})
        # Cars (slightly shifted per car so that overlapping cars stay visible)
        n = len(f["pos"])
        for i in range(n):
            if f["status"][i] == WAITING or f["pos"][i] < 0:
                continue
            x, y = cell_xy(f["road"][i], f["pos"][i], c)
            shift = 0.12 * (i - (n - 1) / 2) / max(1, n - 1)
            crashed = i in f["crashed"]
            ax.add_patch(Rectangle((x - 0.33 + shift, y - 0.33 + shift), 0.66, 0.66,
                                   facecolor=CAR_COLORS[i % len(CAR_COLORS)],
                                   edgecolor="red" if crashed else "black",
                                   linewidth=3.5 if crashed else 1.0, zorder=3 + i))
            ax.text(x + shift, y + shift, str(i), ha="center", va="center",
                    color="white", fontweight="bold", zorder=20)
        ax.set_xlim(-0.7, L - 0.3)
        ax.set_ylim(-0.7, L + 0.1)
        ax.set_aspect("equal")
        ax.set_xticks(range(L))
        ax.set_yticks(range(L))
        ax.tick_params(labelsize=7)
        ax.set_title("t = %d%s" % (f["t"], "    CRASH" if f["crashed"] else ""),
                     color="red" if f["crashed"] else "black")
        # Table
        ax_txt.axis("off")
        lines = ["%-4s %-5s %-9s %2s %2s  %-10s %7s" % ("car", "road", "status", "p", "v", "action", "return")]
        for i in range(n):
            a = f["actions"].get(i)
            p = f["pos"][i]
            lines.append("%-4d %-5s %-9s %2s %2d  %-10s %7.1f" % (
                i, "vert" if f["road"][i] == VERTICAL else "horiz", STATUS_NAMES[f["status"][i]],
                "-" if p < 0 else str(p), f["vel"][i],
                "-" if a is None else ACTION_NAMES[a], f["returns"][i]))
        lines.append("")
        lines.append("team return: %.1f" % sum(f["returns"]))
        ax_txt.text(0.0, 0.95, "\n".join(lines), family="monospace", fontsize=9, va="top")
        for i in range(n):
            ax_txt.add_patch(Rectangle((0.0, 0.33 - 0.07 * i), 0.05, 0.05,
                                       facecolor=CAR_COLORS[i % len(CAR_COLORS)], transform=ax_txt.transAxes))
            ax_txt.text(0.08, 0.34 - 0.07 * i, "car %d: %s road, enters at t = %d" % (
                i, "vertical" if f["road"][i] == VERTICAL else "horizontal", f["spawn_time"][i]),
                fontsize=9, transform=ax_txt.transAxes)
        fig.suptitle(title, fontsize=12)

    n_frames = len(frames) + video_cfg.end_hold_frames
    anim = FuncAnimation(fig, draw, frames=n_frames)
    anim.save(path, writer=PillowWriter(fps=video_cfg.fps), dpi=video_cfg.dpi)
    plt.close(fig)


def plot_learning_curves(log: Dict, path: str, window: int = 500) -> None:
    def smooth(x):
        x = np.asarray(x, dtype=float)
        return np.convolve(x, np.ones(window) / window, mode="valid")

    fig, axes = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    for ax, key, label in zip(axes, ("team_return", "crash_steps", "steps", "epsilon"),
                              ("team return per episode", "steps with a crash per episode",
                               "episode length [steps]", "epsilon")):
        y = log[key] if key == "epsilon" else smooth(log[key])
        ax.plot(np.arange(len(y)), y)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("episode (curves are moving averages over %d episodes)" % window)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
