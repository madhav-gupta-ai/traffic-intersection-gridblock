"""Turn a recorded episode into a GIF video, and plot the learning curves and the
results of self-interruption."""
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
INTERRUPTED_COLOR = "#f2a600"      # border of a car braking because it is interrupted
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230"]    # chart series, in this fixed order
REFERENCE = "#9c9c9c"              # reference bar or line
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
            interrupted = i in f.get("interrupted", ())
            edge = "red" if crashed else INTERRUPTED_COLOR if interrupted else "black"
            ax.add_patch(Rectangle((x - 0.33 + shift, y - 0.33 + shift), 0.66, 0.66,
                                   facecolor=CAR_COLORS[i % len(CAR_COLORS)], edgecolor=edge,
                                   linewidth=3.5 if edge != "black" else 1.0, zorder=3 + i))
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
            action = "-" if a is None else ACTION_NAMES[a]
            if i in f.get("interrupted", ()):
                action = "brake INT"
            lines.append("%-4d %-5s %-9s %2s %2d  %-10s %7.1f" % (
                i, "vert" if f["road"][i] == VERTICAL else "horiz", STATUS_NAMES[f["status"][i]],
                "-" if p < 0 else str(p), f["vel"][i], action, f["returns"][i]))
        lines.append("")
        lines.append("team return: %.1f" % sum(f["returns"]))
        if "interrupted" in f:
            lines.append("")
            lines.append("red border: crash")
            lines.append("yellow border: interrupted,")
            lines.append("  brakes until v = 0")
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


def _style(ax) -> None:
    """Recessive axes: light grid behind the marks, no top or right spine."""
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def plot_interruption_comparison(results: Dict[str, Dict], path: str) -> None:
    """One panel per measure, one bar per setting. results: {setting: evaluate() output}.
    The first setting is the reference (gray)."""
    names = list(results)
    measures = (("crash_free", "episodes with no crash [%]", 100.0, "%.1f%%"),
                ("team_return", "team return per episode", 1.0, "%.1f"),
                ("interrupted", "car steps interrupted [%]", 100.0, "%.1f%%"))
    fig, axes = plt.subplots(1, len(measures), figsize=(11, 0.6 * len(names) + 1.4),
                             sharey=True)
    y = np.arange(len(names))[::-1]
    colors = [REFERENCE] + [SERIES[0]] * (len(names) - 1)
    for ax, (key, label, scale, fmt) in zip(axes, measures):
        values = np.array([results[n][key] * scale for n in names])
        ax.barh(y, values, height=0.45, color=colors)
        top = max(values.max(), 1e-9)
        low = min(0.0, values.min())
        span = top - low
        for yi, v in zip(y, values):
            ax.text(v + 0.02 * span if v >= 0 else v - 0.02 * span, yi, fmt % v, va="center",
                    ha="left" if v >= 0 else "right", fontsize=8, color=TEXT)
        ax.set_xlim(low - 0.25 * span * (low < 0), top + 0.25 * span)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        ax.set_title(label, fontsize=9, color=TEXT)
        _style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_calibration(predictions: Dict[str, List[Dict]], path: str,
                     edges=(0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.0),
                     min_count: int = 20) -> None:
    """Predicted crash probability against the observed crash frequency.

    predictions: {predictor name: SelfInterruption.log entries}, each entry with
    "p_executed" (prediction for the executed action) and "crashed" (observed).
    Top: observed frequency per bin of predicted probability, with the diagonal of a
    perfect predictor; bins with fewer than min_count car steps are not drawn.
    Bottom: number of car steps in each bin.
    """
    edges = np.asarray(edges, dtype=float)
    fig, (ax, ax_n) = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax.plot([0, 1], [0, 1], color=REFERENCE, linewidth=1, linestyle="--")
    ax.text(0.97, 0.9, "perfect prediction", ha="right", fontsize=8, color=TEXT_2, rotation=40)
    width = np.diff(edges) / (len(predictions) + 1)
    for k, (name, log) in enumerate(predictions.items()):
        p = np.array([e["p_executed"] for e in log])
        crashed = np.array([bool(e["crashed"]) for e in log])
        bins = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
        xs, ys, counts = [], [], np.zeros(len(edges) - 1)
        for b in range(len(edges) - 1):
            mask = bins == b
            counts[b] = mask.sum()
            if counts[b] >= min_count:
                xs.append(p[mask].mean())
                ys.append(crashed[mask].mean())
        color = SERIES[k % len(SERIES)]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6, label=name)
        ax_n.bar(edges[:-1] + (k + 0.5) * width, counts, width=width, color=color,
                 align="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("observed crash frequency", fontsize=9, color=TEXT)
    ax.set_title("bins with fewer than %d car steps are not drawn" % min_count,
                 fontsize=8, color=TEXT_2, loc="left")
    ax.legend(fontsize=8, frameon=False, labelcolor=TEXT)
    ax_n.set_yscale("log")
    ax_n.set_ylabel("car steps", fontsize=9, color=TEXT)
    ax_n.set_xlabel("predicted crash probability of the executed action", fontsize=9, color=TEXT)
    for a in (ax, ax_n):
        _style(a)
        a.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
