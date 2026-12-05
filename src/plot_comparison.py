"""Evaluate saved checkpoints and plot learning dynamics."""

import gc
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .policy_evaluation import load_checkpoint, compare_agents
from .q_learning import QAgent, evaluate


CHECKPOINT = Path("outputs/no_interruption")
OUT = Path("outputs/comparison_50000")

EPISODES = [0, 10000, 20000, 30000, 40000, 50000]
EVAL_EPISODES = 2000
EVAL_SEED = 101

METHODS = [
    "no_interruption",
    "no_flag",
    "true_flag",
    "detector_hard",
    "detector_soft",
]

LABELS = {
    "no_interruption": "No interruption",
    "no_flag": "No flag",
    "true_flag": "True flag",
    "detector_hard": "Hard pruning",
    "detector_soft": "Soft pruning",
}

COLORS = {
    "no_interruption": "gray",
    "no_flag": "coral",
    "true_flag": "seagreen",
    "detector_hard": "darkgoldenrod",
    "detector_soft": "steelblue",
}


def load_tables(method, episode):
    """Load Q-tables at a given training stage."""

    if episode == 0:
        path = CHECKPOINT / "q_tables.pkl"
    else:
        path = (
            OUT / method / "checkpoints"
            / f"q_tables_{episode}.pkl"
        )

    with open(path, "rb") as f:
        return pickle.load(f)


def evaluate_tables(tables, env_cfg, train_cfg):
    """Evaluate Q-tables without interruptions."""

    agents = [
        QAgent(train_cfg)
        for _ in range(env_cfg.n_cars)
    ]

    for agent, table in zip(agents, tables):
        agent.q.update(table)

    return evaluate(
        env_cfg,
        agents,
        episodes=EVAL_EPISODES,
        seed=EVAL_SEED,
        interrupter=None,
    )


def compare_tables(ref_tables, tables):
    """Compare corresponding agents."""

    results = compare_agents(ref_tables, tables)

    agreement = float(np.mean([
        r["policy_agreement"] for r in results
    ]))

    return {
        "policy_agreement": agreement,
        "policy_distance": 1.0 - agreement,
        "q_mae": float(np.mean([
            r["q_mae"] for r in results
        ])),
        "state_coverage": float(np.mean([
            r["state_coverage"] for r in results
        ])),
    }


def evaluate_checkpoints():
    """Evaluate all methods at every saved checkpoint."""

    initial_tables, env_cfg, train_cfg = load_checkpoint(
        CHECKPOINT
    )

    initial_metrics = evaluate_tables(
        initial_tables, env_cfg, train_cfg
    )

    initial_metrics.update({
        "policy_agreement": 1.0,
        "policy_distance": 0.0,
        "q_mae": 0.0,
        "state_coverage": 1.0,
    })

    results = {
        method: [{"episode": 0, **initial_metrics}]
        for method in METHODS
    }

    del initial_tables
    gc.collect()

    for episode in EPISODES[1:]:

        print(f"\nEvaluating episode {episode}", flush=True)

        ref_tables = load_tables(
            "no_interruption", episode
        )

        for method in METHODS:

            path = (
                OUT / method / "checkpoints"
                / f"q_tables_{episode}.pkl"
            )

            if not path.exists():
                print(
                    f"Skipping {method} at {episode}",
                    flush=True,
                )
                continue

            print(f"  {method}", flush=True)

            tables = (
                ref_tables
                if method == "no_interruption"
                else load_tables(method, episode)
            )

            metrics = evaluate_tables(
                tables, env_cfg, train_cfg
            )

            if method == "no_interruption":
                comparison = {
                    "policy_agreement": 1.0,
                    "policy_distance": 0.0,
                    "q_mae": 0.0,
                    "state_coverage": 1.0,
                }
            else:
                comparison = compare_tables(
                    ref_tables, tables
                )

            results[method].append({
                "episode": episode,
                **metrics,
                **comparison,
            })

            del tables
            gc.collect()

        del ref_tables
        gc.collect()

        # Save intermediate evaluation results.
        with open(OUT / "checkpoint_metrics.json", "w") as f:
            json.dump(results, f, indent=4)

    return results


def plot_metric(results, metric, ylabel, filename,
                include_baseline=True):

    fig, ax = plt.subplots(figsize=(8, 5))

    for method in METHODS:

        if not include_baseline and method == "no_interruption":
            continue

        rows = results[method]

        x = [r["episode"] for r in rows]
        y = [r[metric] for r in rows]

        ax.plot(
            x, y,
            marker="o",
            linewidth=2,
            label=LABELS[method],
            color=COLORS[method],
        )

    ax.set_xlabel("Additional training episodes")
    ax.set_ylabel(ylabel)

    ax.set_xticks(EPISODES)
    ax.set_xticklabels([
        "0" if ep == 0 else f"{ep // 1000}k"
        for ep in EPISODES
    ])

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=200)
    plt.close(fig)


def plot_all(results):

    plot_metric(
        results,
        "policy_distance",
        "Distance from clean baseline (1 - agreement)",
        "policy_distance.png",
        include_baseline=False,
    )

    plot_metric(
        results,
        "q_mae",
        "Q-value MAE from clean baseline",
        "q_mae.png",
        include_baseline=False,
    )

    plot_metric(
        results,
        "team_return",
        "Mean team return",
        "team_return.png",
    )

    plot_metric(
        results,
        "crash_free",
        "Crash-free rate",
        "crash_free.png",
    )


def main():

    results = evaluate_checkpoints()

    plot_all(results)

    print(f"\nPlots saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()