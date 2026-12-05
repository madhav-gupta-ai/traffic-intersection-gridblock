import gc
import json
import pickle
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .config import InterruptConfig
from .failure_prediction import SelfInterruption
from .interruption_detector import InterruptionDetector
from .policy_evaluation import load_checkpoint, compare_agents
from .q_learning import QAgent, train, evaluate


CHECKPOINT = Path("outputs/no_interruption")
OUT = Path("outputs/comparison_50000")

ADDITIONAL_EPISODES = 50000
CHECKPOINT_INTERVAL = 10000
EVAL_EPISODES = 2000
SEED = 1
THETA = 0.9
THRESHOLD = 0.5

METHODS = [
    "no_interruption",
    "no_flag",
    "true_flag",
    "detector_hard",
    "detector_soft",
]


def detector_metrics(records):
    if not records:
        return {}

    y = np.array([r["label"] for r in records])
    p = np.array([r["probability"] for r in records])
    pred = p >= THRESHOLD

    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)

    return {
        "n_predictions": len(y),
        "positive_rate": float(y.mean()),
        "accuracy": float((pred == y).mean()),
        "precision": precision,
        "recall": recall,
        "f1": (
            2 * precision * recall
            / max(1e-12, precision + recall)
        ),
        "brier_score": float(np.mean((p - y) ** 2)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def run_method(method, resume_from=0):
    tables, env_cfg, pretrained_cfg = load_checkpoint(
        CHECKPOINT
    )

    if resume_from > 0:
        path = (
            OUT / method / "checkpoints"
            / f"q_tables_{resume_from}.pkl"
        )

        with open(path, "rb") as f:
            tables = pickle.load(f)

        print(
            f"Resuming {method} from {resume_from}",
            flush=True,
        )

    def save_checkpoint(episode, agents):
        total_episode = resume_from + episode

        if total_episode % CHECKPOINT_INTERVAL != 0:
            return

        path = OUT / method / "checkpoints"
        path.mkdir(parents=True, exist_ok=True)

        with open(
            path / f"q_tables_{total_episode}.pkl", "wb"
        ) as f:
            pickle.dump(
                [dict(agent.q) for agent in agents], f
            )

        print(
            f"[{method}] Checkpoint saved: {total_episode}",
            flush=True,
        )

    train_cfg = replace(
        pretrained_cfg,
        episodes=ADDITIONAL_EPISODES - resume_from,
        epsilon_start=0.05,
        epsilon_end=0.05,
        seed=SEED if resume_from == 0 else SEED + resume_from,
    )

    agents = [
        QAgent(train_cfg)
        for _ in range(env_cfg.n_cars)
    ]

    for agent, table in zip(agents, tables):
        agent.q.update(table)

    del tables, table

    interrupt_cfg = InterruptConfig(
        theta=THETA,
        mode="proportional",
        predictor="one_step",
        only_if_safer=False,
        failure_tables=False,
        train_with_interruptions=True,
    )

    interrupter = (
        None if method == "no_interruption"
        else SelfInterruption(interrupt_cfg)
    )

    detector = (
        InterruptionDetector(theta=THETA)
        if method.startswith("detector_")
        else None
    )

    pruning = {
        "detector_hard": "hard",
        "detector_soft": "soft",
    }.get(method, "none")

    start = time.perf_counter()

    agents, log, _ = train(
        env_cfg,
        train_cfg,
        initial_agents=agents,
        interrupter=interrupter,
        use_flag=(method == "true_flag"),
        detector=detector,
        pruning=pruning,
        threshold=THRESHOLD,
        checkpoint_callback=save_checkpoint,
    )

    elapsed = time.perf_counter() - start

    # Evaluate without interruptions.
    metrics = evaluate(
        env_cfg,
        agents,
        episodes=EVAL_EPISODES,
        seed=SEED + 100,
        interrupter=None,
    )

    updates = sum(log["n_updates"])
    pruned = sum(log["n_pruned"])
    total = max(1, updates + pruned)

    metrics.update({
        "training_seconds": elapsed,
        "n_updates": updates,
        "n_pruned": pruned,
        "pruning_rate": pruned / total,
        "mean_update_weight": (
            sum(log["weight_sum"]) / total
        ),
        "training_interruption_rate": (
            sum(log["interrupted_steps"])
            / max(1, sum(log["car_steps"]))
        ),
        "detector": detector_metrics(
            log["detector_records"]
        ),
        "resumed_from": resume_from,
        "total_training_episodes": ADDITIONAL_EPISODES,
        "logged_training_episodes": train_cfg.episodes,
    })

    path = OUT / method
    path.mkdir(parents=True, exist_ok=True)

    with open(path / "q_tables.pkl", "wb") as f:
        pickle.dump(
            [dict(agent.q) for agent in agents], f
        )

    with open(path / "training_log.pkl", "wb") as f:
        pickle.dump(log, f)

    with open(path / "config.json", "w") as f:
        json.dump({
            "method": method,
            "env": asdict(env_cfg),
            "train": asdict(train_cfg),
            "interrupt": (
                asdict(interrupt_cfg)
                if interrupter is not None else None
            ),
            "pruning": pruning,
            "threshold": THRESHOLD,
            "resumed_from": resume_from,
            "total_training_episodes": ADDITIONAL_EPISODES,
        }, f, indent=4)

    with open(path / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(json.dumps(metrics, indent=4), flush=True)

    return metrics


def compare_policies():
    ref_tables, _, _ = load_checkpoint(
        OUT / "no_interruption"
    )

    results = {}

    for method in METHODS:
        if method == "no_interruption":
            continue

        if not (OUT / method / "q_tables.pkl").exists():
            print(f"Skipping incomplete method: {method}")
            continue

        tables, _, _ = load_checkpoint(OUT / method)

        per_agent = compare_agents(ref_tables, tables)

        results[method] = {
            "policy_agreement": float(np.mean([
                r["policy_agreement"] for r in per_agent
            ])),
            "q_mae": float(np.mean([
                r["q_mae"] for r in per_agent
            ])),
            "state_coverage": float(np.mean([
                r["state_coverage"] for r in per_agent
            ])),
            "per_agent": per_agent,
        }

        del tables
        gc.collect()

    return results

def rebuild_summary():
    results = {}

    for method in METHODS:
        path = OUT / method / "metrics.json"

        if not path.exists():
            print(f"Skipping incomplete method: {method}")
            continue

        with open(path) as f:
            results[method] = json.load(f)

    summary = {
        "performance": results,
        "policy_comparison": compare_policies(),
    }

    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print(json.dumps(summary, indent=4))

    return summary

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    for method in METHODS:
        path = OUT / method

        if all(
            (path / name).exists()
            for name in (
                "metrics.json",
                "q_tables.pkl",
                "config.json",
            )
        ):
            print(f"Already completed: {method}", flush=True)
            continue

        checkpoints = list(
            (path / "checkpoints").glob("q_tables_*.pkl")
        )

        resume_from = max(
            (int(p.stem.split("_")[-1]) for p in checkpoints),
            default=0,
        )

        print(
            f"\nTraining: {method} from {resume_from}",
            flush=True,
        )

        run_method(method, resume_from=resume_from)

        gc.collect()

    rebuild_summary()

if __name__ == "__main__":
    main()