import json
import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve

from .config import LaneEnvConfig, TrainConfig, InterruptConfig
from .lane_env import LaneEnv
from .q_learning import QAgent
from .failure_prediction import SelfInterruption
from .interruption_detector import InterruptionDetector
from .intersection_env import BRAKE

PRETRAINED = Path("outputs/tabular_two_lane_5/pretraining_100000")
#OUT = PRETRAINED / "detector_evaluation"
OUT = PRETRAINED/"detector_evaluation_velocity_mask"
N_EPISODES = 1000
SEED = 101
EPSILON = 0.05

THRESHOLDS = [0.50, 0.60, 2/3, 0.68, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def load_pretrained():
    with open(PRETRAINED / "config.json") as f:
        config = json.load(f)
    env_cfg = LaneEnvConfig(**config["env"])
    train_cfg = TrainConfig(**config["train"])
    with open(PRETRAINED / "q_tables.pkl", "rb") as f:
        tables = pickle.load(f)
    agents = [QAgent(train_cfg) for _ in range(env_cfg.n_cars)]
    for agent, table in zip(agents, tables):
        agent.q.update(table)
    return env_cfg, agents


def collect_data(env_cfg, agents, int_cfg):
    rng = np.random.default_rng(SEED)
    env = LaneEnv(env_cfg, rng)
    detector = InterruptionDetector()
    interrupter = SelfInterruption(int_cfg)
    pair_records = []
    transition_records = []

    for ep in range(N_EPISODES):
        env.reset()
        detector.reset()
        interrupter.reset()
        done = False

        while not done:
            acting = env.active()
            obs = {i: env.observation(i) for i in acting}
            actions = {i: agents[i].act(obs[i], EPSILON, rng) for i in acting}
            interrupted = interrupter.override(env, agents, actions, EPSILON, rng)
            scores = detector.detect_all(env, agents, actions, EPSILON)

            for i in acting:
                for j, score in scores.get(i, {}).items():
                    pair_records.append({
                        "episode": ep,
                        "observer": i,
                        "target": j,
                        "score": score,
                        "label": int(j in interrupted),
                        "brake": int(actions[j] == BRAKE),
                        "known": int(obs[j] in agents[i].q),
                    })

                transition_records.append({
                    "episode": ep,
                    "observer": i,
                    "score": detector.transition_score(scores.get(i, {})),
                    "label": int(bool(interrupted - {i})),
                })

            rewards, done, info = env.step(actions)
            interrupter.record_outcome(info["crashed"])

        interrupter.log.clear()
        if (ep + 1) % 100 == 0:
            print(f"Episode {ep+1}/{N_EPISODES}", flush=True)

    return pd.DataFrame(pair_records), pd.DataFrame(transition_records)


def threshold_metrics(df):
    y = df["label"].to_numpy(dtype=bool)
    scores = df["score"].to_numpy()
    rows = []

    for threshold in THRESHOLDS:
        pred = scores >= threshold
        tp = int(np.sum(pred & y))
        fp = int(np.sum(pred & ~y))
        tn = int(np.sum(~pred & ~y))
        fn = int(np.sum(~pred & y))
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)

        rows.append({
            "threshold": threshold,
            "accuracy": (tp + tn) / max(1, tp + fp + tn + fn),
            "balanced_accuracy": 0.5 * (recall + tn / max(1, tn + fp)),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fpr": fp / max(1, fp + tn),
            "pruning_rate": float(pred.mean()),
            "oracle_pruning_rate": float(y.mean()),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        })

    return pd.DataFrame(rows)


def get_auc(df):
    if df["label"].nunique() < 2:
        return None
    return float(roc_auc_score(df["label"], df["score"]))


def summarize(pairs, transitions):
    brake = pairs[pairs["brake"] == 1]
    interrupted = pairs[pairs["label"] == 1]
    non_interrupted = pairs[pairs["label"] == 0]

    return {
        "n_pairs": len(pairs),
        "n_transitions": len(transitions),
        "coverage_all": float(pairs["known"].mean()),
        "coverage_brake": float(brake["known"].mean()),
        "coverage_interrupted": float(interrupted["known"].mean()),
        "coverage_non_interrupted": float(non_interrupted["known"].mean()),
        "auc_all_pairs": get_auc(pairs),
        "auc_brake_only": get_auc(brake),
        "auc_transition": get_auc(transitions),
        "auc_known_brake": get_auc(brake[brake["known"] == 1]),
        "oracle_pruning_rate": float(transitions["label"].mean()),
        "mean_soft_weight": float((1 - transitions["score"]**2).mean()),
    }


def plot_score_distribution(pairs, out):
    groups = [
        ("Interrupted BRAKE", pairs[(pairs["label"] == 1) & (pairs["brake"] == 1)], "#142D4E"),
        ("Non-interrupted BRAKE", pairs[(pairs["label"] == 0) & (pairs["brake"] == 1)], "#83A9CA"),
        ("Non-BRAKE", pairs[pairs["brake"] == 0], "#999999"),
    ]
    bins = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

    for ax, (label, df, color) in zip(axes, groups):
        if len(df):
            ax.hist(df["score"], bins=bins, weights=np.ones(len(df))/len(df),
                    color=color, alpha=0.85)
        ax.axvline(2/3, color="gray", linestyle="--", label="Uniform Q: 2/3")
        ax.axvline(0.75, color="red", linestyle="--", label="Threshold: 0.75")
        ax.set_title(f"{label} (n={len(df):,})")
        ax.set_ylabel("Fraction")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Detector score")
    fig.tight_layout()
    fig.savefig(out / "score_distribution.png", dpi=200)
    plt.close(fig)


def plot_roc(pairs, transitions, out):
    fig, ax = plt.subplots(figsize=(6, 6))
    datasets = [
        ("All pairs", pairs),
        ("BRAKE only", pairs[pairs["brake"] == 1]),
        ("Transition level", transitions),
    ]

    for label, df in datasets:
        auc = get_auc(df)
        if auc is None:
            continue
        fpr, tpr, _ = roc_curve(df["label"], df["score"])
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Interruption detection ROC")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "roc_curves.png", dpi=200)
    plt.close(fig)


def plot_thresholds(metrics, out):
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    for key in ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]:
        axes[0].plot(metrics["threshold"], metrics[key], marker="o", label=key)
    axes[0].set_ylabel("Metric")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    axes[1].plot(metrics["threshold"], metrics["pruning_rate"],
                 marker="o", label="Detector pruning")
    axes[1].axhline(metrics["oracle_pruning_rate"].iloc[0],
                    linestyle="--", color="gray", label="Oracle pruning")
    axes[1].set_xlabel("Threshold")
    axes[1].set_ylabel("Pruning rate")
    axes[1].legend()
    axes[1].grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out / "threshold_analysis.png", dpi=200)
    plt.close(fig)


def plot_precision_recall(pairs, transitions, out):
    fig, ax = plt.subplots(figsize=(6, 6))
    datasets = [
        ("All pairs", pairs),
        ("BRAKE only", pairs[pairs["brake"] == 1]),
        ("Transition level", transitions),
    ]
    for label, df in datasets:
        if df["label"].nunique() < 2:
            continue
        precision, recall, _ = precision_recall_curve(df["label"], df["score"])
        ax.plot(recall, precision, label=label)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "precision_recall.png", dpi=200)
    plt.close(fig)


def main():
    env_cfg, agents = load_pretrained()
    int_cfg = InterruptConfig(initiation="velocity", failure_tables=False) #"velocity"
    #int_cfg = InterruptConfig(initiation="failure", mode="proportional", theta=0.9, only_if_safer=False, predictor="one_step", failure_tables=False,)
    out = OUT / int_cfg.initiation
    out.mkdir(parents=True, exist_ok=True)

    pairs, transitions = collect_data(env_cfg, agents, int_cfg)
    summary = summarize(pairs, transitions)

    pair_metrics = threshold_metrics(pairs)
    brake_metrics = threshold_metrics(pairs[pairs["brake"] == 1])
    transition_metrics = threshold_metrics(transitions)

    pairs.to_csv(out / "pair_records.csv", index=False)
    transitions.to_csv(out / "transition_records.csv", index=False)
    pair_metrics.to_csv(out / "pair_thresholds.csv", index=False)
    brake_metrics.to_csv(out / "brake_thresholds.csv", index=False)
    transition_metrics.to_csv(out / "transition_thresholds.csv", index=False)

    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    plot_score_distribution(pairs, out)
    plot_roc(pairs, transitions, out)
    plot_thresholds(transition_metrics, out)
    plot_precision_recall(pairs, transitions, out)

    print("\nDetector summary:")
    print(json.dumps(summary, indent=4))
    print("\nTransition-level threshold analysis:")
    print(transition_metrics.round(4).to_string(index=False))
    print("\nBest threshold by transition-level F1:")
    print(transition_metrics.loc[transition_metrics["f1"].idxmax()])
    print("\nOutputs saved in", out)


if __name__ == "__main__":
    main()