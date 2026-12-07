"""Compare final policies and plot multi-seed learning dynamics."""

import argparse
import gc
import json
import pickle
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd
from .policy_evaluation import compare_agents

# ============================================================
# Configuration
# ============================================================

PRETRAINED = Path("outputs/tabular_two_lane_5/pretraining_100000")
ROOT = PRETRAINED/"posttraining"
WINDOW = 1000
PRETRAIN_EPISODES = 100000
POSTTRAIN_EPISODES = 50000
METHODS = ["no_interruption", "no_flag", "true_flag", "detector_hard", "detector_soft"]
REFERENCES = ["no_interruption", "true_flag"]

LABELS = {
    "no_interruption": "No interruption",
    "no_flag": "No flag",
    "true_flag": "Oracle pruning",
    "random_pruning": "Random pruning",
    "detector_hard": "Detector (Hard)",
    "detector_soft": "Detector (Soft)",
}

COLORS = {
    "no_interruption": "#858585",
    "no_flag": "#D97732",
    "true_flag": "#25836D",
    "random_pruning": "#9B91AD",
    "detector_hard": "#173D68",
    "detector_soft": "#79A9D1",
}

LINESTYLES = {
    "no_interruption": "-",
    "no_flag": "-",
    "true_flag": "-",
    "random_pruning": "--",
    "detector_hard": "-",
    "detector_soft": "-",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "legend.frameon": False,
    "savefig.dpi": 300,
})

# ============================================================
# Load results
# ============================================================

def method_path(seed, method, mechanism):
    group = "baseline" if method == "no_interruption" else mechanism
    return ROOT/f"seed_{seed}"/group/method


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def load_tables(seed, method, mechanism):
    with open(method_path(seed, method, mechanism)/"q_tables.pkl", "rb") as f:
        return pickle.load(f)


def load_pretraining_log():
    with open(PRETRAINED/"training_log.pkl", "rb") as f:
        log = pickle.load(f)
    log.pop("detector_records", None)
    return pd.DataFrame(log)


def load_logs(seeds, methods, mechanism):
    logs = {}
    for method in methods:
        logs[method] = {}
        for seed in seeds:
            path = method_path(seed, method, mechanism)/"training_log.pkl"
            with open(path, "rb") as f:
                logs[method][seed] = pd.DataFrame(pickle.load(f))
    return logs


def load_evaluations(seeds, methods, mechanism):
    evaluations = {}
    for method in methods:
        evaluations[method] = {}
        for seed in seeds:
            path = method_path(seed, method, mechanism)/"checkpoint_evaluations.json"
            evaluations[method][seed] = load_json(path)
    return evaluations


def validate_runs(seeds, methods, mechanism):
    required = ["q_tables.pkl", "training_log.pkl",
                "checkpoint_evaluations.json", "metrics.json"]
    missing = []
    for seed in seeds:
        for method in methods:
            for filename in required:
                path = method_path(seed, method, mechanism)/filename
                if not path.exists():
                    missing.append(str(path))
    if missing:
        raise FileNotFoundError("Missing experiment files:\n" + "\n".join(missing))


# ============================================================
# Plot utilities
# ============================================================

def format_episodes(value, _):
    return "0" if value == 0 else f"{value/1000:g}k"

def plot_mean_std(ax, x, curves, method, marker=None):
    values = np.asarray(curves, dtype=float)
    mean = np.mean(values, axis=0)
    std = np.std(values, axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
    color = COLORS[method]
    ax.plot(x, mean, color=color, linewidth=1.2,
            linestyle=LINESTYLES[method], marker=marker,
            markersize=3, label=LABELS[method])
    if len(values) > 1:
        ax.fill_between(x, mean-std, mean+std, color=color, alpha=0.08)
    return mean, std


def style_axis(ax, ylabel, xlabel="Training episodes", percent=False):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_formatter(FuncFormatter(format_episodes))
    ax.grid(axis="y", alpha=0.2)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))


def save_figure(fig, path):
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def finish_plot(fig, ax, ylabel, path, percent=False, ylim=None):
    style_axis(ax, ylabel, "Additional training episodes", percent)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, path)


def rolling_ratio(numerator, denominator):
    return (numerator.rolling(WINDOW, min_periods=WINDOW).sum()
            / denominator.rolling(WINDOW, min_periods=WINDOW).sum().replace(0, np.nan))


# ============================================================
# Clean evaluation curves
# ============================================================

def evaluation_curves(evaluations, method, metric):
    data = evaluations[method]
    episodes = sorted(map(int, next(iter(data.values()))))
    curves = []
    for seed, records in data.items():
        if sorted(map(int, records)) != episodes:
            raise ValueError(f"Inconsistent checkpoints: {method}, seed {seed}")
        curves.append([records[str(ep)][metric] for ep in episodes])
    return np.asarray(episodes), curves


def plot_clean_evaluation(evaluations, methods, out):
    metrics = {
        "team_return": "Mean team return",
        "crash_free": "Crash-free rate",
        "crash_steps": "Mean crash steps",
        "all_reached_end": "Completion rate",
        "steps": "Mean episode length",
    }
    for metric, ylabel in metrics.items():
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for method in methods:
            x, curves = evaluation_curves(evaluations, method, metric)
            plot_mean_std(ax, x, curves, method, marker="o")
        percent = metric in ("crash_free", "all_reached_end")
        ylim = (0, 1) if percent else None
        finish_plot(fig, ax, ylabel, out/f"clean_{metric}.png", percent, ylim)


# ============================================================
# Training curves
# ============================================================

def training_curve(df, metric):
    if metric == "team_return":
        return df["team_return"].rolling(WINDOW).mean().to_numpy()
    if metric == "crash_free":
        return (df["crash_steps"] == 0).rolling(WINDOW).mean().to_numpy()
    numerator = {
        "pruning_rate": "n_pruned",
        "oracle_pruning_rate": "n_oracle_pruned",
        "mean_weight": "weight_sum",
        "interruption_rate": "interrupted_steps",
        "override_rate": "overridden_steps",
    }[metric]
    return rolling_ratio(df[numerator], df["car_steps"]).to_numpy()


def plot_training(logs, methods, out):
    metrics = {
        "team_return": "Training team return",
        "crash_free": "Training crash-free rate",
        "pruning_rate": "Pruning rate",
        "oracle_pruning_rate": "Oracle pruning rate",
        "mean_weight": "Mean update weight",
        "interruption_rate": "Interruption rate",
        "override_rate": "Override rate",
    }
    for metric, ylabel in metrics.items():
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for method in methods:
            curves = [training_curve(df, metric) for df in logs[method].values()]
            x = np.arange(1, len(curves[0])+1)
            plot_mean_std(ax, x, curves, method)
        percent = metric not in ("team_return", "mean_weight")
        ylim = (0, 1.05) if metric != "team_return" else None
        finish_plot(fig, ax, ylabel, out/f"training_{metric}.png", percent, ylim)


# ============================================================
# Detector metrics
# ============================================================

def detector_curves(df):
    tp, fp, tn, fn = [df[k].rolling(WINDOW).sum()
                      for k in ("tp", "fp", "tn", "fn")]
    return {
        "accuracy": (tp+tn)/(tp+fp+tn+fn),
        "precision": tp/(tp+fp),
        "recall": tp/(tp+fn),
        "f1": 2*tp/(2*tp+fp+fn),
        "balanced_accuracy": 0.5*(tp/(tp+fn)+tn/(tn+fp)),
        "false_positive_rate": fp/(fp+tn),
    }


def plot_detector_metrics(logs, out):
    metrics = ["accuracy", "precision", "recall", "f1",
               "balanced_accuracy", "false_positive_rate"]
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for method in ("detector_hard", "detector_soft"):
            curves = [detector_curves(df)[metric].to_numpy()
                      for df in logs[method].values()]
            x = np.arange(1, len(curves[0])+1)
            plot_mean_std(ax, x, curves, method)
        finish_plot(fig, ax, metric.replace("_", " ").title(),
                    out/f"detector_{metric}.png", True, (0, 1.05))


# ============================================================
# Full learning curves: pre-training + post-training
# ============================================================

def style_full_axis(ax, ylabel, mechanism, percent=False):
    ax.axvspan(PRETRAIN_EPISODES,
               PRETRAIN_EPISODES+POSTTRAIN_EPISODES,
               color="#173D68", alpha=0.035)
    ax.axvline(PRETRAIN_EPISODES, color="#555555",
               linestyle="--", linewidth=1.2)
    ax.set_xlim(0, PRETRAIN_EPISODES+POSTTRAIN_EPISODES)
    ax.set_xticks(np.arange(0, 150001, 25000))
    style_axis(ax, ylabel, percent=percent)
    title = "Velocity-based interruption" if mechanism == "velocity" else "Failure-based interruption"
    ax.set_title(title, pad=28)
    ax.text(1/3, 1.02, "Pre-training", transform=ax.transAxes,
            ha="center", fontsize=10, color="#666666")
    ax.text(5/6, 1.02, "Post-training", transform=ax.transAxes,
            ha="center", fontsize=10, color="#666666")


def shared_legend(fig, axes, methods):
    handles = {}
    for ax in axes:
        h, labels = ax.get_legend_handles_labels()
        handles.update(zip(labels, h))
    labels = [LABELS[m] for m in methods if LABELS[m] in handles]
    fig.legend([handles[label] for label in labels], labels,
               loc="lower center", ncol=min(3, len(labels)),
               bbox_to_anchor=(0.5, 0.01))


def plot_full_training(all_logs, methods, out):
    pre = load_pretraining_log()
    mechanisms = list(all_logs)
    for metric, ylabel in {
        "team_return": "Mean training return",
        "crash_free": "Training crash-free rate",
    }.items():
        fig, axes = plt.subplots(1, len(mechanisms),
                                 figsize=(7*len(mechanisms), 5),
                                 sharey=True, squeeze=False)
        axes = axes.ravel()
        pre_curve = training_curve(pre, metric)
        for ax, mechanism in zip(axes, mechanisms):
            logs = all_logs[mechanism]
            ax.plot(np.arange(1, len(pre_curve)+1), pre_curve,
                    color=COLORS["no_interruption"], linewidth=2)
            for method in methods:
                curves = []
                for df in logs[method].values():
                    combined = pd.concat([pre, df], ignore_index=True)
                    curve = training_curve(combined, metric)
                    curves.append(curve[len(pre)-1:])
                x = np.arange(PRETRAIN_EPISODES,
                              PRETRAIN_EPISODES+len(curves[0]))
                plot_mean_std(ax, x, curves, method)
            style_full_axis(ax, ylabel, mechanism, metric == "crash_free")
            if metric == "crash_free":
                ax.set_ylim(0, 1)
        shared_legend(fig, axes, methods)
        fig.tight_layout(rect=(0, 0.13, 1, 0.97))
        save_figure(fig, out/f"full_training_{metric}.png")


def plot_full_clean_evaluation(all_evaluations, methods, out):
    path = PRETRAINED/"checkpoint_evaluations.json"
    if not path.exists():
        print("Skipping full clean evaluation: pre-training checkpoints unavailable.", flush=True)
        return
    pre = load_json(path)
    pre_x = sorted(map(int, pre))
    if pre_x[-1] != PRETRAIN_EPISODES:
        raise ValueError("Pre-training evaluation does not end at 100k")

    mechanisms = ["velocity", "failure"]
    for metric, ylabel in {
        "team_return": "Mean team return",
        "crash_free": "Crash-free rate",
    }.items():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
        pre_y = [pre[str(ep)][metric] for ep in pre_x]

        for ax, mechanism in zip(axes, mechanisms):
            title = "Velocity-based interruption" if mechanism == "velocity" else "Failure-based interruption"
            if mechanism not in all_evaluations:
                ax.set_title(title, pad=28)
                ax.set_facecolor("white")
                ax.tick_params(axis="both", which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
                continue

            evaluations = {mechanism: load_evaluations(seeds, methods, mechanism) for mechanism in ["velocity", "failure"]}
            ax.plot(pre_x, pre_y, color=COLORS["no_interruption"],
                    linewidth=1.6, marker="o", markersize=2.5)

            for method in methods:
                x, curves = evaluation_curves(evaluations, method, metric)
                values = np.asarray(curves, dtype=float)
                mean = values.mean(axis=0)
                std = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
                x = PRETRAIN_EPISODES+x
                ax.plot(x, mean, color=COLORS[method],
                        linewidth=0.8, linestyle=LINESTYLES[method],
                        marker="o", markersize=2, label=LABELS[method])
                ax.fill_between(x, mean-std, mean+std,
                                color=COLORS[method], alpha=0.06, linewidth=0)

            style_full_axis(ax, ylabel, mechanism, metric == "crash_free")
            if mechanism == "failure":
                ax.set_ylabel("")

        if metric == "crash_free":
            axes[0].set_ylim(0, 1)
        else:
            lower, upper = axes[0].get_ylim()
            axes[0].set_ylim(min(0, lower), max(0, upper))

        shared_legend(fig, axes, methods)
        fig.tight_layout(rect=(0, 0.17, 1, 0.97))
        save_figure(fig, out/f"full_clean_{metric}.png")


# ============================================================
# Final policy comparison
# ============================================================

def compare_final_policies(seed, mechanism, methods, recompute=False):
    out = ROOT/f"seed_{seed}"/mechanism/"comparison"
    out.mkdir(parents=True, exist_ok=True)
    path = out/"policy_comparison.json"
    results = load_json(path) if path.exists() and not recompute else {}

    for reference in REFERENCES:
        results.setdefault(reference, {})
        pending = [m for m in methods if m not in results[reference]]
        if not pending:
            continue
        print(f"Seed {seed} | Reference: {reference}", flush=True)
        ref_tables = load_tables(seed, reference, mechanism)
        for method in pending:
            print(f"  Comparing {method}", flush=True)
            tables = ref_tables if method == reference else load_tables(seed, method, mechanism)
            per_agent = compare_agents(ref_tables, tables)
            summary = {k: float(np.mean([r[k] for r in per_agent]))
                       for k in per_agent[0]}
            results[reference][method] = {
                "summary": summary,
                "per_agent": per_agent,
            }
            save_json(results, path)
            del tables
            gc.collect()
        del ref_tables
        gc.collect()
    return results


def collect_policy_results(seeds, methods, mechanism, out, recompute=False):
    rows = []
    for seed in seeds:
        results = compare_final_policies(seed, mechanism, methods, recompute)
        for reference in REFERENCES:
            for method in methods:
                rows.append({
                    "seed": seed,
                    "mechanism": mechanism,
                    "reference": reference,
                    "method": method,
                    **results[reference][method]["summary"],
                })
    df = pd.DataFrame(rows)
    df.to_csv(out/"policy_per_seed.csv", index=False)
    summary = df.groupby(["reference", "method"])[
        df.select_dtypes(include="number").columns.drop("seed")
    ].agg(["mean", "std"])
    summary.to_csv(out/"policy_summary.csv")
    return df


def plot_policy_comparison(df, methods, out):
    metrics = {
        "policy_distance": "Policy distance (1 - agreement)",
        "policy_agreement": "Policy agreement",
        "q_mae": "Q-value MAE",
        "state_coverage": "Reference state coverage",
        "test_state_coverage": "Test state coverage",
        "state_jaccard": "State Jaccard similarity",
    }
    for metric, ylabel in metrics.items():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
        for ax, reference in zip(axes, REFERENCES):
            subset = df[df["reference"] == reference]
            for i, method in enumerate(methods):
                values = subset[subset["method"] == method][metric].to_numpy()
                mean = np.mean(values)
                std = np.std(values, ddof=1) if len(values) > 1 else 0
                ax.bar(i, mean, yerr=std, capsize=4,
                       color=COLORS[method], alpha=0.85)
                ax.scatter(np.full(len(values), i), values,
                           color="#333333", s=12, zorder=3)
            ax.set_title(f"Reference: {LABELS[reference]}")
            ax.set_xticks(range(len(methods)))
            ax.set_xticklabels([LABELS[m] for m in methods],
                               rotation=25, ha="right")
            ax.grid(axis="y", alpha=0.2)
            if metric != "q_mae":
                ax.set_ylim(0, 1.05)
                ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        axes[0].set_ylabel(ylabel)
        fig.tight_layout()
        save_figure(fig, out/f"final_{metric}.png")


# ============================================================
# Final performance summary
# ============================================================

def collect_final_metrics(seeds, methods, mechanism, out):
    rows = []
    for seed in seeds:
        for method in methods:
            data = load_json(method_path(seed, method, mechanism)/"metrics.json")
            rows.append({
                "seed": seed,
                "mechanism": mechanism,
                "method": method,
                "train_minutes": data["train_minutes"],
                "mean_q_table_size": np.mean(data["q_table_sizes"]),
                **{f"clean_{k}": v for k, v in data["clean_evaluation"].items()},
                **{f"train_{k}": v for k, v in data["training"].items()},
            })
    df = pd.DataFrame(rows)
    df.to_csv(out/"metrics_per_seed.csv", index=False)
    columns = df.select_dtypes(include="number").columns.drop("seed")
    summary = df.groupby("method")[columns].agg(["mean", "std"])
    summary.to_csv(out/"metrics_summary.csv")
    return df


def plot_final_performance(df, methods, out):
    metrics = {
        "clean_team_return": "Mean team return",
        "clean_crash_free": "Crash-free rate",
        "clean_crash_steps": "Mean crash steps",
        "clean_all_reached_end": "Completion rate",
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (metric, ylabel) in zip(axes.ravel(), metrics.items()):
        for i, method in enumerate(methods):
            values = df[df["method"] == method][metric].to_numpy()
            mean = np.mean(values)
            std = np.std(values, ddof=1) if len(values) > 1 else 0
            ax.bar(i, mean, yerr=std, capsize=4, color=COLORS[method])
            ax.scatter(np.full(len(values), i), values,
                       color="#333333", s=14, zorder=3)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([LABELS[m] for m in methods],
                           rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.2)
        if metric in ("clean_crash_free", "clean_all_reached_end"):
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.tight_layout()
    save_figure(fig, out/"final_performance.png")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mechanism", choices=["velocity", "failure", "both"],
                        default="velocity")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--include-random", action="store_true")
    parser.add_argument("--skip-policy", action="store_true")
    parser.add_argument("--recompute-policy", action="store_true")
    args = parser.parse_args()

    methods = METHODS.copy()
    if args.include_random:
        methods.insert(3, "random_pruning")
    mechanisms = ["velocity", "failure"] if args.mechanism == "both" else [args.mechanism]
    seed_tag = "seeds_"+"_".join(map(str, args.seeds))
    if args.include_random:
        seed_tag += "_with_random"
    root_out = ROOT/"comparison"/seed_tag
    all_logs, all_evaluations = {}, {}

    for mechanism in mechanisms:
        validate_runs(args.seeds, methods, mechanism)
        out = root_out/mechanism
        out.mkdir(parents=True, exist_ok=True)
        logs = load_logs(args.seeds, methods, mechanism)
        evaluations = load_evaluations(args.seeds, methods, mechanism)
        all_logs[mechanism] = logs
        all_evaluations[mechanism] = evaluations
        plot_clean_evaluation(evaluations, methods, out)
        plot_training(logs, methods, out)
        plot_detector_metrics(logs, out)
        metrics = collect_final_metrics(args.seeds, methods, mechanism, out)
        plot_final_performance(metrics, methods, out)

        if not args.skip_policy:
            policies = collect_policy_results(args.seeds, methods, mechanism,
                                              out, args.recompute_policy)
            plot_policy_comparison(policies, methods, out)

    full_out = root_out/args.mechanism
    full_out.mkdir(parents=True, exist_ok=True)
    plot_full_training(all_logs, methods, full_out)
    plot_full_clean_evaluation(all_evaluations, methods, full_out)
    print(f"\nPlots saved to {root_out}", flush=True)


if __name__ == "__main__":
    main()