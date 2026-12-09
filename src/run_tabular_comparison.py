import argparse
import gc
import json
import pickle
import time
from pathlib import Path
from dataclasses import asdict, replace
import numpy as np
from collections import defaultdict
from .config import LaneEnvConfig, TrainConfig, InterruptConfig
from .q_learning import QAgent, train, evaluate
from .failure_prediction import SelfInterruption
from .interruption_detector import InterruptionDetector
from .run_tabular_pretraining import record_video
from .render import plot_learning_curves

PRETRAINED = Path("outputs/tabular_two_lane_5/pretraining_100000")
POSTTRAIN_EPISODES = 50000
CHECKPOINT_INTERVAL = 10000
EVAL_EPISODES = 2000
EPSILON = 0.05
THRESHOLD = 2/3
TEMPERATURE = 1.0
BETA = 2.0
SEED = 1
EVAL_SEED = 101

METHODS = ["no_interruption", "no_flag", "true_flag", "detector_hard", "detector_soft", "random_pruning"]


def load_config(seed):
    with open(PRETRAINED/"config.json") as f:
        config = json.load(f)
    env_cfg = LaneEnvConfig(**config["env"])
    train_cfg = TrainConfig(**config["train"])
    train_cfg = replace(train_cfg, episodes=POSTTRAIN_EPISODES,
                        epsilon_start=EPSILON, epsilon_end=EPSILON, seed=seed)
    return env_cfg, train_cfg


def load_agents(env_cfg, train_cfg):
    with open(PRETRAINED/"q_tables.pkl", "rb") as f:
        tables = pickle.load(f)
    agents = [QAgent(train_cfg) for _ in range(env_cfg.n_cars)]
    for agent, table in zip(agents, tables):
        agent.q.update(table)
    return agents


class QTablePickler(pickle.Pickler):
    def reducer_override(self, obj):
        if isinstance(obj, defaultdict):
            return dict, (), None, None, iter(obj.items())
        return NotImplemented

def save_q_tables(agents, path):
    path = Path(path)
    tmp = path.with_suffix(".pkl.tmp")
    with tmp.open("wb") as f:
        QTablePickler(f, protocol=pickle.HIGHEST_PROTOCOL).dump([agent.q for agent in agents])
    tmp.replace(path)


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def summarize_training(log):
    n = sum(log["car_steps"])
    tp, fp, tn, fn = [sum(log[k]) for k in ("tp", "fp", "tn", "fn")]
    metrics = {
        "mean_team_return": float(np.mean(log["team_return"])),
        "crash_free": float(np.mean(np.array(log["crash_steps"]) == 0)),
        "mean_crash_steps": float(np.mean(log["crash_steps"])),
        "completion_rate": float(np.mean(log["all_reached_end"])),
        "n_transitions": n,
        "n_updates": sum(log["n_updates"]),
        "pruning_rate": sum(log["n_pruned"])/max(1, n),
        "oracle_pruning_rate": sum(log["n_oracle_pruned"])/max(1, n),
        "mean_weight": sum(log["weight_sum"])/max(1, n),
        "interruption_rate": sum(log["interrupted_steps"])/max(1, n),
        "override_rate": sum(log["overridden_steps"])/max(1, n),
    }
    if tp + fp + tn + fn > 0:
        metrics.update({
            "accuracy": (tp+tn)/(tp+fp+tn+fn),
            "precision": tp/max(1, tp+fp),
            "recall": tp/max(1, tp+fn),
            "f1": 2*tp/max(1, 2*tp+fp+fn),
            "balanced_accuracy": 0.5*(tp/max(1, tp+fn)+tn/max(1, tn+fp)),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        })
    return metrics


def run_method(method, mechanism, env_cfg, train_cfg):
    group = "baseline" if method == "no_interruption" else mechanism
    out = PRETRAINED/"posttraining"/f"seed_{train_cfg.seed}"/group/method
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}\n{group}/{method}\n{'='*60}", flush=True)

    agents = load_agents(env_cfg, train_cfg)
    if method == "no_interruption":
        int_cfg = None
    elif mechanism == "failure":
        int_cfg = InterruptConfig(initiation="failure", mode="proportional", theta=0.9, only_if_safer=False, predictor="one_step", failure_tables=False)
    else:
        int_cfg = InterruptConfig(initiation="velocity", failure_tables=False)
    interrupter = None if int_cfg is None else SelfInterruption(int_cfg)
    detector = InterruptionDetector(
        temperature=TEMPERATURE, threshold=THRESHOLD, beta=BETA
    ) if method.startswith("detector") else None
    pruning = {"detector_hard": "hard", "detector_soft": "soft", "random_pruning": "random",}.get(method, "none")
    
    random_pruning_rate = 0.0
    if method == "random_pruning":
        hard_path = out.parent/"detector_hard"/"metrics.json"
        with open(hard_path) as f:
            hard_metrics = json.load(f)
        random_pruning_rate = hard_metrics["training"]["pruning_rate"]
        print(f"Matched hard pruning rate: {random_pruning_rate:.4%}", flush=True)

    save_json({
        "method": method,
        "mechanism": None if int_cfg is None else mechanism,
        "pretrained": str(PRETRAINED),
        "env": asdict(env_cfg),
        "train": asdict(train_cfg),
        "interruption": None if int_cfg is None else asdict(int_cfg),
        "eval_episodes": EVAL_EPISODES,
        "eval_seed": EVAL_SEED,
        "random_pruning_rate": random_pruning_rate if method == "random_pruning" else None,
        "detector": None if detector is None else {"temperature": TEMPERATURE, "threshold": THRESHOLD, "beta": BETA, "velocity_mask": True},
    }, out/"config.json")

    evaluations = {"0": evaluate(env_cfg, agents, EVAL_EPISODES, EVAL_SEED)}

    def checkpoint(ep, agents):
        if ep % 5000 == 0:
            print(f"Episode {ep}/{train_cfg.episodes}", flush=True)

        if ep % CHECKPOINT_INTERVAL == 0 or ep == train_cfg.episodes:
            metrics = evaluate(env_cfg, agents, EVAL_EPISODES, EVAL_SEED)
            evaluations[str(ep)] = metrics
            save_json(evaluations, out/"checkpoint_evaluations.json")
            print(json.dumps(metrics, indent=4), flush=True)

    # Training
    start = time.time()

    agents, log, _ = train(
        env_cfg, train_cfg, initial_agents=agents,
        interrupter=interrupter,
        use_flag=method=="true_flag",
        detector=detector,
        pruning=pruning,
        checkpoint_callback=checkpoint,
        random_pruning_rate=random_pruning_rate,
    )

    train_minutes = (time.time() - start) / 60

    # Save essential artifacts first
    with open(out/"training_log.pkl", "wb") as f:
        pickle.dump(log, f)

    # Compute summary metrics
    metrics = {
        "train_minutes": train_minutes,
        "q_table_sizes": [len(a.q) for a in agents],
        "training": summarize_training(log),
        "clean_evaluation": evaluations[str(train_cfg.episodes)],
    }

    save_json(metrics, out/"metrics.json")
    print(json.dumps(metrics, indent=4), flush=True)

    print("Saving Q-tables...", flush=True)
    save_q_tables(agents, out/"q_tables.pkl")
    print("Q-tables saved successfully.", flush=True)

    # Generate visualizations
    plot_learning_curves(log, str(out/"learning_curves.png"))

    for k in range(3):
        record_video(
            env_cfg, agents, out/f"greedy_{k+1}.gif",
            f"{method}: after {train_cfg.episodes} episodes",
            seed=100+k,
        )

    del agents, log
    gc.collect()

    return metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mechanism", choices=["velocity", "failure"], default="velocity")
    parser.add_argument("--method", choices=METHODS+["all"], default="all")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    env_cfg, train_cfg = load_config(args.seed)
    methods = METHODS if args.method == "all" else [args.method]
    for method in methods:
        run_method(method, args.mechanism, env_cfg, train_cfg)


if __name__ == "__main__":
    main()