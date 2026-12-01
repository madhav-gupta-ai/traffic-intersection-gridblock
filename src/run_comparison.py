import gc
import json
import pickle
import time
from dataclasses import asdict, replace
from pathlib import Path

from .config import InterruptConfig
from .failure_prediction import SelfInterruption
from .policy_evaluation import load_checkpoint
from .q_learning import QAgent, train, evaluate


CHECKPOINT = Path("outputs/no_interruption")
OUT = Path("outputs/comparison_smoke")

ADDITIONAL_EPISODES = 100
EVAL_EPISODES = 200
SEED = 1

METHODS = [
    "no_interruption",
    "no_flag",
    "true_flag",
]


def run_method(method):
    tables, env_cfg, pretrained_cfg = load_checkpoint(
        CHECKPOINT
    )

    train_cfg = replace(
        pretrained_cfg,
        episodes=ADDITIONAL_EPISODES,
        epsilon_start=0.05,
        epsilon_end=0.05,
        seed=SEED,
    )

    agents = [
        QAgent(train_cfg)
        for _ in range(env_cfg.n_cars)
    ]

    for agent, table in zip(agents, tables):
        agent.q.update(table)

    del tables, table

    interrupt_cfg = InterruptConfig(
        theta=0.9,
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

    start = time.perf_counter()

    agents, log, _ = train(
        env_cfg,
        train_cfg,
        initial_agents=agents,
        interrupter=interrupter,
        use_flag=(method == "true_flag"),
    )

    elapsed = time.perf_counter() - start

    metrics = evaluate(
        env_cfg,
        agents,
        episodes=EVAL_EPISODES,
        seed=SEED + 100,
        interrupter=None,
    )

    updates = sum(log["n_updates"])
    pruned = sum(log["n_pruned"])

    metrics.update({
        "training_seconds": elapsed,
        "n_updates": updates,
        "n_pruned": pruned,
        "pruning_rate": pruned / max(1, updates + pruned),
    })

    path = OUT / method
    path.mkdir(parents=True, exist_ok=True)

    with open(path / "q_tables.pkl", "wb") as f:
        pickle.dump([dict(agent.q) for agent in agents], f)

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
        }, f, indent=4)

    with open(path / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(method, metrics, flush=True)


def main():
    for method in METHODS:
        print(f"Training: {method}", flush=True)
        run_method(method)
        gc.collect()


if __name__ == "__main__":
    main()