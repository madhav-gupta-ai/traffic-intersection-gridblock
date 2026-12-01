import json
import pickle
from pathlib import Path

import numpy as np

from .config import EnvConfig, TrainConfig
from .failure_prediction import epsilon_greedy_probs


def load_checkpoint(path):
    path = Path(path)

    with open(path / "config.json") as f:
        config = json.load(f)

    with open(path / "q_tables.pkl", "rb") as f:
        q_tables = pickle.load(f)

    env_cfg = EnvConfig(**config["env"])
    train_cfg = TrainConfig(**config["train"])

    return q_tables, env_cfg, train_cfg


def compare_q_tables(q_ref, q_test, epsilon=0.0):
    common = 0
    policy_distance = 0.0
    q_error = 0.0

    for obs, ref_values in q_ref.items():
        if obs not in q_test:
            continue

        test_values = q_test[obs]

        ref_policy = epsilon_greedy_probs(
            ref_values, epsilon
        )
        test_policy = epsilon_greedy_probs(
            test_values, epsilon
        )

        policy_distance += 0.5 * np.abs(
            ref_policy - test_policy
        ).sum()

        q_error += np.abs(
            ref_values - test_values
        ).mean()

        common += 1

    return {
        "common_states": common,
        "state_coverage": common / max(1, len(q_ref)),
        "policy_agreement": (
            1 - policy_distance / common
            if common else np.nan
        ),
        "q_mae": (
            q_error / common if common else np.nan
        ),
    }


def compare_agents(ref_tables, test_tables, epsilon=0.0):
    if len(ref_tables) != len(test_tables):
        raise ValueError("Different numbers of agents")

    return [
        compare_q_tables(ref, test, epsilon)
        for ref, test in zip(ref_tables, test_tables)
    ]


if __name__ == "__main__":
    tables, env_cfg, train_cfg = load_checkpoint(
        "outputs/no_interruption"
    )

    results = compare_agents(tables, tables)

    for i, result in enumerate(results):
        print(f"Agent {i}: {result}")