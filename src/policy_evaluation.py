import json
import pickle
from pathlib import Path
import numpy as np
from .config import EnvConfig, LaneEnvConfig, TrainConfig


def load_checkpoint(path):
    path = Path(path)
    with open(path/"config.json") as f:
        config = json.load(f)
    with open(path/"q_tables.pkl", "rb") as f:
        q_tables = pickle.load(f)
    env_class = LaneEnvConfig if "two_lanes" in config["env"] else EnvConfig
    env_cfg = env_class(**config["env"])
    train_cfg = TrainConfig(**config["train"])
    return q_tables, env_cfg, train_cfg


def policy_probs(values, epsilon=0.0):
    best = values == values.max(axis=1, keepdims=True)
    return (1-epsilon)*best/best.sum(axis=1, keepdims=True) + epsilon/values.shape[1]


def compare_q_tables(q_ref, q_test, epsilon=0.0, batch_size=50000):
    common = 0
    policy_distance = 0.0
    q_error = 0.0
    ref_batch, test_batch = [], []

    def compare_batch(ref_batch, test_batch):
        ref = np.asarray(ref_batch)
        test = np.asarray(test_batch)
        ref_policy = policy_probs(ref, epsilon)
        test_policy = policy_probs(test, epsilon)
        distance = 0.5*np.abs(ref_policy-test_policy).sum()
        error = np.abs(ref-test).mean(axis=1).sum()
        return float(distance), float(error)

    for obs, ref_values in q_ref.items():
        if obs not in q_test:
            continue
        ref_batch.append(ref_values)
        test_batch.append(q_test[obs])
        common += 1
        if len(ref_batch) >= batch_size:
            distance, error = compare_batch(ref_batch, test_batch)
            policy_distance += distance
            q_error += error
            ref_batch.clear()
            test_batch.clear()

    if ref_batch:
        distance, error = compare_batch(ref_batch, test_batch)
        policy_distance += distance
        q_error += error

    return {
        "ref_states": len(q_ref),
        "test_states": len(q_test),
        "common_states": common,
        "state_coverage": common/max(1, len(q_ref)),
        "test_state_coverage": common/max(1, len(q_test)),
        "state_jaccard": common/max(1, len(q_ref)+len(q_test)-common),
        "policy_agreement": 1-policy_distance/common if common else np.nan,
        "policy_distance": policy_distance/common if common else np.nan,
        "q_mae": q_error/common if common else np.nan,
    }


def compare_agents(ref_tables, test_tables, epsilon=0.0):
    if len(ref_tables) != len(test_tables):
        raise ValueError("Different numbers of agents")
    return [compare_q_tables(ref, test, epsilon)
            for ref, test in zip(ref_tables, test_tables)]


if __name__ == "__main__":
    tables, _, _ = load_checkpoint(
        "outputs/tabular_two_lane_5/pretraining_100000")
    results = compare_agents(tables, tables)
    for i, result in enumerate(results):
        print(f"Agent {i}: {result}")