import json
import pickle
import time
from pathlib import Path
from dataclasses import asdict

import numpy as np
from .config import LaneEnvConfig, TrainConfig
from .lane_env import LaneEnv
from .q_learning import QAgent, train, evaluate, run_episode
from .render import plot_learning_curves
from .run_dqn import save_gif

EVAL_EPISODES = 2000
N_VIDEOS = 3


def record_video(env_cfg, agents, path, title, seed, epsilon=0.0):
    rng = np.random.default_rng(seed)
    env = LaneEnv(env_cfg, rng)
    ep = run_episode(env, agents, epsilon, rng, learn=False, record=True)
    save_gif(ep["frames"], env, str(path), title)


def main():
    env_cfg = LaneEnvConfig()
    train_cfg = TrainConfig()
    lane_type = "two_lane" if env_cfg.two_lanes else "one_lane"
    out = Path(f"outputs/tabular_{lane_type}_{env_cfg.n_cars}/pretraining_{train_cfg.episodes}")
    out.mkdir(parents=True, exist_ok=True)

    untrained = [QAgent(train_cfg) for _ in range(env_cfg.n_cars)]
    record_video(env_cfg, untrained, out / "1_random_actions.gif",
                 "Before training", seed=100, epsilon=1.0)

    def checkpoint(ep, agents):
        if ep % 5000 == 0:
            print(f"Episode {ep}/{train_cfg.episodes}", flush=True)
        if ep == train_cfg.episodes // 2:
            record_video(env_cfg, agents, out / "2_greedy_halfway.gif",
                         f"After {ep} episodes", seed=100)

    start = time.time()
    agents, log, _ = train(env_cfg, train_cfg, checkpoint_callback=checkpoint)
    minutes = (time.time() - start) / 60

    with open(out / "q_tables.pkl", "wb") as f:
        pickle.dump([dict(agent.q) for agent in agents], f)
    with open(out / "training_log.pkl", "wb") as f:
        pickle.dump(log, f)
    with open(out / "config.json", "w") as f:
        json.dump({"method": "no_interruption", "env_type": "LaneEnv",
                   "env": asdict(env_cfg), "train": asdict(train_cfg)}, f, indent=4)

    plot_learning_curves(log, str(out / "learning_curves.png"))
    metrics = {
        "train_minutes": minutes,
        "q_table_sizes": [len(a.q) for a in agents],
        "trained": evaluate(env_cfg, agents, EVAL_EPISODES, seed=train_cfg.seed+2),
        "untrained": evaluate(env_cfg, untrained, EVAL_EPISODES, seed=train_cfg.seed+2),
    }
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    for k in range(N_VIDEOS):
        record_video(env_cfg, agents, out / f"3_greedy_trained_{k+1}.gif",
                     f"After {train_cfg.episodes} episodes", seed=100+k)

    print(json.dumps(metrics, indent=4))
    print("Outputs saved in", out)


if __name__ == "__main__":
    main()