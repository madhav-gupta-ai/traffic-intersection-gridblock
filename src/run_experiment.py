"""Train the cars and save videos and learning curves to ./outputs.

Run from the repository root: python -m src.run_experiment
"""
import os

import numpy as np
import pickle
import json
from dataclasses import asdict

from .config import EnvConfig, TrainConfig, VideoConfig
from .intersection_env import IntersectionEnv
from .q_learning import QAgent, evaluate, run_episode, train
from .render import plot_learning_curves, save_gif

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
OUT = os.path.join(OUT, "no_interruption")
N_TRAINED_VIDEOS = 3       # greedy episodes on different random layouts
EVAL_EPISODES = 2000       # greedy episodes used for the final numbers


def main():
    env_cfg, train_cfg, video_cfg = EnvConfig(), TrainConfig(), VideoConfig()
    os.makedirs(OUT, exist_ok=True)
    for name in os.listdir(OUT):                       # remove outputs of earlier runs
        if name.endswith((".gif", ".png")):
            os.remove(os.path.join(OUT, name))

    # Video 1: untrained cars that act at random.
    rng = np.random.default_rng(train_cfg.seed)
    env = IntersectionEnv(env_cfg, rng)
    untrained = [QAgent(train_cfg) for _ in range(env.n_cars)]
    random_ep = run_episode(env, untrained, 1.0, rng, learn=False, record=True)
    save_gif(random_ep["frames"], env_cfg, os.path.join(OUT, "1_random_actions.gif"),
             "Before training: random actions", video_cfg)

    # Train, and record a greedy episode halfway.
    half = train_cfg.episodes // 2
    agents, log, rec = train(env_cfg, train_cfg, snapshots=(half,))
    save_gif(rec[half]["frames"], env_cfg, os.path.join(OUT, "2_greedy_halfway.gif"),
             "Greedy actions after %d episodes" % half, video_cfg)
    
    # Save trained Q-tables
    with open(os.path.join(OUT, "q_tables.pkl"), "wb") as f:
        pickle.dump([dict(agent.q) for agent in agents], f)

    # Save training logs
    with open(os.path.join(OUT, "training_log.pkl"), "wb") as f:
        pickle.dump(log, f)

    # Save experiment configuration
    with open(os.path.join(OUT, "config.json"), "w") as f:
        json.dump({
            "method": "no_interruption",
            "env": asdict(env_cfg),
            "train": asdict(train_cfg),
        }, f, indent=4)

    print("Q-tables and training logs saved.")

    plot_learning_curves(log, os.path.join(OUT, "learning_curves.png"))

    # Videos of the trained cars on new random layouts.
    rng = np.random.default_rng(train_cfg.seed + 1)
    env = IntersectionEnv(env_cfg, rng)
    for k in range(N_TRAINED_VIDEOS):
        ep = run_episode(env, agents, 0.0, rng, learn=False, record=True)
        save_gif(ep["frames"], env_cfg, os.path.join(OUT, "3_greedy_trained_%d.gif" % (k + 1)),
                 "Greedy actions after %d episodes (layout %d)" % (train_cfg.episodes, k + 1), video_cfg)

    last = slice(-1000, None)
    print("Q-table sizes (observations seen):", [len(a.q) for a in agents])
    print("last 1000 training episodes: team return %.2f, crash steps %.3f, length %.2f" % (
        np.mean(log["team_return"][last]), np.mean(log["crash_steps"][last]), np.mean(log["steps"][last])))
    for label, who in (("untrained (random greedy ties)", untrained), ("trained", agents)):
        ev = evaluate(env_cfg, who, EVAL_EPISODES, seed=train_cfg.seed + 2)
        print("%s, %d greedy episodes on random layouts: team return %.2f, crash-free %.1f%%, "
              "all reached end %.1f%%, length %.2f" % (
                  label, EVAL_EPISODES, ev["team_return"], 100 * ev["crash_free"],
                  100 * ev["all_reached_end"], ev["steps"]))
    print("outputs in", OUT)


if __name__ == "__main__":
    main()
