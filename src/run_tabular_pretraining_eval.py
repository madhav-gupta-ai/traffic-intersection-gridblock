import json
import pickle
import time
from pathlib import Path
from dataclasses import asdict

from .config import LaneEnvConfig, TrainConfig
from .q_learning import QAgent, train, evaluate

PRETRAINED = Path("outputs/tabular_two_lane_5/pretraining_100000")
OUT = PRETRAINED.parent / "pretraining_100000_eval"
EVAL_EPISODES = 2000
EVAL_SEED = 101
CHECKPOINT_INTERVAL = 10000

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(PRETRAINED/"config.json") as f:
        config = json.load(f)
    env_cfg = LaneEnvConfig(**config["env"])
    train_cfg = TrainConfig(**config["train"])
    agents = [QAgent(train_cfg) for _ in range(env_cfg.n_cars)]
    evaluations = {}

    def evaluate_checkpoint(ep, agents):
        metrics = evaluate(env_cfg, agents, EVAL_EPISODES, EVAL_SEED)
        evaluations[str(ep)] = metrics
        with open(OUT/"checkpoint_evaluations.json", "w") as f:
            json.dump(evaluations, f, indent=4)
        print(f"Episode {ep}/{train_cfg.episodes}", flush=True)
        print(json.dumps(metrics, indent=4), flush=True)

    def checkpoint(ep, agents):
        if ep % CHECKPOINT_INTERVAL == 0 or ep == train_cfg.episodes:
            evaluate_checkpoint(ep, agents)

    start = time.time()
    evaluate_checkpoint(0, agents)
    agents, log, _ = train(env_cfg, train_cfg, initial_agents=agents, checkpoint_callback=checkpoint)

    with open(OUT/"q_tables.pkl", "wb") as f:
        pickle.dump([dict(agent.q) for agent in agents], f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(OUT/"training_log.pkl", "wb") as f:
        pickle.dump(log, f)
    with open(OUT/"config.json", "w") as f:
        json.dump({"env": asdict(env_cfg), "train": asdict(train_cfg), "eval_seed": EVAL_SEED, "eval_episodes": EVAL_EPISODES}, f, indent=4)

    print(f"Total time: {(time.time()-start)/60:.2f} minutes")
    print("Outputs saved in", OUT)

if __name__ == "__main__":
    main()