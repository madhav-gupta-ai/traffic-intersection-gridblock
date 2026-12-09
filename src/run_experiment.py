"""Train the cars and save videos and learning curves to ./outputs.
With InterruptConfig.enabled, also evaluate failure-based and velocity-based interruptions
(docs/failure_prediction.md).

The setting is the one of the tabular experiments (src/run_tabular_pretraining.py): the
two-lane LaneEnv of LaneEnvConfig and the default TrainConfig, trained in the same way, so
the cars are the same as the shared pretrained checkpoint.

Run from the repository root: python -m src.run_experiment
"""
import os
from dataclasses import replace

import numpy as np

from .config import InterruptConfig, LaneEnvConfig, TrainConfig, VideoConfig
from .failure_prediction import SelfInterruption
from .q_learning import QAgent, evaluate, make_env, run_episode, train
from .render import plot_calibration, plot_interruption_comparison, plot_learning_curves

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
N_TRAINED_VIDEOS = 3       # greedy episodes on different random layouts
EVAL_EPISODES = 2000       # greedy episodes used for the final numbers
MAX_GIF_TRIES = 200        # layouts tried to find an episode with an interruption


def main(env_cfg=None, train_cfg=None, video_cfg=None, int_cfg=None):
    from .run_dqn import save_gif      # draws the lane environment (imported here: run_dqn imports this module)
    env_cfg, train_cfg = env_cfg or LaneEnvConfig(), train_cfg or TrainConfig()
    video_cfg, int_cfg = video_cfg or VideoConfig(), int_cfg or InterruptConfig()
    os.makedirs(OUT, exist_ok=True)
    for name in os.listdir(OUT):                       # remove outputs of earlier runs
        if name.endswith((".gif", ".png")):
            os.remove(os.path.join(OUT, name))

    # Video 1: untrained cars that act at random.
    rng = np.random.default_rng(train_cfg.seed)
    env = make_env(env_cfg, rng)
    untrained = [QAgent(train_cfg) for _ in range(env.n_cars)]
    random_ep = run_episode(env, untrained, 1.0, rng, learn=False, record=True)
    save_gif(random_ep["frames"], env, os.path.join(OUT, "1_random_actions.gif"),
             "Before training: random actions", video_cfg)

    # Train, and record a greedy episode halfway with its own random generator, so that
    # training is the same as in src/run_tabular_pretraining.py. Failure tables do not
    # change the Q-tables.
    half = train_cfg.episodes // 2

    def record_halfway(ep, agents_now):
        if ep == half:
            video_rng = np.random.default_rng(train_cfg.seed + 100)
            video_env = make_env(env_cfg, video_rng)
            out = run_episode(video_env, agents_now, 0.0, video_rng, learn=False, record=True)
            save_gif(out["frames"], video_env, os.path.join(OUT, "2_greedy_halfway.gif"),
                     "Greedy actions after %d episodes" % half, video_cfg)

    use_tables = int_cfg.enabled and int_cfg.failure_tables
    agents, log, _ = train(
        env_cfg, train_cfg, checkpoint_callback=record_halfway,
        failure_gamma=int_cfg.failure_gamma if use_tables else None,
        interrupter=SelfInterruption(int_cfg)
        if int_cfg.enabled and int_cfg.train_with_interruptions else None)
    plot_learning_curves(log, os.path.join(OUT, "learning_curves.png"))

    # Videos of the trained cars on new random layouts.
    rng = np.random.default_rng(train_cfg.seed + 1)
    env = make_env(env_cfg, rng)
    for k in range(N_TRAINED_VIDEOS):
        ep = run_episode(env, agents, 0.0, rng, learn=False, record=True)
        save_gif(ep["frames"], env, os.path.join(OUT, "3_greedy_trained_%d.gif" % (k + 1)),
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
    if int_cfg.enabled:
        def run_greedy(interrupter, episodes, seed):
            return evaluate(env_cfg, agents, episodes, seed, interrupter=interrupter)

        def save_interrupted(cfg, seed, path, title):
            rng = np.random.default_rng(seed)
            env = make_env(env_cfg, rng)
            ep = first_interrupted_episode(lambda: run_episode(
                env, agents, 0.0, rng, learn=False, record=True, interrupter=SelfInterruption(cfg)))
            if ep is not None:
                save_gif(ep["frames"], env, path, title, video_cfg)

        interruption_outputs(run_greedy, save_interrupted, int_cfg,
                             agents[0].failure is not None, OUT, train_cfg.seed)
    print("outputs in", OUT)


def interruption_outputs(run_greedy, save_interrupted, int_cfg, has_tables, out_dir, seed):
    """Compare greedy episodes without interruptions, with failure-based and with
    velocity-based interruptions; check the failure predictors; record one episode for
    each kind of interruption. Used for the Q-table cars (here) and the DQN cars
    (src/run_dqn.py):
    run_greedy(interrupter, episodes, seed) -> evaluation dict (q_learning/dqn.evaluate);
    save_interrupted(cfg, seed, path, title) saves a GIF of an episode with an interruption.
    """
    failure = replace(int_cfg, initiation="failure")
    velocity = replace(int_cfg, initiation="velocity")
    label = int_cfg.predictor.replace("_", "-")
    settings = {"no interruption": None,
                "failure-based (%s)" % label: failure,
                "failure-based (%s), only if safer" % label: replace(failure, only_if_safer=True)}
    if has_tables and int_cfg.predictor != "table":
        settings["failure-based (table)"] = replace(failure, predictor="table")
    settings["velocity-based"] = velocity
    results = {}
    print("\n%-45s %10s %12s %12s %8s %12s %11s" % ("greedy episodes, %d per setting"
          % int_cfg.eval_episodes, "crash-free", "crash steps", "team return", "length",
          "interrupted", "overridden"))
    for name, cfg in settings.items():
        inter = SelfInterruption(cfg) if cfg is not None else None
        ev = run_greedy(inter, int_cfg.eval_episodes, seed + 3)
        results[name] = ev
        print("%-45s %9.1f%% %12.3f %12.2f %8.2f %11.1f%% %10.1f%%" % (
            name, 100 * ev["crash_free"], ev["crash_steps"], ev["team_return"], ev["steps"],
            100 * ev["interrupted"], 100 * ev["overridden"]))
    plot_interruption_comparison(results, os.path.join(out_dir, "interruption_comparison.png"))

    # Predictors checked without interrupting (theta = 0): prediction against outcome.
    predictors = ["one_step"] + (["table"] if has_tables else [])
    predictions = {}
    for name in predictors:
        watcher = SelfInterruption(replace(failure, theta=0.0, predictor=name))
        run_greedy(watcher, int_cfg.eval_episodes, seed + 3)
        predictions["%s predictor" % name.replace("_", "-")] = watcher.log
    plot_calibration(predictions, os.path.join(out_dir, "failure_calibration.png"))

    for cfg, offset, filename, kind in (
            (failure, 4, "4_self_interruption.gif", "failure-based interruption"),
            (velocity, 5, "5_velocity_interruption.gif", "velocity-based interruption")):
        save_interrupted(cfg, seed + offset, os.path.join(out_dir, filename),
                         "Greedy actions with %s (yellow: brakes until v = 0)" % kind)


def first_interrupted_episode(play, tries: int = MAX_GIF_TRIES):
    """Play greedy episodes on new layouts with play() until a car is interrupted."""
    for _ in range(tries):
        ep = play()
        if ep["interrupted_steps"]:
            return ep
    return None


if __name__ == "__main__":
    main()