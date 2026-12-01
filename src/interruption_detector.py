"""Policy-based Bayesian interruption detector.

No additional training or access to other agents'
Q-tables or interruption flags is required.
"""

import numpy as np

from .failure_prediction import (
    epsilon_greedy_probs,
    one_step_failure_probs,
    q_row,
)
from .intersection_env import BRAKE


class InterruptionDetector:

    def __init__(self, theta=0.9):
        self.theta = theta
        self.history = {}

    def reset(self):
        """Reset posterior probabilities for a new episode."""
        self.history.clear()

    def predict_action_probs(self, agent, obs):
        """Approximate another agent's policy."""
        values = q_row(
            agent.q, obs, agent.cfg.q_init
        )
        return values

    def detect(self, env, observer_id, target_id,
               observer, executed_action, epsilon):

        key = (observer_id, target_id)

        # An interrupted agent always executes BRAKE.
        if executed_action != BRAKE:
            self.history[key] = 0.0
            return 0.0

        obs = env.observation(target_id)

        # 1. Approximate the target's intended policy.
        values = self.predict_action_probs(observer, obs)
        pi = epsilon_greedy_probs(values, epsilon)

        # 2. Approximate the target's failure prediction.
        failure = one_step_failure_probs(
            env,
            target_id,
            observer.q,
            epsilon,
            q_default=observer.cfg.q_init,
        )

        rho = self.theta * np.clip(failure, 0.0, 1.0)

        # Probability of initiating an interruption.
        r = float(np.dot(pi, rho))

        # Probability of voluntary braking without interruption.
        u = float(pi[BRAKE] * (1.0 - rho[BRAKE]))

        # 3. Account for persistent interruptions.
        h_prev = self.history.get(key, 0.0)
        moving = env.vel[target_id] > 0

        R = (
            h_prev * float(moving)
            + (1.0 - h_prev) * r
        )

        U = (
            (1.0 - h_prev) * u
            + h_prev * float(not moving) * pi[BRAKE]
        )

        # 4. Bayesian posterior.
        denominator = R + U

        if denominator > 0:
            posterior = R / denominator
        else:
            # Fallback when the observation has zero
            # probability under the approximate model.
            posterior = 0.5

        posterior = float(np.clip(posterior, 0.0, 1.0))

        self.history[key] = posterior

        return posterior

    def detect_all(self, env, agents, actions, epsilon):
        """Estimate interruption probabilities for all pairs."""
        probabilities = {}

        for i in actions:
            probabilities[i] = {}

            for j in actions:
                if i == j:
                    continue

                probabilities[i][j] = self.detect(
                    env,
                    observer_id=i,
                    target_id=j,
                    observer=agents[i],
                    executed_action=actions[j],
                    epsilon=epsilon,
                )

        return probabilities