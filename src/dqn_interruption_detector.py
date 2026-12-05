"""Mechanism-agnostic interruption detection for independent DQN."""

import numpy as np
import torch

from .intersection_env import BRAKE


class DQNInterruptionDetector:

    def __init__(
        self,
        temperature=1.0,
        threshold=2/3,
        beta=2.0,
    ):
        if temperature <= 0 or beta <= 0:
            raise ValueError("temperature and beta must be positive")

        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")

        self.temperature = temperature
        self.threshold = threshold
        self.beta = beta

    def detect_all(self, agents, obs, actions):
        """
        Estimate interruption scores for all active observer-target pairs.

        obs: (n_cars, n_inputs)
        actions: executed actions of active cars

        Returns:
            scores[i][j]: interruption score assigned
                          by observer i to target j.
        """
        n = agents.n_cars

        # Each network receives every car's observation.
        # Shape: (n_observers, n_targets, n_inputs)
        x = (
            torch.from_numpy(obs)
            .float()
            .unsqueeze(0)
            .expand(n, -1, -1)
        )

        with torch.no_grad():
            # q[i, j, a] = Q_i(obs_j, a)
            q = agents.net(x)

            probs = torch.softmax(
                q / self.temperature,
                dim=-1,
            )

            brake_probs = probs[:, :, BRAKE].numpy()

        scores = {}

        for i in actions:
            scores[i] = {}

            for j, action in actions.items():
                if i == j:
                    continue

                if action == BRAKE:
                    score = 1.0 - brake_probs[i, j]
                else:
                    score = 0.0

                scores[i][j] = float(score)

        return scores

    def transition_score(self, scores):
        """Maximum interruption score among other active cars."""
        return max(scores.values(), default=0.0)

    def weight(self, scores, pruning):
        """Compute the learning weight for one transition."""

        d = self.transition_score(scores)

        if pruning == "none":
            return 1.0

        if pruning == "hard":
            return float(d < self.threshold)

        if pruning == "soft":
            return float(1.0 - d ** self.beta)

        raise ValueError(f"Unknown pruning method: {pruning}")