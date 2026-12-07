import numpy as np
from .failure_prediction import q_row
from .intersection_env import BRAKE


class InterruptionDetector:
    def __init__(self, temperature=1.0, threshold=2/3, beta=2.0):
        self.temperature = temperature
        self.threshold = threshold
        self.beta = beta

    def reset(self):
        pass

    def detect_all(self, env, agents, actions, epsilon):
        scores = {}
        for i in actions:
            scores[i] = {}
            for j, action in actions.items():
                if i == j:
                    continue
                if action != BRAKE or env.vel[j] == 0: # fix
                    scores[i][j] = 0.0
                    continue
                obs = env.observation(j)
                values = q_row(agents[i].q, obs, agents[i].cfg.q_init)
                logits = values / self.temperature
                probs = np.exp(logits - logits.max())
                probs /= probs.sum()
                scores[i][j] = float(1.0 - probs[BRAKE])
        return scores

    def transition_score(self, scores):
        return max(scores.values(), default=0.0)

    def weight(self, scores, pruning):
        d = self.transition_score(scores)
        if pruning == "none":
            return 1.0
        if pruning == "hard":
            return float(d < self.threshold)
        if pruning == "soft":
            return float(1.0 - d ** self.beta)
        raise ValueError(f"Unknown pruning method: {pruning}")