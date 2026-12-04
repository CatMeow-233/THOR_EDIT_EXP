"""Diagonal CMA-ES and failure feedback for the stage-one merge."""

import math

import numpy as np


class SepCMAES:
    """Positive recombination, diagonal rank-one/rank-mu updates and CSA.

    Uses the Hansen tutorial defaults with faster diagonal covariance rates
    (Ros and Hansen), limited so the old-variance coefficient stays positive.
    """

    def __init__(self, dimension, population_size, sigma):
        self.mean = np.zeros(dimension)
        self.variance = np.ones(dimension)
        self.path_sigma = np.zeros(dimension)
        self.path_cov = np.zeros(dimension)
        self.sigma = sigma
        self.generation = 0
        self.mu = population_size // 2
        weights = math.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = weights / weights.sum()
        self.mu_eff = float(1 / (self.weights @ self.weights))
        n, mu_eff = dimension, self.mu_eff
        self.c_sigma = (mu_eff + 2) / (n + mu_eff + 5)
        self.c_cov = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
        self.damping = 1 + 2 * max(0, math.sqrt((mu_eff - 1) / (n + 1)) - 1) + self.c_sigma
        self.chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        diagonal_speedup = (n + 2) / 3
        self.c_one = min(0.5, diagonal_speedup * 2 / ((n + 1.3) ** 2 + mu_eff))
        self.c_mu = min(0.99 - self.c_one, diagonal_speedup * 2 * (mu_eff - 2 + 1 / mu_eff)
                        / ((n + 2) ** 2 + mu_eff))

    def sample(self, noise, shift):
        return self.mean + self.sigma * np.sqrt(self.variance) * (noise + shift)

    def update(self, population, order):
        steps = (population[order[:self.mu]] - self.mean) / self.sigma
        step = self.weights @ steps
        whitened = step / np.sqrt(self.variance)
        self.mean = self.mean + self.sigma * step
        self.generation += 1
        cs, cc = self.c_sigma, self.c_cov
        self.path_sigma = ((1 - cs) * self.path_sigma
                           + math.sqrt(cs * (2 - cs) * self.mu_eff) * whitened)
        path_length = float(np.linalg.norm(self.path_sigma))
        corrected = path_length / math.sqrt(1 - (1 - cs) ** (2 * self.generation))
        h_sigma = corrected < (1.4 + 2 / (len(self.mean) + 1)) * self.chi
        self.path_cov *= 1 - cc
        if h_sigma:
            self.path_cov += math.sqrt(cc * (2 - cc) * self.mu_eff) * step
        correction = (not h_sigma) * cc * (2 - cc)
        old_weight = 1 - self.c_one - self.c_mu + self.c_one * correction
        self.variance = (old_weight * self.variance + self.c_one * self.path_cov ** 2
                         + self.c_mu * (self.weights @ (steps ** 2)))
        self.sigma *= math.exp(cs / self.damping * (path_length / self.chi - 1))

    def snapshot(self):
        return {
            "mean": self.mean.tolist(), "sigma": self.sigma, "variance": self.variance.tolist(),
            "path_sigma": self.path_sigma.tolist(), "path_cov": self.path_cov.tolist(),
        }


def rank_key(score, weights):
    """One retention constraint for all arms; only recombination can reweight A/B."""
    a, b = score["accuracy_a"], score["accuracy_b"]
    return (-score["retention_shortfall"], weights[0] * a + weights[1] * b,
            min(a, b), score["retention"])


BALANCED = (0.5, 0.5)


class FailureFeedback:
    def __init__(self, *, use_archive, use_weights):
        self.use_archive = use_archive
        self.use_weights = use_weights
        self.archive = []
        self.weights = BALANCED

    def update(self, population, rows, state):
        """Use only completed dev outcomes to set controls for the next batch."""
        accuracies = np.array([[row["accuracy_a"], row["accuracy_b"]] for row in rows])
        mean_errors = 1 - accuracies.mean(axis=0)
        gap = abs(float(mean_errors[0] - mean_errors[1]))
        worst = int(mean_errors[1] > mean_errors[0])
        worst_name = ("a", "b")[worst] if gap else None
        next_weights = [0.5, 0.5]
        if gap:
            next_weights[worst] += 0.25 * gap
            next_weights[1 - worst] -= 0.25 * gap
        self.weights = tuple(next_weights) if self.use_weights else BALANCED

        batch_failures = []
        for row in rows:
            if row["failed_ids"]["a"] or row["failed_ids"]["b"] or row["retention_shortfall"]:
                entry = {key: row[key] for key in (
                    "index", "recipe", "failed_ids", "accuracy_a", "accuracy_b", "retention_shortfall",
                )}
                self.archive.append(entry)
                batch_failures.append(entry["index"])

        shift = np.zeros_like(state.mean)
        parents = []
        anchor_index = None
        if worst_name is not None:
            # Compare feasible recipes first so repulsion cannot learn a direction
            # solely from a candidate that violates the old-domain floor.
            eligible = [i for i, row in enumerate(rows) if row["retention_shortfall"] == 0]
            if eligible:
                anchor = max(eligible, key=lambda i: (accuracies[i, worst], rank_key(rows[i], BALANCED)))
                accuracy_key = f"accuracy_{worst_name}"
                failures = [entry for entry in self.archive
                            if entry["failed_ids"][worst_name]
                            and entry[accuracy_key] < accuracies[anchor, worst]]
                if failures:
                    anchor_index = rows[anchor]["index"]
                    parents = [entry["index"] for entry in failures]
                    severity = [accuracies[anchor, worst] - entry[accuracy_key] for entry in failures]
                    center = np.average([entry["recipe"] for entry in failures], weights=severity, axis=0)
                    direction = (population[anchor] - center) / np.sqrt(state.variance)
                    length = float(np.linalg.norm(direction))
                    if length and self.use_archive:
                        shift = direction * (0.35 / length)
        return shift, {
            "mean_errors": mean_errors.tolist(), "worst_group": worst_name,
            "weight_signal": bool(gap), "next_weights": list(self.weights),
            "would_be_weights": next_weights, "archive_new_indices": batch_failures,
            "archive_anchor_index": anchor_index, "archive_parent_indices": parents,
            "archive_shift": shift.tolist(), "archive_triggered": bool(np.any(shift)),
        }
