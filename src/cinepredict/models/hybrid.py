"""Blend fitted component scores while preserving shared fallbacks."""

import numpy as np

from .base import Recommender


class Hybrid(Recommender):
    supports_ratings = True

    def __init__(self, rating_svd, boosted, ranking_svd, content, weight, bounds):
        if not np.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("Hybrid weight must be in [0, 1]")
        self.rating_svd, self.boosted = rating_svd, boosted
        self.ranking_svd, self.content = ranking_svd, content
        self.weight, self.bounds = weight, bounds

    def fit(self, snapshot, prior, *, seed):
        """Assemble models fitted on the same snapshot by the experiment runner."""

    def _blend(self, left, right):
        original = np.asarray([left, right], dtype=np.float64)
        weights = np.asarray([1 - self.weight, self.weight])[:, None]
        available = np.isfinite(original)
        denominator = (available * weights).sum(axis=0)
        numerator = (np.where(available, original, 0) * weights).sum(axis=0)
        return np.divide(numerator, denominator, out=np.full(len(left), np.nan), where=denominator > 0)

    def predict_ratings(self, users, movies):
        if self.weight == 0:
            return self.rating_svd.predict_ratings(users, movies)
        if self.weight == 1:
            return self.boosted.predict_ratings(users, movies)
        return self._blend(self.rating_svd.predict_ratings(users, movies),
                           self.boosted.predict_ratings(users, movies))

    def score_candidates(self, user, movies):
        if self.weight == 1:
            return self.content.score_candidates(user, movies)
        collaborative = self.ranking_svd.score_candidates(user, movies)
        if self.weight == 0:
            return collaborative
        lower, upper = self.bounds
        return self._blend((collaborative - lower) / (upper - lower),
                           self.content.score_candidates(user, movies))
