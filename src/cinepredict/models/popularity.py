"""Global item popularity and shrunk item-mean rating prediction."""

from dataclasses import dataclass

import numpy as np

from .base import Recommender


@dataclass
class Popularity(Recommender):
    supports_ratings = True

    def fit(self, snapshot, prior, *, seed):
        self.prior = prior

    def predict_ratings(self, users, movies):
        known = movies >= 0
        result = np.full(len(movies), np.nan)
        result[known] = self.prior.item_ratings[movies[known]]
        return result

    def score_candidates(self, user, movies):
        return self.prior.item_counts[movies].astype(np.float64)
