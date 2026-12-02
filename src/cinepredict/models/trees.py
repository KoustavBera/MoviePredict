"""Random Forest and XGBoost using the same historical features."""

from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .base import Recommender


class HistoricalRegressor(Recommender):
    supports_ratings = True

    @abstractmethod
    def estimator(self, seed: int):
        """Construct a CPU estimator for the common feature table."""

    def fit(self, snapshot, prior, *, seed):
        self.features = snapshot.historical
        self.regressor = self.estimator(seed)
        self.regressor.fit(self.features.training, snapshot.events["rating"].to_numpy())

    def predict_ratings(self, users, movies):
        scores = np.full(len(users), np.nan)
        known = (users >= 0) & (movies >= 0)
        if known.any():
            scores[known] = self.regressor.predict(self.features.for_pairs(users[known], movies[known]))
        return scores

    def score_candidates(self, user, movies):
        return self.predict_ratings(np.full(len(movies), user), movies)


@dataclass
class Forest(HistoricalRegressor):
    n_estimators: int = 24
    max_depth: int = 8
    min_samples_leaf: int = 12
    max_features: float = 0.7

    def estimator(self, seed):
        return RandomForestRegressor(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf, max_features=self.max_features,
            random_state=seed, n_jobs=1,
        )


@dataclass
class BoostedTrees(HistoricalRegressor):
    n_estimators: int = 80
    max_depth: int = 4
    learning_rate: float = 0.08
    min_child_weight: float = 8.0

    def estimator(self, seed):
        try:
            from xgboost import XGBRegressor
        except ImportError as error:
            raise ImportError("Install requirements/xgboost.txt to run M5") from error
        return XGBRegressor(
            objective="reg:squarederror", tree_method="hist", device="cpu", n_jobs=1,
            n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight, random_state=seed,
        )
