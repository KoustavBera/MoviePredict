"""Shared training and scoring contracts for recommendation models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from cinepredict.features.snapshot import TrainingSnapshot


@dataclass(frozen=True)
class TrainingPrior:
    global_mean: float
    item_counts: np.ndarray
    item_ratings: np.ndarray
    user_ratings: np.ndarray

    @classmethod
    def from_snapshot(
        cls, snapshot: TrainingSnapshot, global_mean: float, shrinkage: float,
    ) -> "TrainingPrior":
        def shrink(table) -> np.ndarray:
            counts = table["event_count"].to_numpy()
            means = table["mean_rating"].to_numpy()
            return (counts * means + shrinkage * global_mean) / (counts + shrinkage)

        return cls(global_mean, snapshot.movies["event_count"].to_numpy(),
                   shrink(snapshot.movies), shrink(snapshot.users))

    def fallback_ratings(self, users: np.ndarray, movies: np.ndarray) -> np.ndarray:
        known_movie = movies >= 0
        user_only = ~known_movie & (users >= 0)
        result = np.full(len(users), self.global_mean)
        result[known_movie] = self.item_ratings[movies[known_movie]]
        result[user_only] = self.user_ratings[users[user_only]]
        return result


class Recommender(ABC):
    """Fit on training only. Use snapshot indices, with -1 denoting unknown entities."""

    supports_ratings = False

    @abstractmethod
    def fit(self, snapshot: TrainingSnapshot, prior: TrainingPrior, *, seed: int) -> None:
        """Fit the model using the frozen snapshot and shared training statistics."""

    def predict_ratings(self, users: np.ndarray, movies: np.ndarray) -> np.ndarray:
        """Return aligned rating scores or NaN for unsupported pairs."""
        raise NotImplementedError("This model does not offer rating predictions")

    @abstractmethod
    def score_candidates(self, user: int, movies: np.ndarray) -> np.ndarray:
        """Score a block of known movie indices or return NaN for unsupported candidates."""
