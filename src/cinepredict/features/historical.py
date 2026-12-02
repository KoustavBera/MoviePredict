"""Strict-past tree features for training and frozen-snapshot features for inference."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .snapshot import TrainingSnapshot

# A fixed schema keeps movie genres from changing the shape of earlier examples.
GENRES = ("Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary",
          "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX", "Musical", "Mystery", "Romance",
          "Sci-Fi", "Thriller", "War", "Western", "Other")
FEATURE_NAMES = ("log_user_count", "user_mean", "log_movie_count", "movie_mean", "global_mean",
                 "metadata_available", *(f"genre_{genre}" for genre in GENRES))
NEUTRAL_RATING = 3.0


def _past_statistics(events: pd.DataFrame, entity: str | None = None) -> np.ndarray:
    """Expand strictly earlier timestamp groups and align counts and sums with input rows."""
    keys = [entity, "timestamp"] if entity else ["timestamp"]
    groups = events.groupby(keys, sort=True)["rating"].agg(count="size", total="sum").reset_index()
    values = groups[["count", "total"]]
    if entity:
        cumulative = values.groupby(groups[entity], sort=False).cumsum()
        before = cumulative.groupby(groups[entity], sort=False).shift(fill_value=0)
        before.index = pd.MultiIndex.from_frame(groups[keys])
        return before.reindex(pd.MultiIndex.from_frame(events[keys])).to_numpy()
    before = values.cumsum().shift(fill_value=0)
    before.index = groups["timestamp"]
    return before.reindex(events["timestamp"]).to_numpy()


def _mean(counts, totals, fallback):
    result = np.broadcast_to(fallback, counts.shape).astype(np.float64, copy=True)
    return np.divide(totals, counts, out=result, where=counts > 0)


@dataclass
class HistoricalFeatures:
    training: np.ndarray
    user_summary: np.ndarray
    movie_summary: np.ndarray
    movie_content: np.ndarray
    global_mean: float

    @classmethod
    def build(cls, snapshot: "TrainingSnapshot") -> "HistoricalFeatures":
        events = snapshot.events
        content = np.zeros((len(snapshot.movies), 1 + len(GENRES)), dtype=np.float32)
        content[:, 0] = ~snapshot.movies["missing_metadata"].to_numpy()
        genre_columns = {name: i + 1 for i, name in enumerate(GENRES)}
        for i, genres in enumerate(snapshot.movies["genres"]):
            for genre in genres:
                name = "Children" if genre == "Children's" else genre
                content[i, genre_columns.get(name, genre_columns["Other"])] = 1

        training = np.zeros((len(events), len(FEATURE_NAMES)), dtype=np.float32)
        count, total = _past_statistics(events).T
        global_mean = _mean(count, total, NEUTRAL_RATING)
        training[:, 4] = global_mean
        for column, key in ((0, "user_id"), (2, "movie_id")):
            count, total = _past_statistics(events, key).T
            training[:, column] = np.log1p(count)
            training[:, column + 1] = _mean(count, total, global_mean)
        # Static metadata becomes a feature only after the movie has training history.
        for start in range(0, len(events), 16_384):
            part = slice(start, start + 16_384)
            known = training[part, 2] > 0
            movies = np.searchsorted(snapshot.movies["movie_id"], events["movie_id"].iloc[part])
            training[part, 5:] = content[movies] * known[:, None]

        summaries = []
        for table in (snapshot.users, snapshot.movies):
            summary = table[["event_count", "mean_rating"]].to_numpy(dtype=np.float32, copy=True)
            summary[:, 0] = np.log1p(summary[:, 0])
            summaries.append(summary)
        training.setflags(write=False)
        return cls(training, *summaries, content, float(events["rating"].mean()))

    def for_pairs(self, users: np.ndarray, movies: np.ndarray) -> np.ndarray:
        """Transform known pairs using the complete training snapshot."""
        features = np.empty((len(users), len(FEATURE_NAMES)), dtype=np.float32)
        features[:, :2] = self.user_summary[users]
        features[:, 2:4] = self.movie_summary[movies]
        features[:, 4] = self.global_mean
        features[:, 5:] = self.movie_content[movies]
        return features
