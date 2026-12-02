"""Fit reusable features against one frozen training partition."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

PAIR = ["user_id", "movie_id"]


@dataclass
class TrainingSnapshot:
    users: pd.DataFrame
    movies: pd.DataFrame
    ratings: csr_matrix
    observed: csr_matrix
    genres: csr_matrix
    genre_columns: list[str]
    events: pd.DataFrame | None = None

    @cached_property
    def historical(self):
        from .historical import HistoricalFeatures

        if self.events is None:
            raise ValueError("Historical features require verified training events")
        return HistoricalFeatures.build(self)


def _entity_features(events: pd.DataFrame, entity: str, counterpart: str, unique_name: str) -> pd.DataFrame:
    return events.groupby(entity, as_index=False, sort=True).agg(**{
        "event_count": ("rating", "size"),
        unique_name: (counterpart, "nunique"),
        "mean_rating": ("rating", "mean"),
        "first_timestamp": ("timestamp", "min"),
        "last_timestamp": ("timestamp", "max"),
    })


def fit_snapshot(train: pd.DataFrame, movie_metadata: pd.DataFrame) -> TrainingSnapshot:
    """Build holdout-scoring features and CSR axes from observed training entities."""
    users = _entity_features(train, "user_id", "movie_id", "unique_movies")
    movies = _entity_features(train, "movie_id", "user_id", "unique_users")
    # Filter before joining, so neither metadata rows nor vocabulary for cold movies enter the snapshot.
    metadata = movie_metadata[movie_metadata["movie_id"].isin(movies["movie_id"])]
    movies = movies.merge(metadata, on="movie_id", how="left", sort=False, validate="one_to_one")
    movies["missing_metadata"] = movies["title"].isna()
    movies["title"] = movies["title"].where(~movies["missing_metadata"], None)
    movies["genres"] = [genres if isinstance(genres, list) else [] for genres in movies["genres"]]
    users.insert(1, "user_index", np.arange(len(users)))
    movies.insert(1, "movie_index", np.arange(len(movies)))

    # The newest observed value wins per cell. Counts and means above use all events.
    latest = train.sort_values("timestamp", kind="stable").drop_duplicates(PAIR, keep="last")
    rows = np.searchsorted(users["user_id"], latest["user_id"])
    cols = np.searchsorted(movies["movie_id"], latest["movie_id"])
    ratings = csr_matrix((latest["rating"].to_numpy(dtype=np.float32), (rows, cols)),
                         shape=(len(users), len(movies)))
    observed = csr_matrix(
        (np.ones(ratings.nnz, dtype=bool), ratings.indices.copy(), ratings.indptr.copy()),
        shape=ratings.shape,
    )

    genre_columns = sorted({genre for genres in movies["genres"] for genre in genres})
    genre_index = {genre: column for column, genre in enumerate(genre_columns)}
    genre_rows, genre_cols = [], []
    for row, genres in enumerate(movies["genres"]):
        for genre in genres:
            genre_rows.append(row)
            genre_cols.append(genre_index[genre])
    genre_matrix = csr_matrix(
        (np.ones(len(genre_rows), dtype=bool), (genre_rows, genre_cols)),
        shape=(len(movies), len(genre_columns)),
    )
    return TrainingSnapshot(users, movies, ratings, observed, genre_matrix, genre_columns, train)
