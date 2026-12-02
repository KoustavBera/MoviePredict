"""Descriptive statistics and label-free holdout diagnostics."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from cinepredict.features.snapshot import PAIR, TrainingSnapshot

from .split import PARTITIONS


def _period_statistics(frame: pd.DataFrame) -> dict:
    users = int(frame["user_id"].nunique())
    movies = int(frame["movie_id"].nunique())
    pairs = int((~frame.duplicated(PAIR)).sum())
    first, last = (int(frame["timestamp"].iloc[endpoint]) for endpoint in (0, -1))
    density = pairs / (users * movies)
    return {
        "events": len(frame), "users": users, "rated_movies": movies,
        "unique_user_movie_pairs": pairs, "additional_events_for_existing_pairs": len(frame) - pairs,
        "matrix_density": density, "matrix_sparsity": 1 - density,
        "timestamp_groups": int(frame["timestamp"].nunique()),
        "first_timestamp": first, "last_timestamp": last,
        "first_utc": datetime.fromtimestamp(first, UTC).isoformat(),
        "last_utc": datetime.fromtimestamp(last, UTC).isoformat(),
    }


def _holdout_diagnostics(interactions: pd.DataFrame, snapshot: TrainingSnapshot) -> dict:
    user_index = pd.Index(snapshot.users["user_id"])
    movie_index = pd.Index(snapshot.movies["movie_id"])
    users = user_index.get_indexer(interactions["user_id"])
    movies = movie_index.get_indexer(interactions["movie_id"])
    codes = (users == -1).astype(np.uint8) * 2 + (movies == -1)
    cohorts = np.bincount(codes, minlength=4)

    pairs = interactions.drop_duplicates(PAIR)
    pair_users = user_index.get_indexer(pairs["user_id"])
    pair_movies = movie_index.get_indexer(pairs["movie_id"])
    in_catalog = pair_movies >= 0
    known = (pair_users >= 0) & in_catalog
    seen = np.zeros(len(pairs), dtype=bool)
    if known.any():
        seen[known] = np.asarray(snapshot.observed[pair_users[known], pair_movies[known]]).ravel()
    reachable = in_catalog & ~seen

    query_users = np.unique(users[users >= 0])
    new_users = interactions.loc[users < 0, "user_id"].nunique()
    candidate_counts = len(movie_index) - np.diff(snapshot.observed.indptr)[query_users]
    return {
        "rating_event_cohorts": dict(zip(
            ("known_user_known_movie", "unknown_movie_only", "unknown_user_only", "both_unknown"),
            map(int, cohorts),
        )),
        "ranking_structure": {
            "query_users": len(query_users) + int(new_users),
            "users_with_nonempty_candidates": int(np.count_nonzero(candidate_counts)) + int(new_users),
            "candidate_user_movie_pairs": int(candidate_counts.sum()) + int(new_users) * len(movie_index),
            "observed_pairs_in_holdout": len(pairs),
            "observed_pairs_outside_training_catalog": int((~in_catalog).sum()),
            "observed_pairs_already_rated_in_training": int(seen.sum()),
            "reachable_observed_pairs": int(reachable.sum()),
            "users_with_reachable_observed_pairs": int(pairs.loc[reachable, "user_id"].nunique()),
        },
    }


def build_profile(
    events: pd.DataFrame, partitions: dict[str, pd.DataFrame], snapshot: TrainingSnapshot
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    stats = {"dataset": _period_statistics(events), "partitions": {}}
    daily = []
    for name in PARTITIONS:
        frame = partitions[name]
        period = _period_statistics(frame)
        period["fraction"] = len(frame) / len(events)
        if name != "train":
            period.update(_holdout_diagnostics(frame[PAIR], snapshot))
        stats["partitions"][name] = period
        utc_days = frame["timestamp"] // 86400
        counts = frame.groupby(utc_days, sort=True)["timestamp"].agg(
            last_timestamp="max", event_count="size"
        ).reset_index(drop=True)
        counts.insert(0, "partition", name)
        daily.append(counts)

    train = partitions["train"]
    rating_counts = train["rating"].value_counts().sort_index()
    stats["training_ratings"] = {
        "events": len(train),
        "mean": float(train["rating"].to_numpy().mean(dtype=np.float64)),
        "distribution": [
            {"rating": float(rating), "events": int(count), "fraction": int(count) / len(train)}
            for rating, count in rating_counts.items()
        ],
    }
    stats["training_matrices"] = {
        "interaction_shape": list(snapshot.ratings.shape),
        "interaction_nonzero": int(snapshot.ratings.nnz),
        "genre_shape": list(snapshot.genres.shape),
        "genre_nonzero": int(snapshot.genres.nnz),
        "training_movies_missing_metadata": int(snapshot.movies["missing_metadata"].sum()),
    }
    activity = []
    for name, features in (("user", snapshot.users), ("movie", snapshot.movies)):
        counts = features["event_count"].value_counts().sort_index().rename("entities").reset_index()
        counts.insert(0, "entity", name)
        activity.append(counts)
    return stats, pd.concat(daily, ignore_index=True), pd.concat(activity, ignore_index=True)
