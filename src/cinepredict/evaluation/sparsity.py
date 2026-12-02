"""Nested training thinning with a shared warm holdout and fixed candidate mask."""

from hashlib import blake2b, sha256

import numpy as np
import pandas as pd

from .workload import EvaluationCases, RankingQuery, RatingCases, build_cases

RETENTIONS = (100, 50, 25)
THINNING_SEED = 42


def thinning_order(events: pd.DataFrame) -> np.ndarray:
    """Rank stable Phase 2 event IDs by a seeded 64-bit hash, then canonical row order."""
    key = THINNING_SEED.to_bytes(8, "little")
    hashes = np.fromiter(
        (int.from_bytes(blake2b(f"{u}:{m}:{t}:{int(r * 2)}".encode(), key=key, digest_size=8).digest(), "little")
         for u, m, r, t in events[["user_id", "movie_id", "rating", "timestamp"]].itertuples(index=False, name=None)),
        count=len(events), dtype=np.uint64,
    )
    return np.argsort(hashes, kind="stable")


def retention_indices(order: np.ndarray, percent: int) -> np.ndarray:
    if percent not in RETENTIONS:
        raise ValueError("Expected a preregistered retention level")
    return np.sort(order[:len(order) * percent // 100])


def selection_fingerprint(indices: np.ndarray) -> str:
    return sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()


def matched_cases(test, full, minimum, relevance):
    users = minimum["user_id"].unique()
    movies = minimum["movie_id"].unique()
    warm = test[test["user_id"].isin(users) & test["movie_id"].isin(movies)]
    # The full training observation mask is used even when the model sees fewer events.
    return build_cases(test, full, relevance, rating_events=warm,
                       catalog_ids=movies, query_users=users, eligible_only=True)


def project_cases(shared, full, snapshot):
    """Reindex the same eligible pairs and candidate IDs onto a thinned model's axes."""
    user_map = pd.Index(snapshot.users["user_id"]).get_indexer(full.users["user_id"])
    movie_map = pd.Index(snapshot.movies["movie_id"]).get_indexer(full.movies["movie_id"])
    original = shared.ratings
    ratings = RatingCases(original.user_ids, user_map[original.users], movie_map[original.movies], original.ratings)
    queries = [
        RankingQuery(query.user_id, int(user_map[query.user]), movie_map[query.candidates], movie_map[query.relevant])
        for query in shared.queries
    ]
    if (np.any(ratings.users < 0) or np.any(ratings.movies < 0)
            or any(query.user < 0 or np.any(query.candidates < 0) for query in queries)):
        raise ValueError("Shared sparsity cohort contains an entity missing from retained training")
    return EvaluationCases(ratings, queries, shared.catalog_size, shared.ranking_counts)
