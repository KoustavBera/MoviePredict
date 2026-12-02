"""Construct shared, label-isolated rating and ranking workloads."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd

from cinepredict.features.snapshot import TrainingSnapshot

RATING_COHORTS = (
    "known_user_known_movie", "unknown_movie_only", "unknown_user_only", "both_unknown",
)
RANKING_COHORTS = ("all", "known_user", "unknown_user")
CANDIDATE_RULE = "training_catalog_excluding_users_training_items"


@dataclass(frozen=True)
class RatingCases:
    user_ids: np.ndarray
    users: np.ndarray
    movies: np.ndarray
    ratings: np.ndarray


@dataclass(frozen=True)
class RankingQuery:
    user_id: int
    user: int
    candidates: np.ndarray
    relevant: np.ndarray


@dataclass(frozen=True)
class EvaluationCases:
    ratings: RatingCases
    queries: list[RankingQuery]
    catalog_size: int
    ranking_counts: dict


def build_cases(
    holdout: pd.DataFrame, snapshot: TrainingSnapshot, relevance: float, *,
    rating_events: pd.DataFrame | None = None, catalog_ids=None, query_users=None, eligible_only=False,
) -> EvaluationCases:
    users = pd.Index(snapshot.users["user_id"])
    movies = pd.Index(snapshot.movies["movie_id"])
    catalog = np.arange(len(movies), dtype=np.int32)
    if catalog_ids is not None:
        catalog = catalog[movies.isin(catalog_ids)]
    if rating_events is None:
        rating_events = holdout
    rating_cases = RatingCases(
        rating_events["user_id"].to_numpy(), users.get_indexer(rating_events["user_id"]),
        movies.get_indexer(rating_events["movie_id"]), rating_events["rating"].to_numpy(),
    )
    if query_users is not None:
        holdout = holdout[holdout["user_id"].isin(query_users)]
    in_evaluation_catalog = np.zeros(len(movies), dtype=bool)
    in_evaluation_catalog[catalog] = True
    queries = []
    outside_catalog = already_seen = 0
    for user_id, group in holdout.groupby("user_id", sort=True):
        user = int(users.get_indexer([user_id])[0])
        candidates = catalog
        if user >= 0:
            start, stop = snapshot.observed.indptr[user:user + 2]
            seen = snapshot.observed.indices[start:stop]
            available = in_evaluation_catalog.copy()
            available[seen] = False
            candidates = np.flatnonzero(available).astype(np.int32)
        positives = group.loc[group["rating"] >= relevance, "movie_id"].unique()
        positives = movies.get_indexer(positives)
        in_catalog = positives >= 0
        in_catalog[in_catalog] = in_evaluation_catalog[positives[in_catalog]]
        outside_catalog += int((~in_catalog).sum())
        known_positives = positives[in_catalog]
        relevant = np.intersect1d(known_positives, candidates, assume_unique=True)
        already_seen += len(known_positives) - len(relevant)
        if not eligible_only or len(relevant):
            queries.append(RankingQuery(int(user_id), user, candidates, relevant))

    counts = {
        "holdout_users": len(queries),
        "candidate_bearing_users": sum(bool(len(query.candidates)) for query in queries),
        "eligible_users": sum(bool(len(query.relevant)) for query in queries),
        "candidate_pairs": sum(len(query.candidates) for query in queries),
        "reachable_positive_pairs": sum(len(query.relevant) for query in queries),
        "positive_pairs_outside_training_catalog": outside_catalog,
        "positive_pairs_already_seen_in_training": already_seen,
    }
    counts["positive_pairs"] = counts["reachable_positive_pairs"] + outside_catalog + already_seen
    return EvaluationCases(rating_cases, queries, len(catalog), counts)


def fingerprint(cases: EvaluationCases, policy: dict) -> str:
    """Hash the policy, split identifiers, and actual candidate and relevance sets."""
    digest = hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode())
    for query in cases.queries:
        digest.update(np.asarray(
            [query.user_id, len(query.candidates), len(query.relevant)], dtype="<i8",
        ).tobytes())
        digest.update(query.candidates.astype("<i4", copy=False).tobytes())
        digest.update(query.relevant.astype("<i4", copy=False).tobytes())
    return digest.hexdigest()
