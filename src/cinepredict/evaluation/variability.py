"""Paired user-cluster bootstrap for hybrid endpoint differences."""

import numpy as np

from .metrics import ranking_metrics

BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 42


def rating_contributions(cases, predictions):
    users, axis, count = np.unique(cases.user_ids, return_inverse=True, return_counts=True)
    squared_errors = np.bincount(axis, weights=(predictions - cases.ratings) ** 2)
    return users, squared_errors, count


def ranking_contributions(cases, predictions):
    eligible = [(q.user_id, ranking_metrics(p.movies, q.relevant, 10)["ndcg"])
                for q, p in zip(cases.queries, predictions, strict=True) if len(q.relevant)]
    return np.asarray([u for u, _ in eligible]), np.asarray([value for _, value in eligible]), None


def paired_interval(task, left, right):
    users, a, count = left
    other_users, b, other_count = right
    if not np.array_equal(users, other_users) or not np.array_equal(count, other_count) or not len(users):
        return None
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = generator.integers(0, len(users), size=len(users))
        if task == "rating":
            n = count[sample].sum()
            draws.append(np.sqrt(a[sample].sum() / n) - np.sqrt(b[sample].sum() / n))
        else:
            draws.append((a[sample] - b[sample]).mean())
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"low": float(low), "high": float(high), "resamples": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED, "user_clusters": len(users)}
