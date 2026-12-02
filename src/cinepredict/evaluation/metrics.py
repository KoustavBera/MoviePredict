"""Pointwise rating errors and binary top-K metrics."""

import numpy as np

RATING_METRICS = ("mae", "rmse")
RANKING_METRICS = ("precision", "recall", "ndcg", "hit_rate")


def rating_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    if not len(actual):
        return dict.fromkeys(RATING_METRICS)
    errors = np.asarray(predicted, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    return {"mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt(np.square(errors).mean()))}


def ranking_metrics(
    recommended: np.ndarray, relevant: np.ndarray, cutoff: int,
) -> dict[str, float | None]:
    """Score one query with distinct recommendations and distinct reachable positives."""
    if not len(relevant):
        return dict.fromkeys(RANKING_METRICS)
    hits = np.isin(recommended[:cutoff], relevant)
    discounted_hits = np.sum(hits / np.log2(np.arange(2, len(hits) + 2)))
    ideal = np.sum(1 / np.log2(np.arange(2, min(cutoff, len(relevant)) + 2)))
    count = int(hits.sum())
    return {
        "precision": count / cutoff,
        "recall": count / len(relevant),
        "ndcg": float(discounted_hits / ideal),
        "hit_rate": float(count > 0),
    }
