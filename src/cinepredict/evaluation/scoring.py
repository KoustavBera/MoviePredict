"""Apply identical inference rules and summarize only the applicable metrics."""

from dataclasses import dataclass
from statistics import median
from time import perf_counter

import numpy as np

from cinepredict.models.base import Recommender, TrainingPrior

from .metrics import RANKING_METRICS, ranking_metrics, rating_metrics
from .workload import EvaluationCases, RANKING_COHORTS, RATING_COHORTS, RatingCases


@dataclass(frozen=True)
class RankedItems:
    movies: np.ndarray
    fallback_candidates: int


def _aligned_scores(scores: np.ndarray, count: int) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (count,):
        raise ValueError(f"Model returned score shape {values.shape}; expected ({count},)")
    return values


def infer_ratings(
    model: Recommender, cases: RatingCases, prior: TrainingPrior,
    bounds: tuple[float, float], batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    predicted = np.empty(len(cases.users))
    used_fallback = np.empty(len(cases.users), dtype=bool)
    for start in range(0, len(predicted), batch_size):
        batch = slice(start, start + batch_size)
        users, movies = cases.users[batch], cases.movies[batch]
        native = _aligned_scores(model.predict_ratings(users, movies), len(users))
        missing = ~np.isfinite(native)
        used_fallback[batch] = missing
        values = predicted[batch]
        values[:] = native
        values[missing] = prior.fallback_ratings(users[missing], movies[missing])
        np.clip(values, *bounds, out=values)
    return predicted, used_fallback


def infer_ranking(
    model: Recommender, cases: EvaluationCases, prior: TrainingPrior, cutoff: int, batch_size: int,
) -> list[RankedItems]:
    results = []
    for query in cases.queries:
        candidates = query.candidates
        native = np.empty(len(candidates))
        for start in range(0, len(candidates), batch_size):
            batch = slice(start, start + batch_size)
            movies = candidates[batch]
            native[batch] = _aligned_scores(model.score_candidates(query.user, movies), len(movies))
        missing = ~np.isfinite(native)
        scores = np.where(missing, prior.item_counts[candidates], native)
        # Snapshot indices ascend with canonical movie ID. Every finite score precedes fallback scores.
        order = np.lexsort((candidates, -scores, missing))
        results.append(RankedItems(candidates[order[:cutoff]], int(missing.sum())))
    return results


def summarize_ratings(
    cases: RatingCases, predictions: np.ndarray, used_fallback: np.ndarray,
) -> tuple[list[dict], dict]:
    cohort_codes = 2 * (cases.users < 0).astype(np.int8) + (cases.movies < 0)
    records, diagnostics = [], {}
    for code, cohort in enumerate(("all", *RATING_COHORTS), start=-1):
        selected = np.ones(len(cases.users), dtype=bool) if code == -1 else cohort_codes == code
        events = int(selected.sum())
        users = len(np.unique(cases.user_ids[selected]))
        fallback = int(used_fallback[selected].sum())
        diagnostics[cohort] = {"events": events, "users": users, "native_predictions": events - fallback,
                               "fallback_predictions": fallback, "fallback_rate": fallback / events if events else None}
        for name, value in rating_metrics(cases.ratings[selected], predictions[selected]).items():
            records.append(_record("rating", cohort, name, value, users, events, events,
                                   "no rating events" if value is None else None))
    return records, diagnostics


def summarize_ranking(
    cases: EvaluationCases, predictions: list[RankedItems], cutoffs: tuple[int, ...],
) -> tuple[list[dict], dict]:
    records, diagnostics = [], {}
    for cohort in RANKING_COHORTS:
        pairs = [(query, result) for query, result in zip(cases.queries, predictions, strict=True)
                 if cohort == "all" or ((query.user >= 0) == (cohort == "known_user"))]
        candidate_bearing = [(query, result) for query, result in pairs if len(query.candidates)]
        eligible = [(query, result) for query, result in pairs if len(query.relevant)]
        candidates = sum(len(query.candidates) for query, _ in pairs)
        full_fallback = sum(result.fallback_candidates == len(query.candidates)
                            for query, result in candidate_bearing)
        partial_fallback = sum(0 < result.fallback_candidates < len(query.candidates)
                               for query, result in candidate_bearing)
        fallback = sum(result.fallback_candidates for _, result in pairs)
        diagnostics[cohort] = {
            "queries": len(pairs), "candidate_bearing_queries": len(candidate_bearing),
            "eligible_queries": len(eligible), "scored_candidates": candidates,
            "native_candidates": candidates - fallback, "fallback_candidates": fallback,
            "fallback_candidate_rate": fallback / candidates if candidates else None,
            "full_fallback_queries": full_fallback, "partial_fallback_queries": partial_fallback,
            "underfilled_queries_by_cutoff": {
                str(k): sum(len(result.movies) < k for _, result in pairs) for k in cutoffs
            },
        }
        for cutoff in cutoffs:
            per_user = [ranking_metrics(result.movies, query.relevant, cutoff) for query, result in eligible]
            for metric in RANKING_METRICS:
                value = float(np.mean([row[metric] for row in per_user])) if per_user else None
                records.append(_record("ranking", cohort, metric, value, len(eligible), None, len(eligible),
                                       "no users with reachable positives" if value is None else None, cutoff))

            if cohort == "all":
                recommended = {int(movie) for _, result in candidate_bearing for movie in result.movies[:cutoff]}
                available = bool(candidate_bearing and cases.catalog_size)
                value = len(recommended) / cases.catalog_size if available else None
                records.append(_record("ranking", cohort, "catalog_coverage", value, len(candidate_bearing),
                                       None, cases.catalog_size, "no catalog or candidate-bearing queries"
                                       if value is None else None, cutoff, numerator=len(recommended)))
    return records, diagnostics


def _record(task, cohort, metric, value, users, events, denominator, reason, cutoff=None, numerator=None):
    return dict(task=task, cohort=cohort, metric=metric, k=cutoff, value=value, users=users,
                events=events, denominator=denominator, numerator=numerator, missing_reason=reason)


def time_inference(predict, warmup_passes: int, timed_passes: int):
    """Time full inference calls with metric aggregation outside the timing window."""
    for _ in range(warmup_passes):
        predict()
    samples = []
    for _ in range(timed_passes):
        start = perf_counter()
        result = predict()
        samples.append(perf_counter() - start)
    return result, {"samples_seconds": samples, "median_seconds": median(samples)}
