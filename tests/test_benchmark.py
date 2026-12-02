import numpy as np
import pandas as pd
import pytest

from cinepredict.evaluation.sparsity import matched_cases, project_cases, retention_indices, thinning_order
from cinepredict.evaluation.variability import paired_interval
from cinepredict.features.snapshot import fit_snapshot
from cinepredict.models.base import TrainingPrior
from cinepredict.models.knn import ItemKNN

COLS = ["user_id", "movie_id", "rating", "timestamp"]


def test_thinning_is_nested_sorted_and_deterministic():
    events = pd.DataFrame([(i % 3, i % 4, 3, 100 + i) for i in range(19)], columns=COLS)
    order = thinning_order(events)
    np.testing.assert_array_equal(order, thinning_order(events))
    small, medium, full = (retention_indices(order, percent) for percent in (25, 50, 100))
    assert set(small) <= set(medium) <= set(full)
    assert (len(small), len(medium), len(full)) == (4, 9, 19)
    assert np.all(np.diff(small) > 0)


def test_sparsity_scoring_uses_full_seen_mask_and_shared_canonical_catalog():
    train = pd.DataFrame([
        (1, 10, 5, 1), (1, 20, 4, 2), (2, 10, 4, 3), (2, 20, 5, 4),
        (2, 30, 5, 5), (3, 40, 3, 6),
    ], columns=COLS)
    test = pd.DataFrame([(1, 20, 5, 7), (1, 30, 5, 8), (1, 40, 5, 9), (3, 30, 5, 10)], columns=COLS)
    movies = pd.DataFrame({"movie_id": [10, 20, 30, 40], "title": ["a", "b", "c", "d"], "genres": [[]] * 4})
    smallest = train.iloc[[0, 3, 4]]
    original, thin = fit_snapshot(train, movies), fit_snapshot(smallest, movies)
    shared = matched_cases(test, original, smallest, 4.0)
    assert len(shared.queries) == 1 and shared.queries[0].user_id == 1
    np.testing.assert_array_equal(original.movies["movie_id"].to_numpy()[shared.queries[0].candidates], [30])
    run = project_cases(shared, original, thin)
    np.testing.assert_array_equal(thin.movies["movie_id"].to_numpy()[run.queries[0].relevant], [30])
    assert len(run.ratings.ratings) == 2  # Both entities occur in the smallest training set.


def test_knn_cached_and_uncached_scores_are_equal():
    train = pd.DataFrame([
        (1, 10, 5, 1), (1, 20, 4, 2), (2, 10, 4, 3), (2, 20, 3, 4),
        (2, 30, 2, 5), (3, 10, 1, 6), (3, 20, 1, 7),
    ], columns=COLS)
    metadata = pd.DataFrame({"movie_id": [10, 20, 30], "title": ["a", "b", "c"], "genres": [[]] * 3})
    snapshot = fit_snapshot(train, metadata)
    model = ItemKNN(min_overlap=2)
    model.fit(snapshot, TrainingPrior.from_snapshot(snapshot, 3.0, 10.0), seed=42)
    items = np.array([0, 1, 2])
    cached = model.score_candidates(0, items)
    model.affinity = None
    np.testing.assert_array_equal(model.score_candidates(0, items), cached)
    assert np.isfinite(cached).any()


def test_paired_bootstrap_zero_difference_and_mismatched_users():
    cluster = (np.array([1, 2]), np.array([0.4, 0.3]), None)
    result = paired_interval("ranking", cluster, cluster)
    assert result["low"] == pytest.approx(0)
    assert result["high"] == pytest.approx(0)
    assert paired_interval("ranking", cluster, (np.array([5, 6]), cluster[1], None)) is None
