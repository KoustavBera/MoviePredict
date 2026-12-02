from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cinepredict.evaluation.tuning import Trial, update_winners
from cinepredict.features.historical import FEATURE_NAMES
from cinepredict.features.snapshot import fit_snapshot
from cinepredict.models.base import TrainingPrior
from cinepredict.models.hybrid import Hybrid
from cinepredict.models.neural import NeuralCF
from cinepredict.models.trees import BoostedTrees, Forest


def _training():
    events = pd.DataFrame([
        (1, 10, 1., 100), (1, 20, 5., 100), (2, 10, 3., 100),
        (1, 10, 4., 200), (2, 20, 2., 200), (3, 30, 5., 200),
        (3, 30, 3., 300), (2, 10, 4., 300),
    ], columns=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.DataFrame([
        (10, "First", ["Drama"]), (20, "Second", ["Action"]), (30, "Third", ["Comedy"]),
    ], columns=["movie_id", "title", "genres"])
    return events, movies


def test_historical_features_exclude_targets_ties_and_future_interactions():
    events, movies = _training()
    features = fit_snapshot(events, movies).historical.training
    np.testing.assert_array_equal(features[:3, :6], [[0, 3, 0, 3, 3, 0]] * 3)
    np.testing.assert_allclose(features[3, :6], [np.log1p(2), 3, np.log1p(2), 2, 3, 1])
    first_observation, next_observation = 5, 6
    genre = FEATURE_NAMES.index("genre_Comedy")
    assert features[first_observation, genre] == 0
    assert features[next_observation, genre] == 1

    # Change the targets and same-second neighbors, and introduce a new movie later.
    edited = events.copy()
    edited.loc[edited.timestamp >= 200, "rating"] = 0.5
    edited.loc[len(edited)] = [3, 90, 5, 400]
    movies.loc[len(movies)] = [90, "Future", ["Other"]]
    perturbed = fit_snapshot(edited, movies).historical.training
    np.testing.assert_array_equal(features[:6], perturbed[:6])
    assert not np.array_equal(features[6], perturbed[6])
    assert not features.flags.writeable


def test_historical_inference_uses_complete_training_state():
    events, movies = _training()
    fitted = fit_snapshot(events, movies).historical
    values = fitted.for_pairs(np.array([2]), np.array([2]))
    np.testing.assert_allclose(values[0, :6],
                               [np.log1p(2), 4, np.log1p(2), 4, events["rating"].mean(), 1])


def test_tree_models_share_training_features_and_reject_unseen_indices():
    pytest.importorskip("xgboost")
    events, movies = _training()
    snapshot = fit_snapshot(events, movies)
    prior = TrainingPrior.from_snapshot(snapshot, events["rating"].mean(), 10)
    forest, boosted = Forest(n_estimators=2, min_samples_leaf=1), BoostedTrees(n_estimators=2, min_child_weight=1)
    for model in (forest, boosted):
        model.fit(snapshot, prior, seed=42)
        estimates = model.predict_ratings(np.array([0, -1, 0]), np.array([0, 0, -1]))
        assert np.isfinite(estimates[0]) and np.isnan(estimates[1:]).all()
        assert np.isnan(model.score_candidates(-1, np.array([0]))).all()
        np.testing.assert_allclose(model.score_candidates(0, np.array([0])), estimates[:1])
    assert forest.features is boosted.features is snapshot.historical


def test_neural_cf_checkpoints_are_deterministic_and_cold_ids_are_unsupported():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        events, movies = _training()
        snapshot = fit_snapshot(events, movies)
        prior = TrainingPrior.from_snapshot(snapshot, events["rating"].mean(), 10)
        first, repeated = NeuralCF(epochs=2, batch_size=4), NeuralCF(epochs=2, batch_size=4)
        for model in (first, repeated):
            model.fit(snapshot, prior, seed=42)
        users, items = np.array([0, -1, 0]), np.array([0, 0, -1])
        ending = first.predict_ratings(users, items)
        np.testing.assert_array_equal(ending, repeated.predict_ratings(users, items))
        assert np.isfinite(ending[0]) and np.isnan(ending[1:]).all()
        assert [point["epoch"] for point in first.training_curve] == [1, 2]
        assert all(np.isfinite(point["training_mse"]) for point in first.training_curve)
        first.select_epoch(1)
        assert first.predict_ratings(users, items)[0] != ending[0]
        first.select_epoch(2)
        np.testing.assert_array_equal(first.predict_ratings(users, items), ending)
    finally:
        torch.set_num_threads(previous)


def test_hybrid_blends_available_scores_and_pure_weights_preserve_components():
    def stub(scores):
        return SimpleNamespace(predict_ratings=lambda *_: scores, score_candidates=lambda *_: scores)

    a = np.array([3., 4., np.nan])
    b = np.array([5., np.nan, np.nan])
    c = np.array([1., 2., np.nan])
    d = np.array([0.5, np.nan, np.nan])
    indices = np.arange(3)
    middle = Hybrid(stub(a), stub(b), stub(c), stub(d), 0.5, (1, 5))
    np.testing.assert_array_equal(middle.predict_ratings(indices, indices), [4., 4., np.nan])
    np.testing.assert_array_equal(middle.score_candidates(0, indices), [0.25, 0.25, np.nan])
    for weight, ratings, scores in ((0, a, c), (1, b, d)):
        point = Hybrid(stub(a), stub(b), stub(c), stub(d), weight, (1, 5))
        np.testing.assert_array_equal(point.predict_ratings(indices, indices), ratings)
        np.testing.assert_array_equal(point.score_candidates(0, indices), scores)


def test_tuning_uses_independent_objectives_and_breaks_ties_by_trial_order():
    def trial(rmse, ndcg):
        return Trial(SimpleNamespace(supports_ratings=True), {}, [
            {"task": "rating", "cohort": "all", "metric": "rmse", "k": None, "value": rmse},
            {"task": "ranking", "cohort": "all", "metric": "ndcg", "k": 10, "value": ndcg},
        ])

    winner = {}
    rating, ranking = trial(0.8, 0.2), trial(0.9, 0.3)
    for candidate in (rating, ranking, trial(0.8, 0.3)):
        update_winners(winner, candidate)
    assert winner["rating"] is rating and winner["ranking"] is ranking
