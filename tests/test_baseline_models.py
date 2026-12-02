import numpy as np
import pandas as pd
import pytest

from cinepredict.features.snapshot import fit_snapshot
from cinepredict.models.base import TrainingPrior
from cinepredict.models.content import ContentCosine
from cinepredict.models.knn import ItemKNN
from cinepredict.models.popularity import Popularity
from cinepredict.models.svd import BiasedSVD


@pytest.fixture
def training():
    events = pd.DataFrame([
        (1, 11, 1, 100), (1, 21, 1, 101), (2, 11, 3, 102), (2, 21, 3, 103),
        (3, 11, 5, 104), (3, 21, 5, 105), (4, 11, 5, 106), (4, 31, 1, 107),
        (5, 41, 3, 108),
    ], columns=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.DataFrame([
        (11, "Star Path (1990)", ["Sci-Fi"]), (21, "Space Journey (1991)", ["Sci-Fi"]),
        (31, "The Town (1992)", ["Drama"]),
    ], columns=["movie_id", "title", "genres"])
    snapshot = fit_snapshot(events, movies)
    return snapshot, TrainingPrior.from_snapshot(snapshot, events.rating.mean(), 2)


def test_m0_uses_training_counts_and_shrunk_item_means(training):
    snapshot, prior = training
    model = Popularity()
    model.fit(snapshot, prior, seed=42)
    np.testing.assert_array_equal(model.score_candidates(-1, np.array([0, 1, 2, 3])), [4, 3, 1, 1])
    native = model.predict_ratings(np.array([-1, 2]), np.array([0, -1]))
    assert native[0] == pytest.approx((14 + 2 * prior.global_mean) / 6)
    assert np.isnan(native[1])
    np.testing.assert_allclose(prior.fallback_ratings(np.array([0, 1, -1]), np.array([1, -1, -1])),
                               [prior.item_ratings[1], prior.user_ratings[1], prior.global_mean])


def test_m1_cosine_uses_liked_content_and_requires_a_profile(training):
    snapshot, prior = training
    model = ContentCosine(title_weight=0)
    model.fit(snapshot, prior, seed=42)
    np.testing.assert_allclose(model.score_candidates(3, np.array([1, 2, 3])), [1, 0, np.nan])
    assert np.isnan(model.score_candidates(0, np.array([1, 2]))).all()
    assert np.isnan(model.score_candidates(-1, np.array([1, 2]))).all()
    assert not model.supports_ratings


def test_m1_title_block_and_empty_metadata():
    events = pd.DataFrame([
        (1, 11, 5, 100), (2, 21, 4, 101), (2, 31, 5, 102),
    ], columns=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.DataFrame([
        (11, "Café (1990)", []), (21, "Cafe (2010)", []),
    ], columns=["movie_id", "title", "genres"])
    model = ContentCosine(genre_weight=0)
    snapshot = fit_snapshot(events, movies)
    prior = TrainingPrior.from_snapshot(snapshot, events.rating.mean(), 1)
    model.fit(snapshot, prior, seed=42)
    np.testing.assert_allclose(model.score_candidates(0, np.array([1, 2])), [1, np.nan])
    snapshot = fit_snapshot(events, movies.iloc[:0])
    model.fit(snapshot, prior, seed=42)
    assert np.isnan(model.score_candidates(0, np.array([1, 2]))).all()


def test_m2_item_residual_prediction_requires_enough_co_ratings(training):
    snapshot, prior = training
    model = ItemKNN(neighbors=1, min_overlap=3)
    model.fit(snapshot, prior, seed=42)
    # Movie 11 has mean 3.5 and movie 21 has mean 3. User 4 rated movie 11 with 5 stars.
    assert model.score_candidates(3, np.array([1]))[0] == pytest.approx(4.5)
    estimates = model.predict_ratings(np.array([3, -1, 3]), np.array([1, 1, -1]))
    np.testing.assert_allclose(estimates, [4.5, np.nan, np.nan])
    unsupported = ItemKNN(min_overlap=4)
    unsupported.fit(snapshot, prior, seed=42)
    assert np.isnan(unsupported.score_candidates(3, np.array([1]))[0])
    assert np.isnan(model.score_candidates(4, np.array([3]))[0])  # Skip the target itself.


def test_m3_full_rank_reconstructs_observed_cells_and_uses_shared_scoring(training):
    snapshot, prior = training
    model = BiasedSVD(rank=50)
    model.fit(snapshot, prior, seed=42)
    known = snapshot.ratings.tocoo()
    np.testing.assert_allclose(model.predict_ratings(known.row, known.col), known.data, atol=1e-8)
    items = np.arange(model.effective_rank)
    np.testing.assert_allclose(model.score_candidates(0, items),
                               model.predict_ratings(np.zeros(len(items), dtype=int), items))
    assert model.effective_rank == min(snapshot.ratings.shape)
    assert np.isnan(model.score_candidates(-1, items)).all()
    assert np.isnan(model.predict_ratings(np.array([-1, 0]), np.array([1, -1]))).all()
