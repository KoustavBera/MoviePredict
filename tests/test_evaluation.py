import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cinepredict.data.artifacts import EVENT_FINGERPRINT_FORMAT, write_event_artifacts, write_feature_artifacts
from cinepredict.data.prepared import load_validation_data
from cinepredict.evaluate import METRIC_FIELDS, run_validation
from cinepredict.evaluation.metrics import ranking_metrics, rating_metrics
from cinepredict.evaluation.scoring import (
    RankedItems, infer_ranking, infer_ratings, summarize_ranking, summarize_ratings,
)
from cinepredict.evaluation.workload import EvaluationCases, RankingQuery, RatingCases, build_cases
from cinepredict.features.snapshot import fit_snapshot
from cinepredict.models.base import TrainingPrior


def _events(rows):
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"]).sort_values(
        ["timestamp", "user_id", "movie_id"], ignore_index=True,
    )


def _metadata():
    return pd.DataFrame([
        (100, "Red", ["Drama"]), (200, "Blue", ["Sci-Fi"]), (300, "Green", ["Drama"]),
        (400, "Black", ["Sci-Fi"]), (999, "Gold", ["Future metadata"]),
    ], columns=["movie_id", "title", "genres"])


@pytest.fixture
def example():
    train = _events([
        (10, 200, 5, 100), (10, 400, 4, 101), (20, 100, 3, 102), (20, 300, 2, 103),
        (40, 100, 2, 104), (40, 200, 2, 104), (40, 300, 2, 104), (40, 400, 2, 104),
    ])
    validation = _events([
        (10, 200, 5, 200), (10, 300, 3, 201), (10, 300, 4.5, 202), (10, 999, 5, 203),
        (20, 400, 3, 204), (30, 100, 5, 205), (30, 999, 3, 206), (40, 100, 4, 207),
    ])
    snapshot = fit_snapshot(train, _metadata())
    return train, validation, snapshot


def test_metrics_match_hand_calculations_and_empty_cases():
    assert rating_metrics(np.array([1, 5]), np.array([2, 3])) == pytest.approx(
        {"mae": 1.5, "rmse": np.sqrt(2.5)}
    )
    rank = ranking_metrics(np.array([8, 2]), np.array([2, 3]), 3)
    assert rank == pytest.approx({
        "precision": 1 / 3, "recall": 1 / 2,
        "ndcg": (1 / np.log2(3)) / (1 + 1 / np.log2(3)), "hit_rate": 1,
    })
    assert rating_metrics(np.array([]), np.array([])) == {"mae": None, "rmse": None}
    assert ranking_metrics(np.array([1]), np.array([]), 1)["ndcg"] is None
    assert ranking_metrics(np.array([]), np.array([1]), 1)["hit_rate"] == 0


def test_shared_candidates_and_positive_exclusions(example):
    _, validation, snapshot = example
    cases = build_cases(validation, snapshot, 4.0)
    first, second, cold, empty = cases.queries
    np.testing.assert_array_equal(first.candidates, [0, 2])
    np.testing.assert_array_equal(first.relevant, [2])
    assert not len(second.relevant)
    np.testing.assert_array_equal(cold.candidates, [0, 1, 2, 3])
    assert not len(empty.candidates)
    assert cases.ranking_counts == {
        "holdout_users": 4, "candidate_bearing_users": 3, "eligible_users": 2, "candidate_pairs": 8,
        "reachable_positive_pairs": 2, "positive_pairs_outside_training_catalog": 1,
        "positive_pairs_already_seen_in_training": 2, "positive_pairs": 5,
    }


def test_ranking_prioritizes_native_scores_then_popularity_and_canonical_ties():
    class Mixed:
        def score_candidates(self, user, movies):
            values = np.array([0.0, np.nan, 0.0, np.inf]) if user >= 0 else np.full(4, np.nan)
            return values[movies]

    items = np.arange(4)
    cases = EvaluationCases(None, [RankingQuery(10, 0, items, items[:1]), RankingQuery(30, -1, items, items[:1])],
                            4, {})
    prior = TrainingPrior(3.0, np.array([1, 80, 10, 10]), np.ones(4), np.ones(1))
    known, unknown = infer_ranking(Mixed(), cases, prior, cutoff=4, batch_size=2)
    np.testing.assert_array_equal(known.movies, [0, 2, 1, 3])
    np.testing.assert_array_equal(unknown.movies, [1, 2, 3, 0])
    assert (known.fallback_candidates, unknown.fallback_candidates) == (2, 4)


def test_ranking_coverage_includes_ineligible_queries_and_logs_empty_cases(example):
    _, validation, snapshot = example
    cases = build_cases(validation, snapshot, 4.0)
    results = [RankedItems(np.array(ranked, dtype=int), 0) for ranked in ([2, 0], [3, 1], [0, 2], [])]
    rows, diagnostics = summarize_ranking(cases, results, (1, 3))
    coverage = next(row for row in rows if row["metric"] == "catalog_coverage" and row["k"] == 1)
    precision = next(row for row in rows if row["metric"] == "precision" and row["k"] == 3
                     and row["cohort"] == "all")
    assert (coverage["value"], coverage["numerator"], coverage["denominator"], coverage["users"]) == (
        0.75, 3, 4, 3,
    )
    assert precision["value"] == pytest.approx(1 / 3)
    assert diagnostics["all"]["underfilled_queries_by_cutoff"] == {"1": 1, "3": 4}
    empty = EvaluationCases(None, [], 0, {})
    rows, _ = summarize_ranking(empty, [], (1,))
    assert all(row["value"] is None and row["missing_reason"] for row in rows)


def test_rating_fallback_clips_native_predictions_and_reports_cohorts():
    class Stub:
        def predict_ratings(self, users, movies):
            return np.where((users == 0) & (movies == 0), 6.0, np.inf)

    cases = RatingCases(np.array([1, 1, 2, 2]), np.array([0, 0, -1, -1]),
                        np.array([0, -1, 0, -1]), np.array([5, 2, 4, 3]))
    prior = TrainingPrior(3.0, np.array([1]), np.array([4.0]), np.array([2.0]))
    predicted, used_fallback = infer_ratings(Stub(), cases, prior, (0.5, 5.0), 2)
    np.testing.assert_array_equal(predicted, cases.ratings)
    rows, diagnostics = summarize_ratings(cases, predicted, used_fallback)
    assert all(row["value"] == 0.0 for row in rows)
    assert diagnostics["all"]["fallback_predictions"] == 3
    assert diagnostics["unknown_movie_only"]["fallback_predictions"] == 1
    assert diagnostics["unknown_user_only"]["users"] == 1


def _prepared(directory, train, validation, snapshot, *, keep_test=False):
    directory.mkdir()
    partitions = {"train": train, "validation": validation, "test": _events([(40, 999, 5, 300)])}
    events, details = write_event_artifacts(directory, partitions)
    movies = write_feature_artifacts(directory, _metadata(), snapshot)
    manifest = {
        "schema_version": 1, "release": "ml-latest-small", "archive_sha256": "fixture",
        "normalized_events_sha256": events, "normalized_movies_jsonl_sha256": movies,
        "event_fingerprint_format": EVENT_FINGERPRINT_FORMAT, "partitions": details,
    }
    (directory / "split_manifest.json").write_text(json.dumps(manifest))
    if not keep_test:
        (directory / "test.csv.gz").write_bytes(b"Test data is outside the validation workload")
    return directory


def test_validation_runner_loads_only_training_and_validation_and_is_comparable(tmp_path, example):
    prepared = _prepared(tmp_path / "prepared", *example)
    assert set(load_validation_data(prepared).training_metadata.movie_id) == {100, 200, 300, 400}
    config = Path(__file__).resolve().parents[1] / "configs" / "baselines.toml"
    all_models = run_validation(prepared, config, tmp_path / "runs", ["M0", "M1", "M2", "M3"])
    baseline = run_validation(prepared, config, tmp_path / "runs", ["M0"])
    full, single = (json.loads(path.read_text()) for path in (all_models, baseline))
    assert full["status"] == single["status"] == "complete"
    assert full["evaluation_sha256"] == single["evaluation_sha256"]
    assert full["policy"]["partition_sha256"].keys() == {"train", "validation"}
    rows = json.loads(all_models.with_name("metrics.json").read_text())
    assert {row["split"] for row in rows} == {"validation"}
    expected_tasks = {
        "M0": {"rating", "ranking"}, "M1": {"ranking"}, "M2": {"rating", "ranking"},
        "M3": {"rating", "ranking"},
    }
    for model, tasks in expected_tasks.items():
        assert {row["task"] for row in rows if row["model"] == model} == tasks
    assert [row for row in rows if row["model"] == "M0"] == json.loads(
        baseline.with_name("metrics.json").read_text()
    )
    assert len(full["models"]["M3"]["timings_seconds"]["ranking_inference"]["samples_seconds"]) == 3
    with all_models.with_name("metrics.csv").open(newline="") as stream:
        assert tuple(next(csv.reader(stream))) == METRIC_FIELDS


def test_prepared_loader_rejects_validation_file_modified_after_preparation(tmp_path, example):
    prepared = _prepared(tmp_path / "prepared", *example)
    path = prepared / "validation.csv.gz"
    with gzip.open(path, "rt") as stream:
        content = stream.read()
    with gzip.open(path, "wt") as stream:
        stream.write(content.replace(",5.0,200", ",4.0,200", 1))
    with pytest.raises(ValueError, match="validation partition fingerprint mismatch"):
        load_validation_data(prepared)


def test_phase4_runner_saves_trials_selected_metrics_and_neural_curves(tmp_path, example):
    pytest.importorskip("torch")
    pytest.importorskip("xgboost")
    prepared = _prepared(tmp_path / "prepared", *example)
    config = Path(__file__).resolve().parents[1] / "configs" / "phase4.toml"
    models = [f"M{index}" for index in range(8)]
    path = run_validation(prepared, config, tmp_path / "runs", models)
    manifest = json.loads(path.read_text())
    assert manifest["status"] == "complete"
    assert set(manifest["models"]) == set(models)
    assert manifest["torch_threads"] == 1
    assert len(manifest["tree_features"]["names"]) == 26
    assert manifest["tree_features"]["training_rows"] == len(example[0])

    trials = json.loads(path.with_name("tuning.json").read_text())
    metrics = json.loads(path.with_name("metrics.json").read_text())
    measured = json.loads(path.with_name("trial_metrics.json").read_text())
    curves = json.loads(path.with_name("learning_curves.json").read_text())
    assert [len(trials[name]) for name in ("M4", "M5", "M6", "M7")] == [2, 2, 2, 5]
    assert [point["epoch"] for point in curves if point["trial"] == 1] == [1, 2, 3, 4]
    assert [point["epoch"] for point in curves if point["trial"] == 2] == [1, 2, 3, 4, 5, 6]
    assert path.with_name("learning_curves.png").read_bytes().startswith(b"\x89PNG")
    for name in models:
        results = manifest["models"][name]["selections"]
        assert set(results) == ({"ranking"} if name == "M1" else {"rating", "ranking"})
        for task, selected in results.items():
            assert {row["variant"] for row in metrics if row["task"] == task and row["model"] == name} == {
                selected["variant"],
            }

    def scores(variant, task):
        return {(row["cohort"], row["metric"], row["k"]): row["value"] for row in measured
                if row["variant"] == variant and row["task"] == task}

    for endpoint in (trials["M7"][0], trials["M7"][-1]):
        params = endpoint["parameters"]
        for task in ("rating", "ranking"):
            pure = params["components"][task][int(params["weight"])]
            assert scores(endpoint["variant"], task) == scores(pure, task)


def test_formal_runner_archives_selection_before_holdout(tmp_path, example, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("xgboost")
    from cinepredict.benchmark import run_benchmark
    from cinepredict.data.prepared import load_frozen_test

    prepared = _prepared(tmp_path / "prepared", *example, keep_test=True)
    # This fixture contains a test rating but no reachable ranking positive.
    configs = Path(__file__).resolve().parents[1] / "configs"
    models = [f"M{index}" for index in range(8)]
    selection = run_validation(prepared, configs / "phase4.toml", tmp_path / "validation", models)
    results = tmp_path / "benchmark"

    def verify_gate(directory, data):
        evidence = json.loads(next(results.glob("*/frozen.json")).read_text())
        assert evidence["selection_manifest"] == str(selection)
        assert set(evidence["selections"]) == set(models)
        return load_frozen_test(directory, data)

    monkeypatch.setattr("cinepredict.benchmark.load_frozen_test", verify_gate)
    path = run_benchmark(prepared, selection, configs / "benchmark.toml", results, "main")
    manifest = json.loads(path.read_text())
    assert manifest["status"] == "complete"
    rows = json.loads(path.with_name("metrics.json").read_text())
    assert {item["split"] for item in rows} == {"test"}
    assert {item["model"] for item in rows} == set(models)
    assert all(item["value"] is None for item in rows if item["metric"] == "ndcg")


def test_development_holdout_opens_after_selection_is_saved(tmp_path, example, monkeypatch):
    from cinepredict.data.prepared import load_development_test

    prepared = _prepared(tmp_path / "prepared", *example, keep_test=True)
    config = Path(__file__).resolve().parents[1] / "configs" / "baselines.toml"
    results = tmp_path / "runs"

    def check_frozen(directory, data):
        manifest_path = next(results.glob("*/manifest.json"))
        manifest = json.loads(manifest_path.read_text())
        assert manifest["development_test"]["validation_selection_frozen_utc"]
        assert manifest["models"]["M0"]["selections"]["rating"]["metric"] == "rmse"
        assert manifest_path.with_name("metrics.json").is_file()
        return load_development_test(directory, data)

    monkeypatch.setattr("cinepredict.evaluate.load_development_test", check_frozen)
    path = run_validation(prepared, config, results, ["M0"], development_test=True)
    manifest = json.loads(path.read_text())
    test = manifest["development_test"]
    metrics = json.loads(path.with_name("test_metrics.json").read_text())
    assert manifest["status"] == test["status"] == "complete"
    assert set(test["policy"]["partition_sha256"]) == {"train", "test"}
    assert test["evaluation_sha256"] != manifest["evaluation_sha256"]
    assert {row["split"] for row in metrics} == {"test"}
    assert {row["variant"] for row in metrics} == {manifest["models"]["M0"]["variant"]}
