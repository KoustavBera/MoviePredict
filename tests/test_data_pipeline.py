import csv
import gzip
import io
import json
from itertools import combinations, product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import load_npz

from cinepredict.data.movielens import load_movielens
from cinepredict.data.profile import build_profile
from cinepredict.data.sources import RELEASES, acquire_archive
from cinepredict.data.split import PARTITIONS, load_split_config, split_events
from cinepredict.features.snapshot import fit_snapshot
from cinepredict.prepare import prepare_dataset

PERCENTAGES = {"train": 70, "validation": 10, "test": 20}
RATING_HEADER = ("userId", "movieId", "rating", "timestamp")
RATINGS = [
    (3, 4, 5, 500), (2, 2, 4, 100), (1, 1, 3, 100), (1, 3, 5, 300),
    (1, 1, 4, 200), (2, 1, 2, 200), (2, 2, 1, 400), (1, 2, 4, 500),
    (3, 1, 3, 500), (1, 1, 3, 100),
]


def _archive(directory, name, ratings=RATINGS, rating_header=RATING_HEADER):
    release = RELEASES[name]
    source = directory / release.archive_name
    movies = [(4, "Future Feature", "Future Genre"), (1, "Amélie, un film", "Sci-Fi|Drama"),
              (2, "Another film", "(no genres listed)")]
    with ZipFile(source, "w") as archive:
        for filename, header, rows in (
            (release.ratings_file, rating_header, ratings),
            (release.movies_file, ("movieId", "title", "genres"), movies),
        ):
            if release.delimiter == ",":
                stream = io.StringIO()
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows)
                payload = stream.getvalue()
            else:
                payload = "\n".join("::".join(map(str, row)) for row in rows) + "\n"
            archive.writestr(release.member(filename), payload.encode(release.encoding))
        archive.writestr(release.member(release.readme_file), "Fixture for testing only\n")
    return source


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_formats_normalize_to_the_same_data(tmp_path):
    datasets = [
        load_movielens(_archive(tmp_path, release.name), release)
        for release in RELEASES.values()
    ]
    first, second = datasets
    pd.testing.assert_frame_equal(first.events, second.events)
    pd.testing.assert_frame_equal(first.movies, second.movies)
    assert first.quality == second.quality
    assert first.quality["exact_duplicate_events_removed"] == 1
    assert first.quality["events_missing_movie_metadata"] == 1
    assert first.movies.iloc[0]["title"] == "Amélie, un film"
    assert first.movies.iloc[1]["genres"] == []
    assert first.events.loc[first.events["movie_id"] == 1, "timestamp"].tolist() == [100, 200, 200, 500]


@pytest.mark.parametrize(("name", "row", "message"), [
    ("ml-1m", (1, 1, 3.5, 100), "invalid rating for release scale"),
    ("ml-latest-small", (1, 1, 3.25, 100), "invalid rating for release scale"),
    ("ml-latest-small", (1, 1, "NaN", 100), "invalid rating for release scale"),
    ("ml-1m", (6041, 1, 3, 100), "identifier out of range"),
    ("ml-latest-small", (2**31, 1, 3, 100), "identifier out of range"),
    ("ml-latest-small", (1, 1, 3, -1), "timestamp out of range"),
    ("ml-latest-small", (1, 1, 3), "expected 4 fields"),
    ("ml-latest-small", (1, 1, 4, 100), "Conflicting ratings"),
])
def test_invalid_events_fail(tmp_path, name, row, message):
    path = _archive(tmp_path, name, [*RATINGS, row])
    with pytest.raises(ValueError, match=message):
        load_movielens(path, RELEASES[name])


def test_latest_small_preserves_half_star_and_checks_header(tmp_path):
    name = "ml-latest-small"
    path = _archive(tmp_path, name, [(1, 1, 0.5, 100)])
    assert load_movielens(path, RELEASES[name]).events.loc[0, "rating"] == 0.5
    path = _archive(tmp_path, name, rating_header=("uid", *RATING_HEADER[1:]))
    with pytest.raises(ValueError, match="expected CSV header"):
        load_movielens(path, RELEASES[name])


def test_acquisition_downloads_once_and_preserves_local_zip(tmp_path, monkeypatch):
    name = "ml-latest-small"
    monkeypatch.chdir(tmp_path)
    release = RELEASES[name]
    fixture = _archive(tmp_path, name)
    contents = fixture.read_bytes()
    cache = tmp_path / "raw"
    assert acquire_archive(release, cache) == fixture
    fixture.rename(tmp_path / "fixture.zip")
    requests = []

    def download(url, *, timeout):
        requests.append(url)
        return io.BytesIO(contents)

    monkeypatch.setattr("cinepredict.data.sources.urlopen", download)
    cached = acquire_archive(release, cache)
    assert cached == acquire_archive(release, cache)
    assert cached.read_bytes() == contents
    assert requests == [release.url]


def test_split_matches_optimal_ordered_boundaries_and_keeps_ties():
    for counts in product(range(1, 4), repeat=5):
        times = np.repeat(np.arange(len(counts)), counts)
        events = pd.DataFrame({"timestamp": times})
        boundaries = np.cumsum(counts)[:-1]
        train_end, validation_end = min(
            combinations(boundaries, 2),
            key=lambda cut: (
                abs(100 * cut[0] - 70 * len(events)) + abs(100 * cut[1] - 80 * len(events)), *cut,
            ),
        )
        parts = split_events(events, PERCENTAGES)
        assert tuple(parts) == PARTITIONS
        assert [len(part) for part in parts.values()] == [
            train_end, validation_end - train_end, len(events) - validation_end,
        ]
        assert parts["train"].timestamp.max() < parts["validation"].timestamp.min()
        assert parts["validation"].timestamp.max() < parts["test"].timestamp.min()
        pd.testing.assert_frame_equal(pd.concat(parts.values()), events)


def test_split_rejects_invalid_config_and_chronology(tmp_path):
    path = tmp_path / "splits.toml"
    path.write_text("[split]\ntrain = 70\nvalidation = 10\ntest = 19\n")
    with pytest.raises(ValueError, match="summing to 100"):
        load_split_config(path)
    with pytest.raises(ValueError, match="ordered by timestamp"):
        split_events(pd.DataFrame({"timestamp": [1, 3, 2]}), PERCENTAGES)
    with pytest.raises(ValueError, match="Three distinct"):
        split_events(pd.DataFrame({"timestamp": [1, 1, 2]}), PERCENTAGES)


def test_snapshot_and_descriptive_stats_ignore_holdout_ratings_and_cold_metadata(tmp_path):
    release = RELEASES["ml-latest-small"]
    data = load_movielens(_archive(tmp_path, release.name), release)
    parts = split_events(data.events, PERCENTAGES)
    before = fit_snapshot(parts["train"], data.movies)
    stats, _, _ = build_profile(data.events, parts, before)
    data.events.loc[data.events["timestamp"] >= 400, "rating"] = 0.5
    data.movies.loc[data.movies["movie_id"] == 4, "title"] = "Modified cold movie"
    changed_parts = split_events(data.events, PERCENTAGES)
    after = fit_snapshot(changed_parts["train"], data.movies)
    changed_stats, _, _ = build_profile(data.events, changed_parts, after)

    pd.testing.assert_frame_equal(before.users, after.users)
    pd.testing.assert_frame_equal(before.movies, after.movies)
    assert before.users["user_id"].tolist() == [1, 2]
    assert before.movies["movie_id"].tolist() == [1, 2, 3]
    assert before.movies["missing_metadata"].tolist() == [False, False, True]
    assert before.genre_columns == after.genre_columns == ["Drama", "Sci-Fi"]
    assert (before.ratings != after.ratings).nnz == 0
    assert before.ratings[0, 0] == 4.0
    assert before.ratings.nnz == before.observed.nnz == 4
    assert stats == changed_stats
    assert stats["partitions"]["test"]["rating_event_cohorts"] == {
        "known_user_known_movie": 1, "unknown_movie_only": 0,
        "unknown_user_only": 1, "both_unknown": 1,
    }
    assert stats["partitions"]["test"]["ranking_structure"]["reachable_observed_pairs"] == 2
    assert stats["partitions"]["validation"]["ranking_structure"]["observed_pairs_already_rated_in_training"] == 1


def test_end_to_end_artifacts_and_repeatability(tmp_path):
    release = "ml-latest-small"
    config = tmp_path / "config.toml"
    config.write_text("[split]\ntrain = 70\nvalidation = 10\ntest = 20\n")
    kwargs = {
        "config": config, "raw_dir": tmp_path / "raw", "processed_dir": tmp_path / "processed",
        "results_dir": tmp_path / "results", "figures_dir": tmp_path / "figures",
        "archive": _archive(tmp_path, release),
    }
    first, second = (_json(prepare_dataset(release, **kwargs)) for _ in range(2))
    assert first["status"] == second["status"] == "complete"
    assert first["run_id"] != second["run_id"]
    processed = Path(first["paths"]["processed"])
    assert _json(processed / "split_manifest.json") == _json(Path(second["paths"]["processed"]) / "split_manifest.json")
    events = set()
    for partition in PARTITIONS:
        file = processed / f"{partition}.csv.gz"
        assert file.read_bytes() == (Path(second["paths"]["processed"]) / file.name).read_bytes()
        with gzip.open(file, mode="rt") as stream:
            rows = list(csv.DictReader(stream))
        ids = {event["event_id"] for event in rows}
        assert len(ids) == len(rows)
        assert not ids.intersection(events)
        events.update(ids)
    assert len(events) == 9
    assert load_npz(processed / "train_features" / "ratings.npz").shape == (2, 3)
    assert load_npz(processed / "train_features" / "observed.npz").dtype == np.bool_
    figures = Path(first["paths"]["figures"])
    assert (figures / "dataset_profile.pdf").read_bytes().startswith(b"%PDF")
    assert (figures / "dataset_profile.png").read_bytes().startswith(b"\x89PNG")
