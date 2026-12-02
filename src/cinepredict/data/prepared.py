"""Verify prepared inputs and keep test loading separate from validation."""

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .artifacts import EVENT_FINGERPRINT_FORMAT, pack_events
from .movielens import EVENT_COLUMNS, EVENT_KEY, MAX_TIMESTAMP
from .sources import RELEASES, Release


@dataclass
class ValidationData:
    release: Release
    manifest: dict
    train: pd.DataFrame
    validation: pd.DataFrame
    training_metadata: pd.DataFrame


def _read_partition(directory: Path, name: str, description: dict, release: Release) -> pd.DataFrame:
    filename = f"{name}.csv.gz"
    if description["file"] != filename:
        raise ValueError(f"Unexpected filename for {name} partition")
    frame = pd.read_csv(directory / filename, usecols=EVENT_COLUMNS, dtype={
        "user_id": "int64", "movie_id": "int64", "rating": "float64", "timestamp": "int64",
    })
    if (frame.empty or len(frame) != description["events"]
            or int(frame["timestamp"].iloc[0]) != description["first_timestamp"]
            or int(frame["timestamp"].iloc[-1]) != description["last_timestamp"]):
        raise ValueError(f"{name} partition does not match its manifest counts or timestamps")
    for column, maximum in (("user_id", release.maximum_user_id), ("movie_id", release.maximum_movie_id)):
        if not frame[column].between(1, maximum).all():
            raise ValueError(f"{name} contains out-of-range {column} values")
    ratings = frame["rating"]
    if (not frame["timestamp"].between(0, MAX_TIMESTAMP).all()
            or not ratings.between(release.minimum_rating, 5).all()
            or not (ratings % release.rating_step == 0).all()):
        raise ValueError(f"{name} contains invalid timestamps or ratings")
    order = pd.MultiIndex.from_frame(frame[EVENT_KEY])
    if not order.is_monotonic_increasing or not order.is_unique:
        raise ValueError(f"{name} events must be strictly ordered by {EVENT_KEY}")
    digest = hashlib.sha256()
    for start in range(0, len(frame), 16_384):
        digest.update(pack_events(frame.iloc[start:start + 16_384]))
    if digest.hexdigest() != description["events_sha256"]:
        raise ValueError(f"{name} partition fingerprint mismatch")
    return frame


def _read_training_metadata(directory: Path, movie_ids: set[int], expected_hash: str) -> pd.DataFrame:
    digest = hashlib.sha256()
    rows = []
    with gzip.open(directory / "metadata" / "movies.jsonl.gz", "rb") as stream:
        for line in stream:
            digest.update(line)
            record = json.loads(line)
            if record["movie_id"] in movie_ids:
                rows.append(record)
    if digest.hexdigest() != expected_hash:
        raise ValueError("Movie metadata fingerprint mismatch")
    return pd.DataFrame(rows, columns=["movie_id", "title", "genres"])


def load_validation_data(directory: Path) -> ValidationData:
    manifest = json.loads((directory / "split_manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1 or manifest["event_fingerprint_format"] != EVENT_FINGERPRINT_FORMAT:
        raise ValueError("Unrecognized Phase 2 split manifest format")
    release = RELEASES[manifest["release"]]
    descriptions = manifest["partitions"]
    train = _read_partition(directory, "train", descriptions["train"], release)
    validation = _read_partition(directory, "validation", descriptions["validation"], release)
    if train["timestamp"].iloc[-1] >= validation["timestamp"].iloc[0]:
        raise ValueError("Training events must strictly precede validation events")
    metadata = _read_training_metadata(
        directory, set(train["movie_id"]), manifest["normalized_movies_jsonl_sha256"],
    )
    return ValidationData(release, manifest, train, validation, metadata)


def load_development_test(directory: Path, data: ValidationData) -> pd.DataFrame:
    """Load the Latest Small holdout for evaluation after model selection."""
    if data.release.name != "ml-latest-small":
        raise ValueError("Development holdout evaluation requires MovieLens Latest Small")
    return load_frozen_test(directory, data)


def load_frozen_test(directory: Path, data: ValidationData) -> pd.DataFrame:
    """Read and verify a held-out partition after the run has saved its selections."""
    test = _read_partition(directory, "test", data.manifest["partitions"]["test"], data.release)
    if data.validation["timestamp"].iloc[-1] >= test["timestamp"].iloc[0]:
        raise ValueError("Validation events must strictly precede test events")
    return test
