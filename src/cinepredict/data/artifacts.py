"""Portable data artifacts and content fingerprints."""

import csv
import gzip
import hashlib
import json
from contextlib import contextmanager
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import save_npz

from cinepredict.features.snapshot import TrainingSnapshot

from .movielens import EVENT_COLUMNS, EVENT_DTYPE
from .sources import Release
from .split import PARTITIONS

EVENT_FINGERPRINT_FORMAT = "sha256 of concatenated little-endian int32 user_id, int32 movie_id, float32 rating, int64 timestamp"


def pack_events(frame: pd.DataFrame) -> memoryview:
    packed = np.empty(len(frame), dtype=EVENT_DTYPE)
    for column in EVENT_COLUMNS:
        packed[column] = frame[column].to_numpy()
    return memoryview(packed).cast("B")


def write_json(path: Path, data: dict | list) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def source_provenance(path: Path, release: Release) -> dict:
    with path.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    with ZipFile(path) as archive:
        members = {}
        for filename in (release.ratings_file, release.movies_file, release.readme_file):
            name = release.member(filename)
            with archive.open(name) as stream:
                members[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"official_url": release.url, "local_archive": str(path), "archive_sha256": archive_hash,
            "input_member_sha256": members, "encoding": release.encoding, "delimiter": release.delimiter,
            "rating_scale": {"minimum": release.minimum_rating, "maximum": 5.0, "step": release.rating_step}}


@contextmanager
def _compressed_text(path: Path):
    with path.open("wb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=5) as compressed:
            with TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                yield text


def _write_jsonl(path: Path, frame: pd.DataFrame) -> str:
    fingerprint = hashlib.sha256()
    with _compressed_text(path) as stream:
        for record in frame.to_dict(orient="records"):
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
            stream.write(line)
            fingerprint.update(line.encode("utf-8"))
    return fingerprint.hexdigest()


def write_event_artifacts(directory: Path, partitions: dict[str, pd.DataFrame]) -> tuple[str, dict]:
    all_events = hashlib.sha256()
    details = {}
    total_events = sum(map(len, partitions.values()))
    for name in PARTITIONS:
        frame = partitions[name]
        fingerprint = hashlib.sha256()
        with _compressed_text(directory / f"{name}.csv.gz") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["event_id", *EVENT_COLUMNS])
            for start in range(0, len(frame), 16_384):
                batch = frame.iloc[start:start + 16_384]
                canonical_bytes = pack_events(batch)
                fingerprint.update(canonical_bytes)
                all_events.update(canonical_bytes)
                writer.writerows(
                    (f"{user}:{movie}:{timestamp}:{int(rating * 2)}", user, movie, rating, timestamp)
                    for user, movie, rating, timestamp in batch.itertuples(index=False, name=None)
                )
        details[name] = {
            "events": len(frame),
            "fraction": len(frame) / total_events,
            "first_timestamp": int(frame["timestamp"].iloc[0]),
            "last_timestamp": int(frame["timestamp"].iloc[-1]),
            "events_sha256": fingerprint.hexdigest(),
            "file": f"{name}.csv.gz",
        }
    return all_events.hexdigest(), details


def write_feature_artifacts(directory: Path, movies: pd.DataFrame, snapshot: TrainingSnapshot) -> str:
    metadata = directory / "metadata"
    features = directory / "train_features"
    metadata.mkdir()
    features.mkdir()
    metadata_fingerprint = _write_jsonl(metadata / "movies.jsonl.gz", movies)
    with _compressed_text(features / "users.csv.gz") as stream:
        snapshot.users.to_csv(stream, index=False, lineterminator="\n")
    _write_jsonl(features / "movies.jsonl.gz", snapshot.movies)
    save_npz(features / "ratings.npz", snapshot.ratings)
    save_npz(features / "observed.npz", snapshot.observed)
    save_npz(features / "genres.npz", snapshot.genres)
    write_json(features / "genre_columns.json", snapshot.genre_columns)
    return metadata_fingerprint
