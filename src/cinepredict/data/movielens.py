"""Read both MovieLens formats into the same validated event schema."""

import csv
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .sources import Release

EVENT_DTYPE = np.dtype([
    ("user_id", "<i4"), ("movie_id", "<i4"), ("rating", "<f4"), ("timestamp", "<i8"),
])
EVENT_COLUMNS = list(EVENT_DTYPE.names)
EVENT_KEY = ["timestamp", "user_id", "movie_id"]
MAX_TIMESTAMP = pd.Timestamp.max.value // 1_000_000_000


@dataclass
class MovieLensData:
    events: pd.DataFrame
    movies: pd.DataFrame
    quality: dict[str, int]


def _records(archive: ZipFile, release: Release, filename: str, header: tuple[str, ...]):
    member = release.member(filename)
    with archive.open(member) as raw, TextIOWrapper(raw, encoding=release.encoding, newline="") as stream:
        first_record = 1
        if release.delimiter == ",":
            rows = csv.reader(stream, strict=True)
            if next(rows, None) != list(header):
                raise ValueError(f"{member}: expected CSV header {header}")
            first_record = 2
        else:
            rows = (line.rstrip("\r\n").split(release.delimiter) for line in stream)
        for row_number, fields in enumerate(rows, first_record):
            if len(fields) != len(header):
                raise ValueError(f"{member}, record {row_number}: expected {len(header)} fields")
            yield row_number, fields


def _rating_rows(archive: ZipFile, release: Release):
    header = ("userId", "movieId", "rating", "timestamp")
    for record, (user, movie, score, seconds) in _records(archive, release, release.ratings_file, header):
        try:
            user_id, movie_id, timestamp = int(user), int(movie), int(seconds)
            rating = float(score)
            if not (1 <= user_id <= release.maximum_user_id and 1 <= movie_id <= release.maximum_movie_id):
                raise ValueError("identifier out of range")
            if not (0 <= timestamp <= MAX_TIMESTAMP):
                raise ValueError("UTC timestamp out of range")
            if not (release.minimum_rating <= rating <= 5 and rating % release.rating_step == 0):
                raise ValueError("invalid rating for release scale")
        except ValueError as error:
            raise ValueError(f"{release.ratings_file}, record {record}: {error}") from error
        yield user_id, movie_id, rating, timestamp


def _movies(archive: ZipFile, release: Release) -> pd.DataFrame:
    entries = []
    ids = set()
    for record, (raw_id, title, genres) in _records(archive, release, release.movies_file, ("movieId", "title", "genres")):
        try:
            movie_id = int(raw_id)
            if not 1 <= movie_id <= release.maximum_movie_id or not title.strip():
                raise ValueError("invalid identifier or empty title")
            if movie_id in ids:
                raise ValueError(f"duplicate movie ID {movie_id}")
        except ValueError as error:
            raise ValueError(f"{release.movies_file}, record {record}: {error}") from error
        ids.add(movie_id)
        genre_list = sorted({genre for genre in genres.split("|") if genre and genre != "(no genres listed)"})
        entries.append((movie_id, title, genre_list))
    return pd.DataFrame(entries, columns=["movie_id", "title", "genres"]).sort_values(
        "movie_id", ignore_index=True
    )


def load_movielens(archive_path: Path, release: Release) -> MovieLensData:
    with ZipFile(archive_path) as archive:
        movies = _movies(archive, release)
        records = np.fromiter(_rating_rows(archive, release), dtype=EVENT_DTYPE)
    events = pd.DataFrame.from_records(records)
    del records
    source_count = len(events)
    events.drop_duplicates(inplace=True)
    conflicts = events.duplicated(EVENT_KEY, keep=False)
    if conflicts.any():
        key = events.loc[conflicts, EVENT_KEY].iloc[0].to_dict()
        raise ValueError(f"Conflicting ratings at the same timestamp for {key}")
    events.sort_values(EVENT_KEY, ignore_index=True, inplace=True)
    missing_metadata = ~events["movie_id"].isin(movies["movie_id"])
    return MovieLensData(events, movies, {
        "source_events": source_count,
        "normalized_events": len(events),
        "exact_duplicate_events_removed": source_count - len(events),
        "movie_metadata_rows": len(movies),
        "metadata_rows_without_genres": sum(not genres for genres in movies["genres"]),
        "events_missing_movie_metadata": int(missing_metadata.sum()),
        "rated_movies_missing_metadata": int(events.loc[missing_metadata, "movie_id"].nunique()),
    })
