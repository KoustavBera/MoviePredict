"""Locate official MovieLens archives and download missing releases."""

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


@dataclass(frozen=True)
class Release:
    name: str
    ratings_file: str
    movies_file: str
    readme_file: str
    encoding: str
    delimiter: str
    minimum_rating: float
    rating_step: float
    maximum_user_id: int = 2**31 - 1
    maximum_movie_id: int = 2**31 - 1

    @property
    def archive_name(self) -> str:
        return f"{self.name}.zip"

    @property
    def url(self) -> str:
        return f"https://files.grouplens.org/datasets/movielens/{self.archive_name}"

    def member(self, filename: str) -> str:
        return f"{self.name}/{filename}"


RELEASES = {
    "ml-latest-small": Release(
        "ml-latest-small", "ratings.csv", "movies.csv", "README.txt", "utf-8", ",", 0.5, 0.5
    ),
    "ml-1m": Release(
        "ml-1m", "ratings.dat", "movies.dat", "README", "iso-8859-1", "::", 1.0, 1.0,
        maximum_user_id=6040, maximum_movie_id=3952,
    ),
}


def acquire_archive(release: Release, raw_dir: Path, archive_path: Path | None = None) -> Path:
    """Prefer supplied and cached inputs over a new download."""
    if archive_path is not None:
        if not archive_path.is_file():
            raise FileNotFoundError(archive_path)
        return archive_path.resolve()

    destination = raw_dir / release.archive_name
    for candidate in (destination, Path(release.archive_name)):
        if candidate.is_file():
            return candidate.resolve()

    raw_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".movielens-", dir=raw_dir) as work:
        temporary = Path(work) / release.archive_name
        with urlopen(release.url, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        with ZipFile(temporary) as downloaded:
            for filename in (release.ratings_file, release.movies_file, release.readme_file):
                downloaded.getinfo(release.member(filename))
            corrupt_member = downloaded.testzip()
            if corrupt_member is not None:
                raise ValueError(f"Downloaded ZIP has a corrupt member: {corrupt_member}")
        try:
            os.link(temporary, destination)
        except FileExistsError:
            pass  # A concurrent download already published a complete archive.
    return destination.resolve()
