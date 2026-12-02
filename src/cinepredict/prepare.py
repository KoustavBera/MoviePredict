"""Prepare one official MovieLens release and record the run."""

import argparse
import csv
import platform
import shutil
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile

from .data.artifacts import (
    EVENT_FINGERPRINT_FORMAT,
    source_provenance,
    write_event_artifacts,
    write_feature_artifacts,
    write_json,
)
from .data.movielens import EVENT_KEY, load_movielens
from .data.plots import plot_profile
from .data.profile import build_profile
from .data.sources import RELEASES, acquire_archive
from .data.split import SPLIT_RULE, load_split_config, split_events
from .features.snapshot import fit_snapshot
from .utils.provenance import machine, source_fingerprint, timed


def prepare_dataset(
    release_name: str, *, config: Path, raw_dir: Path, processed_dir: Path,
    results_dir: Path, figures_dir: Path, archive: Path | None = None,
) -> Path:
    release = RELEASES[release_name]
    start = datetime.now(UTC)
    run_id = f"phase2-{release.name}-{start:%Y%m%dT%H%M%S%fZ}"
    run_dir = (results_dir / run_id).resolve()
    data_dir = (processed_dir / release.name / run_id).resolve()
    figure_dir = (figures_dir / release.name / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = run_dir / "manifest.json"
    timings: dict[str, float] = {}
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "release": release_name,
        "status": "running",
        "started_utc": start.isoformat(),
        "source_code_sha256": source_fingerprint(),
        "software": {"python": platform.python_version(), **{
            name: version(name) for name in ("numpy", "pandas", "scipy", "matplotlib")
        }},
        "hardware": machine(),
        "random_seeds": {},
        "timings_seconds": timings,
        "paths": {"processed": str(data_dir), "figures": str(figure_dir), "results": str(run_dir)},
    }
    write_json(manifest_path, manifest)
    try:
        config_copy = run_dir / "data_config.toml"
        shutil.copyfile(config, config_copy)
        percentages = load_split_config(config_copy)
        with timed(timings, "acquire_and_hash_archive"):
            source = acquire_archive(release, raw_dir, archive)
            manifest["source"] = source_provenance(source, release)
        with timed(timings, "normalize"):
            data = load_movielens(source, release)
            manifest["data_quality"] = data.quality
        with timed(timings, "split"):
            partitions = split_events(data.events, percentages)
        with timed(timings, "fit_training_features"):
            snapshot = fit_snapshot(partitions["train"], data.movies)
        with timed(timings, "write_processed_artifacts"):
            data_dir.mkdir(parents=True, exist_ok=False)
            events_hash, details = write_event_artifacts(data_dir, partitions)
            movies_hash = write_feature_artifacts(data_dir, data.movies, snapshot)
            split_manifest = {
                "schema_version": 1,
                "release": release_name,
                "archive_sha256": manifest["source"]["archive_sha256"],
                "target_percentages": percentages,
                "boundary_rule": SPLIT_RULE,
                "timestamp_unit": "UTC epoch seconds",
                "event_order": EVENT_KEY,
                "event_id_format": "user_id:movie_id:timestamp:rating_times_two",
                "event_fingerprint_format": EVENT_FINGERPRINT_FORMAT,
                "normalized_events_sha256": events_hash,
                "normalized_movies_jsonl_sha256": movies_hash,
                "partitions": details,
            }
            write_json(data_dir / "split_manifest.json", split_manifest)
            write_json(run_dir / "split_manifest.json", split_manifest)
            manifest["preprocessing"] = {
                "exact_duplicate_events": "collapse",
                "conflicting_same_timestamp_ratings": "reject",
                "missing_movie_metadata": "retain event and flag affected training movies",
                "train_features_scope": "frozen training snapshot for holdout scoring",
                "matrix_cell_rating": "latest training rating for each user-movie pair",
                "matrix_axis_order": "ascending canonical IDs from training",
            }
        with timed(timings, "summarize_and_plot"):
            stats, daily, activity = build_profile(data.events, partitions, snapshot)
            write_json(run_dir / "dataset_statistics.json", {"release": release_name, **stats})
            daily.to_csv(run_dir / "daily_chronology.csv", index=False)
            activity.to_csv(run_dir / "training_activity.csv", index=False)
            figure_dir.mkdir(parents=True, exist_ok=False)
            plot_profile(figure_dir, release, stats, daily, activity)
        manifest["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        manifest["finished_utc"] = datetime.now(UTC).isoformat()
        write_json(manifest_path, manifest)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_name", choices=RELEASES)
    parser.add_argument("--config", type=Path, default=Path("configs/data.toml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--archive", type=Path, help="Use this local official ZIP archive.")
    try:
        manifest_path = prepare_dataset(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError, BadZipFile, csv.Error) as error:
        parser.exit(1, f"CinePredict preparation failed: {error}\n")
    print(manifest_path)


if __name__ == "__main__":
    main()
