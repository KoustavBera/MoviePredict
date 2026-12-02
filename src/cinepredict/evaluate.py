"""Train and evaluate CinePredict baselines on a prepared validation partition."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import tomllib
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from .data.artifacts import write_json
from .data.prepared import load_validation_data
from .evaluation.scoring import (
    infer_ranking, infer_ratings, summarize_ranking, summarize_ratings, time_inference,
)
from .evaluation.workload import CANDIDATE_RULE, build_cases, fingerprint
from .features.snapshot import fit_snapshot
from .models.base import TrainingPrior
from .models.content import ContentCosine
from .models.knn import ItemKNN
from .models.popularity import Popularity
from .models.svd import BiasedSVD
from .utils.provenance import machine, source_fingerprint, timed

MODELS = {"M0": Popularity, "M1": ContentCosine, "M2": ItemKNN, "M3": BiasedSVD}
METRIC_FIELDS = ("model", "variant", "task", "split", "cohort", "metric", "k", "value", "users",
                 "events", "denominator", "numerator", "missing_reason")
PACKAGES = ("cinepredict", "numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl", "joblib")


@dataclass(frozen=True)
class Settings:
    seed: int
    threads: int
    rating_batch_size: int
    candidate_batch_size: int
    warmup_passes: int
    timed_passes: int
    rating_shrinkage: float
    relevance_threshold: float
    cutoffs: list[int]

    def __post_init__(self):
        for key in ("threads", "rating_batch_size", "candidate_batch_size", "timed_passes"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("seed", "warmup_passes"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if (not isinstance(self.cutoffs, list) or not self.cutoffs
                or any(type(k) is not int or k < 1 for k in self.cutoffs)
                or self.cutoffs != sorted(set(self.cutoffs))):
            raise ValueError("cutoffs must be distinct positive integers in ascending order")
        if not np.isfinite(self.rating_shrinkage) or self.rating_shrinkage < 0:
            raise ValueError("rating_shrinkage must be finite and nonnegative")
        if not np.isfinite(self.relevance_threshold) or not 0 < self.relevance_threshold <= 5:
            raise ValueError("relevance_threshold must be in (0, 5]")


def _run_model(model, snapshot, prior, cases, bounds, settings, record):
    timings = record["timings_seconds"]
    with timed(timings, "fit"):
        model.fit(snapshot, prior, seed=settings.seed)
    metrics = []
    if model.supports_ratings:
        (ratings, fallback), timings["rating_inference"] = time_inference(
            lambda: infer_ratings(model, cases.ratings, prior, bounds, settings.rating_batch_size),
            settings.warmup_passes, settings.timed_passes,
        )
        timings["rating_inference"]["events"] = len(cases.ratings.ratings)
        records, record["rating_diagnostics"] = summarize_ratings(cases.ratings, ratings, fallback)
        metrics.extend(records)
    predictions, timings["ranking_inference"] = time_inference(
        lambda: infer_ranking(model, cases, prior, max(settings.cutoffs), settings.candidate_batch_size),
        settings.warmup_passes, settings.timed_passes,
    )
    timings["ranking_inference"].update(
        queries=len(cases.queries), candidate_pairs=cases.ranking_counts["candidate_pairs"],
    )
    records, record["ranking_diagnostics"] = summarize_ranking(cases, predictions, settings.cutoffs)
    metrics.extend(records)
    return metrics


def _save_metrics(directory: Path, metrics: list[dict]) -> None:
    write_json(directory / "metrics.json", metrics)
    with (directory / "metrics.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(metrics)


def run_validation(
    prepared_directory: Path, config: Path, results_dir: Path, model_ids: list[str],
) -> Path:
    if not model_ids or len(model_ids) != len(set(model_ids)) or any(name not in MODELS for name in model_ids):
        raise ValueError("Select one or more distinct models from M0, M1, M2, M3")
    start = datetime.now(UTC)
    run_id = f"phase3-validation-{start:%Y%m%dT%H%M%S%fZ}"
    run_dir = (results_dir / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = run_dir / "manifest.json"
    timings = {}
    manifest = {
        "schema_version": 1, "run_id": run_id, "status": "running", "split": "validation",
        "started_utc": start.isoformat(), "prepared_directory": str(prepared_directory.resolve()),
        "source_code_sha256": source_fingerprint(),
        "software": {"python": platform.python_version(), **{name: version(name) for name in PACKAGES}},
        "hardware": machine(), "timings_seconds": timings, "models": {},
    }
    write_json(manifest_path, manifest)
    try:
        config_copy = run_dir / "config.toml"
        shutil.copyfile(config, config_copy)
        raw_config = tomllib.loads(config_copy.read_text(encoding="utf-8"))
        model_options = raw_config.pop("models", {})
        settings = Settings(**raw_config)
        models = {name: MODELS[name](**model_options.get(name, {})) for name in model_ids}
        manifest["configuration"] = {
            **asdict(settings), "models": {name: asdict(model) for name, model in models.items()},
        }
        with threadpool_limits(limits=settings.threads):
            manifest["threadpools"] = [
                {key: pool[key] for key in ("internal_api", "num_threads", "version")}
                for pool in threadpool_info()
            ]
            with timed(timings, "load_and_verify_data"):
                data = load_validation_data(prepared_directory)
                bounds = (data.release.minimum_rating, 5.0)
                if settings.relevance_threshold < bounds[0]:
                    raise ValueError("Relevance threshold falls outside the release rating scale")
            with timed(timings, "prepare_shared_training_features"):
                snapshot = fit_snapshot(data.train, data.training_metadata)
                prior = TrainingPrior.from_snapshot(
                    snapshot, float(data.train["rating"].mean()), settings.rating_shrinkage,
                )
            with timed(timings, "prepare_shared_evaluation_cases"):
                cases = build_cases(data.validation, snapshot, settings.relevance_threshold)
                inputs = data.manifest
                partition_hashes = {
                    name: inputs["partitions"][name]["events_sha256"] for name in ("train", "validation")
                }
                policy = {
                    "evaluation_schema_version": 1, "release": data.release.name,
                    "archive_sha256": inputs["archive_sha256"],
                    "normalized_events_sha256": inputs["normalized_events_sha256"],
                    "normalized_movies_sha256": inputs["normalized_movies_jsonl_sha256"],
                    "partition_sha256": partition_hashes,
                    "candidate_rule": CANDIDATE_RULE, "relevance_threshold": settings.relevance_threshold,
                    "cutoffs": settings.cutoffs, "rating_bounds": bounds,
                    "rating_shrinkage": settings.rating_shrinkage,
                }
                manifest.update(release=data.release.name, policy=policy,
                                evaluation_sha256=fingerprint(cases, policy),
                                training_events=len(data.train), validation_events=len(data.validation),
                                training_catalog_size=cases.catalog_size, ranking_eligibility=cases.ranking_counts)
            metrics = []
            for name, model in models.items():
                variant_settings = json.dumps({"model": name, "parameters": asdict(model), "seed": settings.seed},
                                              sort_keys=True, separators=(",", ":"))
                variant = f"{name}-{hashlib.sha256(variant_settings.encode()).hexdigest()[:12]}"
                record = {"variant": variant, "status": "running", "rating_applicable": model.supports_ratings,
                          "timings_seconds": {}}
                manifest["models"][name] = record
                write_json(manifest_path, manifest)
                try:
                    computed = _run_model(model, snapshot, prior, cases, bounds, settings, record)
                except Exception as error:
                    record.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
                else:
                    record["status"] = "complete"
                    if isinstance(model, BiasedSVD):
                        record["effective_rank"] = model.effective_rank
                    metrics.extend(dict(model=name, variant=variant, split="validation", **row) for row in computed)
                write_json(manifest_path, manifest)
        _save_metrics(run_dir, metrics)
        manifest["status"] = "complete" if all(
            record["status"] == "complete" for record in manifest["models"].values()
        ) else "failed"
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        manifest["finished_utc"] = datetime.now(UTC).isoformat()
        write_json(manifest_path, manifest)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared_directory", type=Path, help="Phase 2 directory containing split_manifest.json")
    parser.add_argument("--config", type=Path, default=Path("configs/baselines.toml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--models", dest="model_ids", nargs="+", choices=MODELS, default=list(MODELS))
    try:
        path = run_validation(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        parser.exit(1, f"CinePredict validation failed: {error}\n")
    print(path)
    if json.loads(path.read_text(encoding="utf-8"))["status"] != "complete":
        parser.exit(1, "One or more models failed. See the run manifest for details.\n")


if __name__ == "__main__":
    main()
