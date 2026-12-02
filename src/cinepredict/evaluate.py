"""Train, tune, and evaluate CinePredict models on a prepared validation partition."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import tomllib
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from importlib import import_module
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from .data.artifacts import write_json
from .data.prepared import load_development_test, load_validation_data
from .evaluation.learning_curves import evaluate_epochs, save_curves
from .evaluation.resources import trial_limits
from .evaluation.scoring import (
    infer_ranking, infer_ratings, summarize_ranking, summarize_ratings, time_inference,
)
from .evaluation.workload import CANDIDATE_RULE, build_cases, fingerprint
from .evaluation.tuning import Trial, selected_record, update_winners
from .features.historical import FEATURE_NAMES
from .features.snapshot import fit_snapshot
from .models.base import TrainingPrior
from .models.content import ContentCosine
from .models.hybrid import Hybrid
from .models.knn import ItemKNN
from .models.neural import NeuralCF
from .models.popularity import Popularity
from .models.svd import BiasedSVD
from .models.trees import BoostedTrees, Forest
from .utils.provenance import machine, source_fingerprint, timed

MODELS = {"M0": Popularity, "M1": ContentCosine, "M2": ItemKNN, "M3": BiasedSVD,
          "M4": Forest, "M5": BoostedTrees, "M6": NeuralCF, "M7": Hybrid}
BASELINES = ("M0", "M1", "M2", "M3")
HYBRID_COMPONENTS = {"M1", "M3", "M5"}
MAX_TRIALS = 12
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
    trial_seconds: int | None = None
    peak_rss_mib: int | None = None

    def __post_init__(self):
        for key in ("trial_seconds", "peak_rss_mib"):
            value = getattr(self, key)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{key} must be a positive integer when specified")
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
    tasks = ("rating", "ranking") if model.supports_ratings else ("ranking",)
    return _measure_fitted(model, tasks, prior, cases, bounds, settings, record)


def _measure_fitted(model, tasks, prior, cases, bounds, settings, record, endpoints=None):
    timings = record["timings_seconds"]
    metrics = []
    if "rating" in tasks:
        (ratings, fallback), timings["rating_inference"] = time_inference(
            lambda: infer_ratings(model, cases.ratings, prior, bounds, settings.rating_batch_size),
            settings.warmup_passes, settings.timed_passes,
        )
        timings["rating_inference"]["events"] = len(cases.ratings.ratings)
        records, record["rating_diagnostics"] = summarize_ratings(cases.ratings, ratings, fallback)
        metrics.extend(records)
        if endpoints is not None:
            from .evaluation.variability import rating_contributions
            endpoints["rating"] = rating_contributions(cases.ratings, ratings)
    if "ranking" in tasks:
        predictions, timings["ranking_inference"] = time_inference(
            lambda: infer_ranking(model, cases, prior, max(settings.cutoffs), settings.candidate_batch_size),
            settings.warmup_passes, settings.timed_passes,
        )
        timings["ranking_inference"].update(
            queries=len(cases.queries), candidate_pairs=cases.ranking_counts["candidate_pairs"],
        )
        records, record["ranking_diagnostics"] = summarize_ranking(cases, predictions, settings.cutoffs)
        metrics.extend(records)
        if endpoints is not None:
            from .evaluation.variability import ranking_contributions
            endpoints["ranking"] = ranking_contributions(cases, predictions)
    return metrics


def _save_metrics(directory: Path, metrics: list[dict], stem: str = "metrics") -> None:
    write_json(directory / f"{stem}.json", metrics)
    with (directory / f"{stem}.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(metrics)


@contextmanager
def _limit_threads(threads, torch):
    previous = torch.get_num_threads() if torch is not None else None
    try:
        with threadpool_limits(limits=threads):
            if torch is not None:
                torch.set_num_threads(threads)
            yield
    finally:
        if torch is not None:
            torch.set_num_threads(previous)


def _trial_plan(execution, defaults, trials, settings):
    plans = {}
    for name in execution:
        base = defaults.get(name, {})
        variants = trials.get(name, [base])
        if name == "M7":
            if name in trials or set(base) - {"weights"}:
                raise ValueError("Set hybrid search values with models.M7.weights")
            weights = base.get("weights", [0.0, 0.25, 0.5, 0.75, 1.0])
            variants = [{"weight": weight} for weight in weights]
            if len(set(weights)) != len(weights) or any(not np.isfinite(w) or not 0 <= w <= 1 for w in weights):
                raise ValueError("Hybrid weights must be distinct finite values in [0, 1]")
        else:
            variants = [asdict(MODELS[name](**(base | overrides))) for overrides in variants]
        if not 1 <= len(variants) <= MAX_TRIALS:
            raise ValueError(f"{name} requires 1 to {MAX_TRIALS} trials")
        if len(variants) > 1 and 10 not in settings.cutoffs:
            raise ValueError("Validation tuning requires cutoff 10 for NDCG@10")
        plans[name] = variants
    return plans


def _run_trials(name, plans, snapshot, prior, cases, bounds, settings, components, curves):
    winners, diagnostics, all_metrics = {}, [], []
    for number, parameters in enumerate(plans[name], 1):
        if name == "M7":
            svd, boost, content = (components[model] for model in ("M3", "M5", "M1"))
            model = Hybrid(svd["rating"].model, boost["rating"].model, svd["ranking"].model,
                           content["ranking"].model, parameters["weight"], bounds)
            parameters = {**parameters, "components": {
                "rating": [svd["rating"].record["variant"], boost["rating"].record["variant"]],
                "ranking": [svd["ranking"].record["variant"], content["ranking"].record["variant"]],
            }}
        else:
            model = MODELS[name](**parameters)
        variant_settings = json.dumps({"model": name, "parameters": parameters, "seed": settings.seed},
                                      sort_keys=True, separators=(",", ":"))
        variant = f"{name}-{hashlib.sha256(variant_settings.encode()).hexdigest()[:12]}"
        record = {"trial": number, "variant": variant, "parameters": parameters, "status": "running",
                  "rating_applicable": model.supports_ratings, "timings_seconds": {}}
        diagnostics.append(record)
        try:
            with trial_limits(settings.trial_seconds, settings.peak_rss_mib, record):
                metrics = _run_model(model, snapshot, prior, cases, bounds, settings, record)
            if isinstance(model, NeuralCF):
                with timed(record["timings_seconds"], "validation_learning_curve"):
                    curves.extend(evaluate_epochs(model, cases.ratings, prior, bounds,
                                                  settings.rating_batch_size, number, variant))
            if isinstance(model, BiasedSVD):
                record["effective_rank"] = model.effective_rank
            if name == "M7":
                record["component_fit_seconds"] = {
                    task: {entry.record["variant"]: entry.record["timings_seconds"]["fit"] for entry in entries}
                    for task, entries in {
                        "rating": (svd["rating"], boost["rating"]),
                        "ranking": (svd["ranking"], content["ranking"]),
                    }.items()
                }
            record["status"] = "complete"
            metrics = [dict(model=name, variant=variant, split="validation", **row) for row in metrics]
            all_metrics.extend(metrics)
            update_winners(winners, Trial(model, record, metrics))
        except Exception as error:
            record.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
    return winners, diagnostics, all_metrics


def _test_selected(directory, data, snapshot, prior, bounds, settings, final_models, policy, record):
    with timed(record["timings_seconds"], "load_and_verify_data"):
        test = load_development_test(directory, data)
    with timed(record["timings_seconds"], "prepare_shared_evaluation_cases"):
        cases = build_cases(test, snapshot, settings.relevance_threshold)
        policy = {**policy, "partition_sha256": {
            name: data.manifest["partitions"][name]["events_sha256"] for name in ("train", "test")
        }}
        record.update(policy=policy, evaluation_sha256=fingerprint(cases, policy), events=len(test),
                      ranking_eligibility=cases.ranking_counts)
    metrics = []
    for name, winners in final_models.items():
        model_record = {"timings_seconds": {}, "variants": {}}
        record["models"][name] = model_record
        for task, trial in winners.items():
            variant = trial.record["variant"]
            model_record["variants"][task] = variant
            measured = _measure_fitted(trial.model, (task,), prior, cases, bounds, settings, model_record)
            metrics.extend(dict(model=name, variant=variant, split="test", **row) for row in measured)
    record["status"] = "complete"
    return metrics


def run_validation(
    prepared_directory: Path, config: Path, results_dir: Path, model_ids: list[str], development_test: bool = False,
) -> Path:
    if not model_ids or len(model_ids) != len(set(model_ids)) or any(name not in MODELS for name in model_ids):
        raise ValueError("Select one or more distinct models from M0 through M7")
    planned_ids = set(model_ids) | (HYBRID_COMPONENTS if "M7" in model_ids else set())
    execution = [model for model in MODELS if model in planned_ids]
    phase = 4 if any(model not in BASELINES for model in execution) else 3
    start = datetime.now(UTC)
    run_id = f"phase{phase}-validation-{start:%Y%m%dT%H%M%S%fZ}"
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
        "requested_models": model_ids, "execution_models": execution,
    }
    write_json(manifest_path, manifest)
    try:
        config_copy = run_dir / "config.toml"
        shutil.copyfile(config, config_copy)
        raw_config = tomllib.loads(config_copy.read_text(encoding="utf-8"))
        model_options = raw_config.pop("models", {})
        trial_options = raw_config.pop("trials", {})
        settings = Settings(**raw_config)
        plans = _trial_plan(execution, model_options, trial_options, settings)
        manifest["configuration"] = {
            **asdict(settings), "trials": plans,
        }
        if all(len(trials) == 1 for trials in plans.values()):
            manifest["configuration"]["models"] = {name: trials[0] for name, trials in plans.items()}
        backends = {}
        for name, library, requirements in (("M5", "xgboost", "xgboost"), ("M6", "torch", "torch")):
            if name in plans:
                try:
                    backends[library] = import_module(library)
                except ImportError as error:
                    raise ImportError(f"Install requirements/{requirements}.txt to run {name}") from error
                manifest["software"][library] = backends[library].__version__
        with _limit_threads(settings.threads, backends.get("torch")):
            if "torch" in backends:
                manifest["torch_threads"] = backends["torch"].get_num_threads()
            manifest["threadpools"] = [
                {key: pool[key] for key in ("internal_api", "num_threads", "version")}
                for pool in threadpool_info()
            ]
            with timed(timings, "load_and_verify_data"):
                data = load_validation_data(prepared_directory)
                bounds = (data.release.minimum_rating, 5.0)
                if settings.relevance_threshold < bounds[0]:
                    raise ValueError("Relevance threshold falls outside the release rating scale")
                if development_test and data.release.name != "ml-latest-small":
                    raise ValueError("Development holdout evaluation requires MovieLens Latest Small")
            with timed(timings, "prepare_shared_training_features"):
                snapshot = fit_snapshot(data.train, data.training_metadata)
                prior = TrainingPrior.from_snapshot(
                    snapshot, float(data.train["rating"].mean()), settings.rating_shrinkage,
                )
            if "M4" in plans or "M5" in plans:
                with timed(timings, "prepare_strict_past_tree_features"):
                    historical = snapshot.historical
                    manifest["tree_features"] = {"names": list(FEATURE_NAMES),
                                                 "training_rows": len(historical.training)}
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
            metrics, trial_metrics, curves = [], [], []
            tuning, components, final_models = {}, {}, {}
            for name in execution:
                if name == "M7" and not HYBRID_COMPONENTS <= components.keys():
                    manifest["models"][name] = {"status": "failed", "error": {
                        "message": "One or more hybrid components failed",
                    }}
                    continue
                with timed(timings, f"validation_search_{name}"):
                    winners, records, observed = _run_trials(
                        name, plans, snapshot, prior, cases, bounds, settings, components, curves,
                    )
                tuning[name] = records
                trial_metrics.extend(observed)
                if winners:
                    manifest["models"][name] = selected_record(winners)
                    for task, trial in winners.items():
                        metrics.extend(row for row in trial.metrics if row["task"] == task)
                    if name in HYBRID_COMPONENTS and "M7" in plans:
                        components[name] = winners
                    if development_test:
                        final_models[name] = winners
                else:
                    manifest["models"][name] = {"status": "failed", "error": {"message": "All trials failed"}}
                write_json(run_dir / "tuning.json", tuning)
                write_json(run_dir / "trial_metrics.json", trial_metrics)
                write_json(manifest_path, manifest)
            _save_metrics(run_dir, metrics)
            if curves:
                save_curves(run_dir, curves)
            completed = all(record["status"] == "complete" for record in manifest["models"].values())
            if development_test and completed:
                test = {"status": "running", "validation_selection_frozen_utc": datetime.now(UTC).isoformat(),
                        "models": {}, "timings_seconds": {}}
                manifest["development_test"] = test
                write_json(manifest_path, manifest)
                try:
                    test_metrics = _test_selected(prepared_directory, data, snapshot, prior, bounds,
                                                  settings, final_models, policy, test)
                    _save_metrics(run_dir, test_metrics, "test_metrics")
                except (Exception, KeyboardInterrupt):
                    test["status"] = "failed"
                    raise
            manifest["status"] = "complete" if completed else "failed"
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
    parser.add_argument("--models", dest="model_ids", nargs="+", choices=MODELS, default=list(BASELINES))
    parser.add_argument("--development-test", action="store_true",
                        help="After freezing validation selections, evaluate the Latest Small test partition.")
    try:
        path = run_validation(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError, TypeError, ImportError, csv.Error) as error:
        parser.exit(1, f"CinePredict validation failed: {error}\n")
    print(path)
    if json.loads(path.read_text(encoding="utf-8"))["status"] != "complete":
        parser.exit(1, "One or more models failed. See the run manifest for details.\n")


if __name__ == "__main__":
    main()
