"""Run held-out MovieLens experiments using a completed validation selection."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import tomllib
from datetime import UTC, datetime
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

from threadpoolctl import threadpool_info

from .data.artifacts import write_json
from .data.prepared import load_frozen_test, load_validation_data
from .evaluate import HYBRID_COMPONENTS, MODELS, PACKAGES, Settings, _limit_threads, _measure_fitted
from .evaluation.resources import peak_rss_mib, trial_limits
from .evaluation.sparsity import (
    RETENTIONS, THINNING_SEED, matched_cases, project_cases, retention_indices, selection_fingerprint, thinning_order,
)
from .evaluation.tuning import OBJECTIVES
from .evaluation.variability import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, paired_interval
from .evaluation.workload import CANDIDATE_RULE, build_cases, fingerprint
from .features.snapshot import fit_snapshot
from .models.base import TrainingPrior
from .models.hybrid import Hybrid
from .utils.provenance import machine, source_fingerprint, timed

REPEAT_MODELS = ("M3", "M4", "M6", "M7")
REPEAT_SEEDS = (43, 44)


def write_records(directory, name, records, *, fields=None):
    write_json(directory / f"{name}.json", records)
    if records or fields:
        fields = list(fields or dict.fromkeys(key for record in records for key in record))
        with (directory / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)


def freeze_selection(data, validation_path, settings):
    raw = validation_path.read_bytes()
    record = json.loads(raw)
    source = record["policy"]
    split = data.manifest
    if record["status"] != "complete" or record["split"] != "validation":
        raise ValueError("A completed validation manifest is required")
    expected = {
        "release": data.release.name, "archive_sha256": split["archive_sha256"],
        "normalized_events_sha256": split["normalized_events_sha256"],
        "normalized_movies_sha256": split["normalized_movies_jsonl_sha256"],
        "partition_sha256": {name: split["partitions"][name]["events_sha256"] for name in ("train", "validation")},
        "candidate_rule": CANDIDATE_RULE, "relevance_threshold": settings.relevance_threshold,
        "cutoffs": settings.cutoffs, "rating_bounds": [data.release.minimum_rating, 5.0],
        "rating_shrinkage": settings.rating_shrinkage,
    }
    if any(source[key] != value for key, value in expected.items()) or record["configuration"]["seed"] != settings.seed:
        raise ValueError("Validation selection and prepared dataset or evaluation rules differ")

    selections = {name: record["models"][name]["selections"] for name in MODELS}
    for name, tasks in selections.items():
        required = {"ranking"} if name == "M1" else {"rating", "ranking"}
        if tasks.keys() != required or any(spec["value"] is None for spec in tasks.values()):
            raise ValueError(f"Missing validation selection for {name}")
    comparator = {}
    for task, (_, _, direction) in OBJECTIVES.items():
        eligible = [(name, tasks[task]["value"]) for name, tasks in selections.items() if task in tasks and name != "M7"]
        comparator[task] = (min if direction == "min" else max)(eligible, key=lambda pair: pair[1])[0]
    return {
        "selection_manifest": str(validation_path.resolve()), "selection_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "selection_run": record["run_id"], "validation_evaluation_sha256": record["evaluation_sha256"],
        "source_code_sha256": record["source_code_sha256"], "policy": source, "selections": selections,
        "hybrid_comparator": comparator, "seed": settings.seed, "repeat_seeds": list(REPEAT_SEEDS),
        "repeat_models": list(REPEAT_MODELS), "retentions": list(RETENTIONS), "thinning_seed": THINNING_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": BOOTSTRAP_REPLICATES,
        "test_partition_sha256": split["partitions"]["test"]["events_sha256"],
    }


def _workload(case, policy, retention):
    return {
        "evaluation_sha256": fingerprint(case, {**policy, "workload": retention}),
        "rating_events": len(case.ratings.ratings), "catalog_size": case.catalog_size, **case.ranking_counts,
    }


def _create_model(name, parameters, fitted, bounds):
    if name != "M7":
        return MODELS[name](**parameters)
    return Hybrid(fitted[("M3", "rating")], fitted[("M5", "rating")], fitted[("M3", "ranking")],
                  fitted[("M1", "ranking")], parameters["weight"], bounds)


def _run_fits(snapshot, workloads, scenario, seed, reported, frozen, settings, manifest, save):
    prior = TrainingPrior.from_snapshot(snapshot, float(snapshot.events["rating"].mean()), settings.rating_shrinkage)
    bounds = frozen["policy"]["rating_bounds"]
    fitted, fit_cost, endpoints = {}, {}, {}
    plan = set(reported) | (HYBRID_COMPONENTS if "M7" in reported else set())
    if plan.intersection({"M4", "M5"}):
        with timed(scenario["timings_seconds"], "prepare_strict_past_tree_features"):
            _ = snapshot.historical
    for name in MODELS:
        if name not in plan:
            continue
        groups = {}
        for task, spec in frozen["selections"][name].items():
            if name in reported or (name, task) in {("M1", "ranking"), ("M5", "rating")}:
                groups.setdefault(spec["variant"], (spec["parameters"], []))[1].append(task)
        for variant, (parameters, tasks) in groups.items():
            model_seed = settings.seed if name in ("M1", "M5") else seed
            entry = {"model": name, "variant": variant, "tasks": tasks, "parameters": parameters,
                     "seed": model_seed, "status": "running", "timings_seconds": {}, "workloads": {}}
            scenario["trials"].append(entry)
            save()
            try:
                with trial_limits(settings.trial_seconds, settings.peak_rss_mib, entry):
                    model = _create_model(name, parameters, fitted, bounds)
                    with timed(entry["timings_seconds"], "fit"):
                        model.fit(snapshot, prior, seed=model_seed)
                    if name == "M7":
                        entry["component_fit_seconds"] = {
                            task: [fit_cost[key] for key in (
                                (("M3", task), ("M5", "rating")) if task == "rating" else (("M3", task), ("M1", "ranking"))
                            )] for task in tasks
                        }
                    rows = []
                    if name in reported:
                        for workload, case in workloads.items():
                            outcome = {"timings_seconds": {}}
                            entry["workloads"][workload] = outcome
                            contributions = {} if workload == "main" and seed == settings.seed else None
                            measured = _measure_fitted(
                                model, tasks, prior, case, bounds, settings, outcome, endpoints=contributions,
                            )
                            if contributions is not None:
                                endpoints.update({(name, task): values for task, values in contributions.items()})
                            for row in measured:
                                rows.append(dict(
                                    dataset=manifest["release"], scenario=workload, retention=scenario["retention"],
                                    seed=seed, model=name, variant=variant, split="test",
                                    evaluation_sha256=scenario["workloads"][workload]["evaluation_sha256"], **row,
                                ))
                if name in HYBRID_COMPONENTS and "M7" in plan:
                    for task in tasks:
                        fitted[(name, task)] = model
                        fit_cost[(name, task)] = entry["timings_seconds"]["fit"]
                entry["status"] = "complete"
                manifest["_metrics"].extend(rows)
            except (ValueError, RuntimeError, KeyError, OSError, MemoryError) as error:
                entry.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
            save()
    scenario["status"] = "complete" if all(x["status"] == "complete" for x in scenario["trials"]) else "incomplete"
    return endpoints


def _hybrid_findings(rows, frozen, endpoints):
    results = []
    for task, (metric, k, _) in OBJECTIVES.items():
        values = {
            row["model"]: row["value"] for row in rows if row["scenario"] == "main"
            and (row["task"], row["cohort"], row["metric"], row["k"]) == (task, "all", metric, k)
        }
        for role, model in (
            ("single_selected_on_validation", frozen["hybrid_comparator"][task]),
            ("pure_component_zero_weight", "M3"),
            ("pure_component_unit_weight", "M5" if task == "rating" else "M1"),
        ):
            if values.get("M7") is None or values.get(model) is None:
                continue
            interval = None
            if ("M7", task) in endpoints and (model, task) in endpoints:
                interval = paired_interval(task, endpoints["M7", task], endpoints[model, task])
            results.append({
                "task": task, "metric": metric, "k": k, "comparison": role, "comparator": model,
                "hybrid_value": values["M7"], "comparator_value": values[model],
                "hybrid_minus_comparator": values["M7"] - values[model],
                "paired_user_bootstrap": interval,
            })
    return results


def run_benchmark(prepared, validation, config, results_dir, stage):
    start = datetime.now(UTC)
    directory = results_dir / f"phase5-{stage}-{start:%Y%m%dT%H%M%S%fZ}"
    directory.mkdir(parents=True, exist_ok=False)
    manifest_path = directory / "manifest.json"
    manifest = {
        "schema_version": 1, "run_id": directory.name, "stage": stage, "status": "running",
        "started_utc": start.isoformat(), "prepared_directory": str(prepared.resolve()),
        "hardware": machine(), "source_code_sha256": source_fingerprint(),
        "software": {"python": platform.python_version(), **{name: version(name) for name in PACKAGES}},
        "timings_seconds": {}, "scenarios": [], "_metrics": [],
    }

    def save():
        write_json(manifest_path, {key: value for key, value in manifest.items() if key != "_metrics"})
        if manifest["_metrics"]:
            write_records(directory, "metrics", manifest["_metrics"])

    save()
    try:
        shutil.copyfile(config, directory / "config.toml")
        raw = tomllib.loads((directory / "config.toml").read_text())
        settings = Settings(**{key: value for key, value in raw.items() if key not in ("models", "trials")})
        if (settings.seed, settings.threads, settings.warmup_passes, settings.timed_passes,
                settings.trial_seconds, settings.peak_rss_mib) != (42, 1, 0, 1, 1200, 2048):
            raise ValueError("Benchmark execution requires the frozen seed and resource settings")
        backends = {key: import_module(key) for key in ("xgboost", "torch")}
        manifest["software"].update({key: value.__version__ for key, value in backends.items()})
        timings = manifest["timings_seconds"]
        with _limit_threads(settings.threads, backends["torch"]):
            manifest["threadpools"] = [{key: pool[key] for key in ("internal_api", "num_threads", "version")}
                                       for pool in threadpool_info()]
            with timed(timings, "load_training_and_validation"):
                data = load_validation_data(prepared)
            manifest["release"] = data.release.name
            if stage != "main" and data.release.name != "ml-1m":
                raise ValueError("Sparsity and repeat experiments use the primary MovieLens 1M benchmark")
            frozen = freeze_selection(data, validation, settings)
            frozen["frozen_utc"] = datetime.now(UTC).isoformat()
            write_json(directory / "frozen.json", frozen)
            save()
            with timed(timings, "load_frozen_test"):
                test = load_frozen_test(prepared, data)
            policy = {**frozen["policy"], "partition_sha256": {
                name: data.manifest["partitions"][name]["events_sha256"] for name in ("train", "test")
            }}
            with timed(timings, "prepare_full_snapshot"):
                full = fit_snapshot(data.train, data.training_metadata)
            main = None
            if stage != "sparsity":
                main = build_cases(test, full, settings.relevance_threshold)
            shared = order = None
            if data.release.name == "ml-1m" and stage in ("main", "sparsity"):
                with timed(timings, "prepare_nested_retention_and_common_cases"):
                    order = thinning_order(data.train)
                    minimum = data.train.iloc[retention_indices(order, 25)]
                    shared = matched_cases(test, full, minimum, settings.relevance_threshold)
            full_cells = len(full.users) * len(full.movies)
            levels = RETENTIONS[1:] if stage == "sparsity" else (100,)
            seeds = REPEAT_SEEDS if stage == "repeats" else (settings.seed,)
            for retention in levels:
                fit_timing = {}
                if retention == 100:
                    snapshot = full
                    indices = retention_indices(order, 100) if order is not None else None
                else:
                    with timed(fit_timing, "prepare_thinned_training_features"):
                        indices = retention_indices(order, retention)
                        snapshot = fit_snapshot(data.train.iloc[indices], data.training_metadata)
                workloads, metadata = {}, {}
                if main is not None:
                    workloads["main"] = main
                    metadata["main"] = _workload(main, policy, "primary_full_training")
                if shared is not None:
                    workloads["sparsity"] = shared if retention == 100 else project_cases(shared, full, snapshot)
                    metadata["sparsity"] = _workload(shared, policy, "sparsity_common_25pct_catalog")
                    metadata["sparsity"]["excluded_rating_events"] = len(test) - len(shared.ratings.ratings)
                    metadata["sparsity"]["removed_ranking_queries"] = int(test["user_id"].nunique()) - len(shared.queries)
                for seed in seeds:
                    scenario = {
                        "retention": retention, "seed": seed, "training_events": len(snapshot.events),
                        "training_fraction": len(snapshot.events) / len(data.train),
                        "training_unique_pairs": int(snapshot.ratings.nnz),
                        "density_in_full_universe": snapshot.ratings.nnz / full_cells,
                        "training_users": len(snapshot.users), "training_movies": len(snapshot.movies),
                        "retained_event_positions_sha256": selection_fingerprint(indices) if indices is not None else None,
                        "workloads": metadata, "timings_seconds": dict(fit_timing), "trials": [], "status": "running",
                    }
                    manifest["scenarios"].append(scenario)
                    endpoints = _run_fits(snapshot, workloads, scenario, seed,
                                          REPEAT_MODELS if stage == "repeats" else tuple(MODELS),
                                          frozen, settings, manifest, save)
                    if stage == "main":
                        write_records(directory, "hybrid", _hybrid_findings(manifest["_metrics"], frozen, endpoints))
                    save()
        manifest["status"] = "complete" if all(s["status"] == "complete" for s in manifest["scenarios"]) else "incomplete"
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        manifest.update(finished_utc=datetime.now(UTC).isoformat(), process_peak_rss_mib=peak_rss_mib())
        save()
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("validation", type=Path, help="Completed validation run manifest")
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.toml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--stage", choices=("main", "sparsity", "repeats"), default="main")
    try:
        path = run_benchmark(**vars(parser.parse_args()))
    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as error:
        parser.exit(1, f"CinePredict benchmark failed: {error}\n")
    print(path)
    if json.loads(path.read_text())["status"] != "complete":
        parser.exit(1, "The benchmark recorded incomplete trials. See its manifest.\n")


if __name__ == "__main__":
    main()
