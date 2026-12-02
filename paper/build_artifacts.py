"""Generate LaTeX-ready research artifacts from completed CinePredict runs."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import matplotlib as mpl

import publication_plots as plots

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def typed_csv(path, types):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{key: types.get(key, str)(value) for key, value in row.items()} for row in csv.DictReader(stream)]


class Sources:
    def __init__(self, report):
        self.report = report.resolve()
        self.results = self.report.parent
        self.records = {}
        summary = self.json("report_manifest", self.report / "manifest.json")
        self.runs, self.run_dirs = {}, {}
        for item in summary["inputs"]:
            if item["status"] != "complete":
                raise ValueError(f"Run is incomplete: {item}")
            release = "1m" if item["dataset"] == "ml-1m" else "small"
            key = f'{item["stage"]}_{release}'
            path = self.results / Path(item["path"]).parent.name / "manifest.json"
            record = self.json(f"{key}_manifest", path)
            if (record["status"], record["release"], record["stage"]) != ("complete", item["dataset"], item["stage"]):
                raise ValueError(f"Run manifest disagrees with the report index: {path}")
            self.runs[key], self.run_dirs[key] = record, path.parent
        if set(self.runs) != {"main_1m", "main_small", "sparsity_1m", "repeats_1m"}:
            raise ValueError("The publication package requires all four Phase 5 stages")

        self.eda_dirs, self.frozen = {}, {}
        for release in ("1m", "small"):
            main = self.runs[f"main_{release}"]
            frozen = self.json(f"frozen_{release}", self.run_dirs[f"main_{release}"] / "frozen.json")
            self.frozen[release] = frozen
            directory = self.results / Path(main["prepared_directory"]).name
            split = self.json(f"eda_{release}_split", directory / "split_manifest.json")
            policy = frozen["policy"]
            if (split["archive_sha256"] != policy["archive_sha256"]
                    or split["normalized_events_sha256"] != policy["normalized_events_sha256"]
                    or split["partitions"]["test"]["events_sha256"] != frozen["test_partition_sha256"]):
                raise ValueError(f"Phase 2 and Phase 5 fingerprints disagree for {directory}")
            self.eda_dirs[release] = directory
        if summary["primary_selection"] != self.frozen["1m"]["selection_manifest_sha256"]:
            raise ValueError("The report and primary benchmark reference different validation selections")
        for stage in ("sparsity", "repeats"):
            frozen = self.json(f"frozen_{stage}", self.run_dirs[f"{stage}_1m"] / "frozen.json")
            if frozen["selection_manifest_sha256"] != summary["primary_selection"]:
                raise ValueError(f"{stage} used a different validation selection")

        self.validation = self.results / Path(self.frozen["1m"]["selection_manifest"]).parent.name
        validation = self.validation / "manifest.json"
        if digest(validation) != summary["primary_selection"]:
            raise ValueError("The archived primary validation manifest fingerprint does not match")
        self.json("validation_manifest", validation)

    def file(self, key, path):
        self.records[key] = {"path": os.path.relpath(path, ROOT), "sha256": digest(path)}
        return path

    def json(self, key, path):
        return json.loads(self.file(key, path).read_text(encoding="utf-8"))

    def aggregate(self, name):
        return self.json(f"report_{name}", self.report / f"{name}.json")


class Package:
    def __init__(self, output, sources):
        self.output, self.sources = output, sources
        self.figures, self.tables = [], []
        for folder in ("figures", "tables", "figure_data"):
            (output / folder).mkdir(parents=True, exist_ok=True)

    def figure(self, key, slug, title, caption, refs, data, renderer, *, concept=False):
        stem = f"{key}_{slug}"
        data_path = f"figure_data/{stem}.json"
        write_json(self.output / data_path, data)
        png, pdf = f"figures/{stem}.png", f"figures/{stem}.pdf"
        with mpl.rc_context(plots.STYLE):
            fig = renderer(data)
            fig.savefig(self.output / png, dpi=320, facecolor="white")
            fig.savefig(self.output / pdf, metadata={"CreationDate": None, "ModDate": None})
            fig.clear()
        self.figures.append({"id": key, "title": title, "kind": "conceptual" if concept else "measured",
                             "caption": caption, "sources": refs, "data": data_path, "pdf": pdf, "png": png,
                             "latex_label": f"fig:{stem.lower().replace('_', '-')}"})

    def table(self, key, slug, title, caption, refs, headers, rows, *, formats=None):
        stem = f"T{key:02d}_{slug}"
        fields = list(headers)
        formats = formats or {}
        csv_path, json_path, tex_path = [f"tables/{stem}.{ext}" for ext in ("csv", "json", "tex")]
        with (self.output / csv_path).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        write_json(self.output / json_path, rows)

        def display(field, value):
            if value is None:
                return "--"
            if field in formats:
                return format(value, formats[field])
            if isinstance(value, float):
                return f"{value:.5f}"
            return str(value)

        escaped_headers = " & ".join(tex_escape(headers[field]) for field in fields)
        lines = [f"% {title}", f"% {caption}", f"\\begin{{tabular}}{{l{'r' * (len(fields) - 1)}}}",
                 r"\hline", escaped_headers + r" \\", r"\hline"]
        lines.extend(" & ".join(tex_escape(display(field, row[field])) for field in fields) + r" \\" for row in rows)
        lines.extend((r"\hline", r"\end{tabular}"))
        (self.output / tex_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.tables.append({"id": f"T{key:02d}", "title": title, "caption": caption, "sources": refs,
                            "csv": csv_path, "json": json_path, "tex": tex_path, "latex_label": f"tab:{slug}"})

    def finish(self):
        provenance = {}
        for entry in self.figures + self.tables:
            for field in ("data", "pdf", "png", "csv", "json", "tex"):
                if field in entry:
                    provenance[entry[field]] = digest(self.output / entry[field])
        write_json(self.output / "manifest.json", {
            "schema_version": 1, "png_dpi": 320, "figures": self.figures, "tables": self.tables,
            "sources": self.sources.records, "output_sha256": provenance,
        })
        lines = [
            "# CinePredict publication artifacts", "",
            "The figure data and table values are extracted from completed runs. The manifest lists",
            "[source paths and SHA-256 checksums](manifest.json). The conceptual diagrams describe the",
            "implementation and protocol.", "", "## Figures", "",
            "| ID | Type | Figure and exports | Plot data or diagram definition | Sources |",
            "| --- | --- | --- | --- | --- |",
        ]
        for item in self.figures:
            lines.append(f'| {item["id"]} | {item["kind"]} | {item["title"]} · '
                         f'[PDF]({item["pdf"]}) · [PNG]({item["png"]}) | [JSON]({item["data"]}) | '
                         f'{", ".join(item["sources"])} |')
        lines.extend(["", "## Tables", "", "| ID | Table | Formats | Sources |", "| --- | --- | --- | --- |"])
        for item in self.tables:
            links = " · ".join(f"[{ext.upper()}]({item[ext]})" for ext in ("csv", "json", "tex"))
            lines.append(f'| {item["id"]} | {item["title"]} | {links} | {", ".join(item["sources"])} |')
        lines.extend(["", "## Captions and LaTeX labels", ""])
        for item in self.figures + self.tables:
            lines.extend((f'### {item["id"]} — {item["title"]}', "",
                          fr'{item["caption"]} LaTeX label <code>\label{{{item["latex_label"]}}}</code>.', ""))
        lines.extend(["## Source files", ""])
        for key, record in self.sources.records.items():
            relative = os.path.relpath(ROOT / record["path"], self.output)
            lines.append(f'- {key} · [file]({relative}) · <code>{record["sha256"][:12]}</code>')
        (self.output / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def tex_escape(value):
    replacements = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$"}
    return "".join(replacements.get(char, char) for char in value)


def metric_key(row):
    return row["metric"] if row["k"] is None else f'{row["metric"]}@{row["k"]}'


def endpoints(rows):
    return [r for r in rows if (r["metric"], r["k"]) in (("rmse", None), ("ndcg", 10))]


def load_data(sources):
    datasets = {}
    daily, activity = [], []
    for short, release in (("1m", "ml-1m"), ("small", "ml-latest-small")):
        root = sources.eda_dirs[short]
        stats = sources.json(f"eda_{short}_stats", root / "dataset_statistics.json")
        if stats["release"] != release:
            raise ValueError(f"Unexpected Phase 2 dataset in {root}")
        datasets[release] = stats
        for name, types, target in (
            ("daily_chronology", {"last_timestamp": int, "event_count": int}, daily),
            ("training_activity", {"event_count": int, "entities": int}, activity),
        ):
            path = sources.file(f"eda_{short}_{name}", root / f"{name}.csv")
            target.extend({"dataset": release, **row} for row in typed_csv(path, types))
    results = {name: sources.aggregate(name) for name in
               ("primary", "cross_dataset", "cold_start", "fallbacks", "efficiency", "sparsity", "variability", "hybrid")}
    results["efficiency"] = [r for r in results["efficiency"] if
                             (r["dataset"], r["stage"], r["scenario"], r["seed"]) == ("ml-1m", "main", "main", 42)]
    tune = sources.json("validation_trials", sources.validation / "tuning.json")
    trials = sources.json("validation_metrics", sources.validation / "trial_metrics.json")
    weights = {r["variant"]: r["parameters"]["weight"] for r in tune["M7"]}
    frozen = sources.frozen["1m"]["selections"]["M7"]
    results["weights"] = [
        {**r, "weight": weights[r["variant"]], "selected": r["variant"] == frozen[r["task"]]["variant"]}
        for r in endpoints(trials) if r["model"] == "M7" and r["cohort"] == "all"
    ]
    results["learning"] = sources.json("validation_learning", sources.validation / "learning_curves.json")
    return datasets, daily, activity, results


def measured(package, datasets, daily, activity, result):
    stats = ["eda_1m_stats", "eda_small_stats"]
    ratings = [{"dataset": release, **row} for release, ds in datasets.items()
               for row in ds["training_ratings"]["distribution"]]
    composition = []
    for release, ds in datasets.items():
        for partition in ("validation", "test"):
            part = ds["partitions"][partition]
            for cohort, events in part["rating_event_cohorts"].items():
                composition.append({"dataset": release, "partition": partition, "cohort": cohort,
                                    "events": events, "total": part["events"], "fraction": events / part["events"]})
    primary = result["primary"]
    at10 = {(r["model"], r["metric"]): r for r in primary if r["k"] == 10}
    reach = [{"model": m, "coverage": at10[m, "catalog_coverage"]["value"], "ndcg": at10[m, "ndcg"]["value"],
              "catalog_denominator": at10[m, "catalog_coverage"]["denominator"],
              "eligible_users": at10[m, "ndcg"]["denominator"]} for m in plots.MODELS]
    specs = [
        ("chronology", "Chronological rating activity",
         "Cumulative event shares by saved partition. The date axes represent each release's own time range.",
         ["eda_1m_daily_chronology", "eda_small_daily_chronology"], daily, plots.chronology),
        ("rating_distribution", "Training rating distributions",
         "Training rating frequencies divided by each release's training total, using its recorded star increments.",
         stats, ratings, plots.distribution),
        ("activity", "User and movie activity",
         "At event count x, the curve shows the proportion of training users or movies with at least x recorded ratings.",
         ["eda_1m_training_activity", "eda_small_training_activity"], activity, plots.activity),
        ("holdout_composition", "Holdout rating-event composition",
         "Validation and test rating events grouped by user and movie presence in the frozen training partition.",
         stats, composition, plots.holdout_composition),
        ("rating_errors", "Primary rating prediction error",
         "Seed-42 pooled MAE and RMSE on the 1M test partition. Each point summarizes the full rating workload. M1 supports ranking only.",
         ["report_primary", "main_1m_manifest"], [r for r in primary if r["task"] == "rating"], plots.rating_errors),
        ("ranking_cutoffs", "Primary ranking metrics across cutoffs",
         "Precision, Recall, NDCG, and Hit Rate across K = 5, 10, and 20 on the shared 1M test ranking workload.",
         ["report_primary", "main_1m_manifest"], [r for r in primary if r["task"] == "ranking" and r["metric"] != "catalog_coverage"], plots.rank_cutoffs),
        ("coverage_quality", "Coverage–quality trade-off",
         "Coverage@10 uses the training catalog and all nonempty queries. NDCG@10 averages over eligible queries. Coincident points share a label.",
         ["report_primary", "main_1m_manifest"], reach, plots.coverage),
        ("cross_dataset", "Comparison across MovieLens releases",
         "Matched model IDs and task metrics for each release's separate test workload. Dataset and cohort contrasts are descriptive.",
         ["report_cross_dataset", "main_1m_manifest", "main_small_manifest"], endpoints(result["cross_dataset"]), plots.cross_dataset),
        ("errors_by_cohort", "Rating errors by training presence",
         "1M test MAE and RMSE by four mutually exclusive user/movie training-presence cohorts. Counts are events. Each panel uses its own color scale.",
         ["report_cold_start", "main_1m_manifest"], [r for r in result["cold_start"] if r["task"] == "rating"], plots.cohort_errors),
        ("ranking_by_cohort", "Ranking by user training presence",
         "1M NDCG@10 with eligible-user counts for known and unseen cohorts. Popularity supplies the common ordering for unseen users.",
         ["report_cold_start", "main_1m_manifest"], [r for r in result["cold_start"] if r["metric"] == "ndcg" and r["k"] == 10], plots.cohort_ranking),
        ("fallback_rates", "Fallback use by task",
         "Rating divides fallback predictions by rating events. Ranking divides fallback scores by scored candidate pairs. M0 directly scores popularity.",
         ["report_fallbacks", "main_1m_manifest"], [r for r in result["fallbacks"] if r["cohort"] == "all"], plots.fallbacks),
        ("cpu_efficiency", "Measured CPU cost",
         "Seconds for task-specific fit and one inference pass. M7 fit is assembly time and its component costs appear separately in T04.",
         ["report_efficiency", "main_1m_manifest"], result["efficiency"], plots.efficiency),
        ("training_sparsity", "Accuracy under matched training sparsity",
         "Original full-training parameters are held fixed at 25%, 50%, and 100% of events. The warm ratings and eligible ranking cohort/candidates are fixed. M3 and M7 overlap.",
         ["report_sparsity", "main_1m_manifest", "sparsity_1m_manifest"], endpoints([r for r in result["sparsity"] if r["cohort"] == "all"]), plots.sparsity),
        ("seed_variation", "Variation across stochastic seeds",
         "Mean and one sample standard deviation from fits with seeds 42, 43, and 44 on the same 1M test split. Dots show individual seeds.",
         ["report_variability", "main_1m_manifest", "repeats_1m_manifest"], endpoints(result["variability"]), plots.variability),
        ("hybrid_validation", "Hybrid validation weight sweep",
         "Each weight was scored on 1M validation. The hollow marker shows the choice frozen before opening the test labels.",
         ["validation_trials", "validation_metrics", "frozen_1m"], result["weights"], plots.weight_sweep),
        ("hybrid_test_contrasts", "Hybrid test contrasts and uncertainty",
         "Hybrid minus comparator with paired 95% user-bootstrap percentile intervals. The axes are task-specific. The pure SVD contrast is zero under the frozen weight.",
         ["report_hybrid", "main_1m_manifest", "frozen_1m"], result["hybrid"], plots.contrasts),
        ("neural_learning", "Neural learning curves",
         "Training-batch and validation RMSE from completed 1M tuning. The warm validation series requires both entities to appear in training.",
         ["validation_learning", "validation_trials", "validation_manifest"], result["learning"], plots.learning),
    ]
    for number, args in enumerate(specs, 1):
        package.figure(f"F{number:02d}", *args)


def tables(package, datasets, result):
    ratings = []
    for release, stats in datasets.items():
        for partition, part in {"all": stats["dataset"], **stats["partitions"]}.items():
            ratings.append({"release": plots.DATASETS[release], "partition": partition.title(), "events": part["events"],
                            "users": part["users"], "rated_movies": part["rated_movies"],
                            "density_percent": 100 * part["matrix_density"]})
    package.table(1, "dataset_splits", "Dataset and split summary",
                  "Density uses distinct users and rated movies in each row's population.",
                  ["eda_1m_stats", "eda_small_stats"],
                  {"release": "Release", "partition": "Split", "events": "Ratings", "users": "Users",
                   "rated_movies": "Movies", "density_percent": "Density (%)"}, ratings, formats={"density_percent": ".3f"})

    base = {m: {metric_key(r): r["value"] for r in result["primary"] if r["model"] == m} for m in plots.MODELS}
    metrics = {"mae": "MAE", "rmse": "RMSE", "precision@10": "P@10", "recall@10": "R@10",
               "ndcg@10": "NDCG@10", "hit_rate@10": "HR@10", "catalog_coverage@10": "Cov.@10"}
    package.table(2, "primary_scores", "Primary MovieLens 1M scores",
                  "Seed 42. Lower MAE and RMSE are better. Coverage is a catalog share.",
                  ["report_primary", "main_1m_manifest"], {"model": "Model", **metrics},
                  [{"model": m, **{field: row.get(field) for field in metrics}} for m, row in base.items()])

    ranking = {"precision": "Precision", "recall": "Recall", "ndcg": "NDCG", "hit_rate": "Hit rate",
               "catalog_coverage": "Coverage"}
    package.table(3, "ranking_cutoffs", "Ranking quality and coverage at all cutoffs",
                  "MovieLens 1M test. Ranking accuracy uses eligible queries and coverage uses all nonempty queries.",
                  ["report_primary", "main_1m_manifest"], {"model": "Model", "k": "K", **ranking},
                  [{"model": model, "k": k, **{metric: row[f"{metric}@{k}"] for metric in ranking}}
                   for model, row in base.items() for k in (5, 10, 20)])

    timing = {"fit_seconds": "Fit (s)", "component_fit_seconds": "Components (s)", "inference_seconds": "Inference (s)"}
    package.table(4, "efficiency", "Computational efficiency",
                  "One timed pass. M7 fit measures assembly and components report the logged component fit sum.",
                  ["report_efficiency", "main_1m_manifest"], {"model": "Model", "task": "Task", **timing},
                  [{"model": r["model"], "task": r["task"].title(), **{f: r[f] for f in timing}}
                   for r in result["efficiency"]], formats={f: ".5g" for f in timing})

    cold = {(r["model"], r["cohort"], r["metric"], r["k"]): r["value"] for r in result["cold_start"]}
    fields = {**plots.COHORTS, "known_user": "Known user", "unknown_user": "Unseen user"}
    package.table(5, "cold_start", "Natural cold-start accuracy",
                  "The four rating columns show RMSE in stars. The last two columns show NDCG@10.",
                  ["report_cold_start", "main_1m_manifest"], {"model": "Model", **fields},
                  [{"model": m, **{c: cold.get((m, c, "rmse", None)) for c in plots.COHORTS},
                    **{c: cold[m, c, "ndcg", 10] for c in ("known_user", "unknown_user")}} for m in plots.MODELS])

    matched = {(r["model"], r["retention"], r["metric"]): r["value"]
               for r in endpoints(result["sparsity"]) if r["cohort"] == "all"}
    package.table(6, "sparsity", "Matched sparsity endpoints",
                  "Warm rating events and ranking users/candidates are fixed. Retention is a share of original training events.",
                  ["report_sparsity", "main_1m_manifest", "sparsity_1m_manifest"],
                  {"model": "Model", "retention": "Retained (%)", "rmse": "RMSE", "ndcg": "NDCG@10"},
                  [{"model": m, "retention": p, "rmse": matched.get((m, p, "rmse")),
                    "ndcg": matched[m, p, "ndcg"]} for m in plots.MODELS for p in (100, 50, 25)])

    package.table(7, "seed_variability", "Repeated-seed test endpoints",
                  "The standard deviation is the sample SD across three fits on the same holdout.",
                  ["report_variability", "main_1m_manifest", "repeats_1m_manifest"],
                  {"model": "Model", "metric": "Metric", "seed_42": "42", "seed_43": "43", "seed_44": "44",
                   "mean": "Mean", "sample_sd": "Sample SD"},
                  [{"model": r["model"], "metric": metric_key(r).upper(), **{f: r[f] for f in
                    ("seed_42", "seed_43", "seed_44", "mean", "sample_sd")}} for r in endpoints(result["variability"])])

    cross = {(r["model"], r["metric"]): r for r in endpoints(result["cross_dataset"])}
    keys = {"rmse_1m": "1M RMSE", "rmse_small": "Small RMSE", "ndcg_1m": "1M NDCG@10", "ndcg_small": "Small NDCG@10"}
    package.table(8, "cross_dataset", "Held-out accuracy across releases", "Cross-release differences are descriptive.",
                  ["report_cross_dataset", "main_1m_manifest", "main_small_manifest"], {"model": "Model", **keys},
                  [{"model": m, **{f"{metric}_{suffix}": cross.get((m, metric), {}).get(field)
                     for metric in ("rmse", "ndcg") for suffix, field in
                     (("1m", "movielens_1m"), ("small", "movielens_latest_small"))}} for m in plots.MODELS])

    keys = {"task": "Task", "comparison": "Comparison", "comparator": "Model", "hybrid_value": "M7",
            "comparator_value": "Comparator", "hybrid_minus_comparator": "Difference",
            "bootstrap_low": "95% low", "bootstrap_high": "95% high"}
    roles = {"single_selected_on_validation": "Validation choice", "pure_component_zero_weight": "Pure SVD",
             "pure_component_unit_weight": "Other component"}
    package.table(9, "hybrid_contrasts", "Hybrid component and comparator contrasts",
                  "Differences are M7 minus comparator. Rating uses RMSE and ranking uses NDCG@10. Intervals use paired user resampling.",
                  ["report_hybrid", "frozen_1m"], keys,
                  [{**{key: r[key] for key in keys}, "task": r["task"].title(),
                    "comparison": roles[r["comparison"]]} for r in result["hybrid"]])


def diagrams(package):
    for key, path in {
        "architecture_spec": "RESEARCH_SPEC.md", "protocol": "docs/experimental_protocol.md",
        "prepare_code": "src/cinepredict/prepare.py", "selection_code": "src/cinepredict/evaluate.py",
        "benchmark_code": "src/cinepredict/benchmark.py", "feature_code": "src/cinepredict/features/historical.py",
        "evaluator_code": "src/cinepredict/evaluation/scoring.py", "sparsity_code": "src/cinepredict/evaluation/sparsity.py",
    }.items():
        package.sources.file(key, ROOT / path)
    blue, green, orange = "#2368a5", "#00796a", "#a94816"
    architecture = {
        "title": "CinePredict research architecture",
        "subtitle": "Conceptual diagram of the implemented data, model, evaluation and reporting modules.",
        "boxes": [
            [.05, .64, .25, .146, "MovieLens archives", ["Ratings and movie metadata", "Record source fingerprints"], blue],
            [.368, .64, .25, .146, "Data preparation", ["Normalize identifiers and UTC time", "Write chronological split files"], blue],
            [.686, .64, .25, .146, "Training snapshot", ["Sparse ratings and seen-item mask", "Train catalog and strict-past features"], green],
            [.686, .37, .25, .146, "CPU recommenders", ["Fit M0–M7 from the snapshot", "Score ratings or candidate blocks"], green],
            [.368, .37, .25, .146, "Shared evaluation", ["Candidate mask and fallbacks", "Metrics, timings and cohorts"], orange],
            [.05, .37, .25, .146, "Experiment records", ["Frozen settings and split hashes", "Metrics, hardware and seeds"], orange],
            [.05, .11, .25, .146, "Paper artifact builder", ["Extract aggregate figure data", "Export PNG, PDF and LaTeX tables"], blue],
            [.368, .11, .25, .146, "Holdout workloads", ["Validation for selection", "Test after the selections freeze"], orange],
        ],
        "arrows": [
            [[.307, .713], [.36, .713]], [[.625, .713], [.678, .713]], [[.81, .63], [.81, .525]],
            [[.678, .66], [.585, .525]],
            [[.678, .443], [.626, .443]], [[.36, .443], [.308, .443]], [[.175, .36], [.175, .264]],
            [[.494, .265], [.494, .361]],
        ],
    }
    package.figure("D01", "architecture", "CinePredict research architecture",
                   "Conceptual module and data flow. Input, model and evaluation components reflect the repository implementation.",
                   ["architecture_spec", "prepare_code", "feature_code", "evaluator_code", "benchmark_code"],
                   architecture, plots.schematic, concept=True)
    protocol = {
        "title": "Chronological evaluation protocol",
        "subtitle": "Conceptual timeline. The boxes show the sequence of the partitions and have schematic widths.",
        "boxes": [
            [.05, .64, .25, .146, "Training history", ["Earlier timestamp groups", "Build one frozen snapshot"], green],
            [.368, .64, .25, .146, "Validation window", ["Later timestamp groups", "Compare the ordered trials"], blue],
            [.686, .64, .25, .146, "Test window", ["Latest timestamp groups", "Open after freezing selection"], orange],
            [.05, .37, .25, .146, "Fit model variants", ["Use training-only histories", "Tree features use earlier events"], green],
            [.368, .37, .25, .146, "Freeze configuration", ["Rating selects RMSE", "Ranking selects NDCG@10"], blue],
            [.686, .37, .25, .146, "Score fixed models", ["Common candidates and cohorts", "Test outcomes and timing"], orange],
            [.368, .11, .568, .146, "Robustness experiments", ["Repeat prespecified fit seeds",
                    "Use nested training reductions with one matched cohort and seen-item mask"], orange],
        ],
        "arrows": [
            [[.307, .713], [.36, .713]], [[.625, .713], [.678, .713]],
            [[.175, .63], [.175, .525]], [[.495, .63], [.495, .525]], [[.81, .63], [.81, .525]],
            [[.307, .443], [.36, .443]], [[.625, .443], [.678, .443]], [[.81, .36], [.81, .264]],
        ],
    }
    package.figure("D02", "methodology", "Chronological evaluation protocol",
                   "Conceptual order of training, validation selection, frozen test scoring, and robustness experiments. Box width represents layout only.",
                   ["protocol", "selection_code", "benchmark_code", "sparsity_code"], protocol, plots.schematic, concept=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "results/phase5-report")
    parser.add_argument("--output", type=Path, default=ROOT / "paper/publication")
    args = parser.parse_args()
    source = Sources(args.report)
    source.file("builder_code", Path(__file__).resolve())
    source.file("plot_code", Path(plots.__file__).resolve())
    package = Package(args.output.resolve(), source)
    datasets, daily, activity, result = load_data(source)
    measured(package, datasets, daily, activity, result)
    diagrams(package)
    tables(package, datasets, result)
    package.finish()
    print(package.output / "INDEX.md")


if __name__ == "__main__":
    main()
