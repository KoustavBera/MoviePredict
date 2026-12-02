"""Aggregate formal benchmark artifacts and render reproducible figures."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter

from .benchmark import REPEAT_MODELS, REPEAT_SEEDS, write_records
from .data.artifacts import write_json
from .evaluation.sparsity import RETENTIONS
from .evaluation.tuning import OBJECTIVES

LABELS = ("M0 Popularity", "M1 Content", "M2 KNN", "M3 SVD",
          "M4 Random Forest", "M5 XGBoost", "M6 Neural CF", "M7 Hybrid")
COLORS = ("#48566a", "#a34c9e", "#b25919", "#386d9f", "#5b7b24", "#007b70", "#7655af", "#bc3f66")
INK = "#15283a"
GRID = "#dce5ee"


def _load(path, stage, release):
    record = json.loads(path.read_text())
    if record["stage"] != stage or record["release"] != release:
        raise ValueError(f"Unexpected dataset or stage in {path}")
    if record["status"] == "running":
        raise ValueError(f"Wait for this run to finish before aggregating: {path}")
    directory = path.parent
    rows = json.loads((directory / "metrics.json").read_text()) if (directory / "metrics.json").exists() else []
    frozen = json.loads((directory / "frozen.json").read_text())
    return record, rows, frozen


def _primary(rows):
    return [row for row in rows if row["scenario"] == "main" and row["cohort"] == "all"]


def _efficiency(records):
    rows = []
    for record in records:
        for scenario in record["scenarios"]:
            for trial in scenario["trials"]:
                fit = trial["timings_seconds"].get("fit")
                for workload, measured in trial["workloads"].items():
                    for task in trial["tasks"]:
                        timing = measured["timings_seconds"].get(f"{task}_inference", {})
                        dependencies = trial.get("component_fit_seconds", {}).get(task, [])
                        rows.append({
                            "dataset": record["release"], "stage": record["stage"], "scenario": workload,
                            "retention": scenario["retention"], "seed": trial["seed"], "model": trial["model"],
                            "variant": trial["variant"], "task": task, "status": trial["status"],
                            "fit_seconds": fit, "component_fit_seconds": sum(dependencies) if dependencies else None,
                            "inference_seconds": timing.get("median_seconds"), "events": timing.get("events"),
                            "queries": timing.get("queries"), "candidate_pairs": timing.get("candidate_pairs"),
                            "process_peak_rss_mib": trial.get("resources", {}).get("process_peak_rss_mib"),
                        })
    return rows


def _variability(primary, repeated):
    groups = defaultdict(dict)
    for row in _primary(primary + repeated):
        if row["model"] in REPEAT_MODELS and row["value"] is not None:
            key = (row["model"], row["variant"], row["task"], row["metric"], row["k"])
            seed = row["seed"]
            if seed in groups[key]:
                raise ValueError("Duplicate result for the same model, metric, and seed")
            groups[key][seed] = row["value"]
    rows = []
    for (model, variant, task, metric, k), values in groups.items():
        samples = list(values.values())
        rows.append({
            "model": model, "variant": variant, "task": task, "metric": metric, "k": k,
            "planned_runs": len(REPEAT_SEEDS) + 1, "completed_runs": len(samples),
            "seed_42": values.get(42), "seed_43": values.get(43), "seed_44": values.get(44),
            "mean": mean(samples), "sample_sd": stdev(samples) if len(samples) > 1 else None,
        })
    return rows


def _difference(primary, secondary):
    joined = {(row["model"], row["task"], row["metric"], row["k"]): row for row in _primary(secondary)}
    rows = []
    for row in _primary(primary):
        key = (row["model"], row["task"], row["metric"], row["k"])
        other = joined.get(key)
        left, right = row["value"], other["value"] if other else None
        rows.append({
            "model": key[0], "task": key[1], "metric": key[2], "k": key[3],
            "movielens_1m": left, "movielens_latest_small": right,
            "difference_1m_minus_latest_small": left - right if left is not None and right is not None else None,
            "denominator_1m": row["denominator"], "denominator_latest_small": other["denominator"] if other else None,
        })
    return rows


def _cold_fallbacks(record):
    rows = []
    for scenario in record["scenarios"]:
        for trial in scenario["trials"]:
            for task in trial["tasks"]:
                outcome = trial["workloads"].get("main", {})
                for cohort, counts in outcome.get(f"{task}_diagnostics", {}).items():
                    rows.append({"dataset": record["release"], "model": trial["model"], "variant": trial["variant"],
                                 "task": task, "cohort": cohort, **counts})
    return rows


def _save_figure(directory, primary, sparse):
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK, "pdf.fonttype": 42}):
        figure = Figure(figsize=(12, 8.4), facecolor="white")
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 2)
        figure.subplots_adjust(left=.165, right=.965, top=.813, bottom=.19, wspace=.33, hspace=.58)
        figure.text(.055, .943, "MovieLens 1M recommender benchmark", fontsize=21, fontweight="bold")
        figure.text(.055, .901, "Chronological test evaluation  |  seed 42  |  one CPU thread",
                    fontsize=10, color="#52657a")
        legends = {}
        for col, (task, (metric, cutoff, direction)) in enumerate(OBJECTIVES.items()):
            label = "Rating RMSE (stars)" if task == "rating" else "Ranking NDCG@10"
            direction_label = "Lower is better" if task == "rating" else "Higher is better"
            rows = [row for row in _primary(primary) if (row["task"], row["metric"], row["k"]) == (task, metric, cutoff)
                    and row["value"] is not None]
            ordered = sorted(rows, key=lambda row: row["value"], reverse=direction == "max")
            axis = axes[0, col]
            axis.set_title(f"{'AB'[col]}   {label}", loc="left", fontweight="bold", pad=9)
            axis.set_xlabel(direction_label)
            axis.set_yticks(range(len(ordered)), [LABELS[int(row["model"][1:])] for row in ordered])
            axis.invert_yaxis()
            for y, row in enumerate(ordered):
                axis.scatter(row["value"], y, c=COLORS[int(row["model"][1:])], s=32, zorder=3)
            axis.margins(x=.14)
            axis.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))

            axis = axes[1, col]
            axis.set_title(f"{'CD'[col]}   {label} at reduced training sizes", loc="left", fontweight="bold", pad=9)
            axis.set(xlabel="Training events retained (%)", ylabel="RMSE (stars)" if col == 0 else "NDCG@10")
            axis.set_xticks(sorted(RETENTIONS))
            for index, color in enumerate(COLORS):
                by_size = {row["retention"]: row["value"] for row in sparse if row["model"] == f"M{index}"
                           and (row["task"], row["metric"], row["k"], row["cohort"]) == (task, metric, cutoff, "all")}
                if by_size:
                    points = [by_size.get(level) for level in sorted(RETENTIONS)]
                    line, = axis.plot(sorted(RETENTIONS), points, color=color, marker="o", markersize=3.5,
                                      linewidth=1.4, label=LABELS[index])
                    legends[index] = line
        for i, axis in enumerate(axes.flat):
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#aab9c7")
            axis.set_axisbelow(True)
            axis.grid(axis="x" if i < 2 else "y", color=GRID, linewidth=.65)
        if legends:
            figure.legend(handles=[legends[i] for i in sorted(legends)], loc="lower center", ncols=4,
                          frameon=False, bbox_to_anchor=(.55, .065), fontsize=8)
        figure.text(.055, .035, "The sparsity panels share warm test events, eligible users, and the 25% catalog.",
                    fontsize=8, color="#52657a")
        figure.savefig(directory / "benchmark.png", dpi=300)
        figure.savefig(directory / "benchmark.pdf", metadata={"CreationDate": None, "ModDate": None})


def aggregate(main, small, sparsity, repeats, output, figures_dir):
    targets = ((main, "main", "ml-1m"), (small, "main", "ml-latest-small"),
               (sparsity, "sparsity", "ml-1m"), (repeats, "repeats", "ml-1m"))
    records = [_load(*args) if args[0] is not None else ({}, [], {}) for args in targets]
    (primary, p_rows, frozen), (secondary, s_rows, _), (sparse, sparse_rows, a), (repeat, r_rows, b) = records
    for selection in (a, b):
        if selection and selection["selection_manifest_sha256"] != frozen["selection_manifest_sha256"]:
            raise ValueError("Primary and robustness runs require the same frozen validation selection")
    if secondary:
        policy = secondary["scenarios"][0]["workloads"]["main"]
        if not policy["rating_events"]:
            raise ValueError("The secondary rating workload is empty")
    for scenario in sparse.get("scenarios", []):
        if (scenario["workloads"]["sparsity"]["evaluation_sha256"]
                != primary["scenarios"][0]["workloads"]["sparsity"]["evaluation_sha256"]):
            raise ValueError("Sparsity cohorts differ across runs")
    for scenario in repeat.get("scenarios", []):
        if (scenario["workloads"]["main"]["evaluation_sha256"]
                != primary["scenarios"][0]["workloads"]["main"]["evaluation_sha256"]):
            raise ValueError("Repeat evaluation cohorts differ across runs")
    output.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    matched = [row for row in p_rows + sparse_rows if row["scenario"] == "sparsity"]
    write_records(output, "primary", _primary(p_rows))
    write_records(output, "cross_dataset", _difference(p_rows, s_rows))
    write_records(output, "sparsity", matched)
    write_records(output, "cold_start", [row for row in p_rows if row["scenario"] == "main" and row["cohort"] != "all"])
    write_records(output, "fallbacks", _cold_fallbacks(primary))
    write_records(output, "variability", _variability(p_rows, r_rows))
    write_records(output, "efficiency", _efficiency([record for record, _, _ in records if record]))
    hybrid_path = main.with_name("hybrid.json")
    if hybrid_path.is_file():
        contrasts = json.loads(hybrid_path.read_text())
        rows = []
        for contrast in contrasts:
            interval = contrast.pop("paired_user_bootstrap") or {}
            rows.append({**contrast, **{f"bootstrap_{key}": interval.get(key) for key in
                                        ("low", "high", "resamples", "seed", "user_clusters")}})
        write_records(output, "hybrid", rows)
    write_json(output / "manifest.json", {
        "inputs": [{"path": str(path.resolve()) if path else None, "stage": stage, "dataset": release,
                    "status": record.get("status", "not_run")}
                   for (path, stage, release), (record, _, _) in zip(targets, records, strict=True)],
        "primary_selection": frozen["selection_manifest_sha256"],
    })
    _save_figure(figures_dir, p_rows, matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    for name in ("small", "sparsity", "repeats"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    arguments = vars(parser.parse_args())
    aggregate(**arguments)
    print(arguments["output"].resolve() / "manifest.json")


if __name__ == "__main__":
    main()
