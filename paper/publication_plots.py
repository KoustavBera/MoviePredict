"""Matplotlib renderers for paper figures and method schematics."""

from datetime import UTC, datetime
from collections import defaultdict

import matplotlib as mpl
import matplotlib.dates as mdates
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, PercentFormatter

MODELS = {
    "M0": "Popularity", "M1": "Content cosine", "M2": "Item KNN", "M3": "SVD",
    "M4": "Random Forest", "M5": "XGBoost", "M6": "Neural CF", "M7": "Hybrid",
}
COLORS = dict(zip(MODELS, ("#33465e", "#a34278", "#a94816", "#2368a5",
                          "#5d741f", "#00796a", "#714eaa", "#b32749"), strict=True))
MARKS = dict(zip(MODELS, ("o", "s", "^", "D", "v", "P", "X", "o"), strict=True))
DATASETS = {"ml-1m": "MovieLens 1M", "ml-latest-small": "Latest Small"}
DATA_COLORS = ("#2368a5", "#a94816")
COHORTS = {
    "known_user_known_movie": "Both seen", "unknown_user_only": "User unseen",
    "unknown_movie_only": "Movie unseen", "both_unknown": "Both unseen",
}
COHORT_COLORS = ("#2368a5", "#a94816", "#329488", "#7552a6")
PARTITIONS = {"train": "Training", "validation": "Validation", "test": "Test"}
PART_COLORS = {"train": "#2368a5", "validation": "#a94816", "test": "#00796a"}
INK = "#182a3b"
SUBTLE = "#53677a"
GRID = "#dce5ed"

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": SUBTLE, "ytick.color": SUBTLE,
    "pdf.fonttype": 42, "axes.formatter.useoffset": False,
}


def _figure(title, subtitle, *, nrows=1, ncols=1, height=4.35, legend=False, left=.1, wspace=.41):
    fig = Figure(figsize=(9.1, height), facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, ncols, squeeze=False).ravel()
    fig.subplots_adjust(left=left, right=.96, top=.76 if nrows == 1 else .77,
                        bottom=.25 if legend else .18, wspace=wspace, hspace=.60)
    fig.text(.05, .94, title, fontsize=17, weight="bold", va="top")
    fig.text(.05, .865, subtitle, fontsize=9, color=SUBTLE, va="top")
    return fig, axes


def _style(ax, *, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#aabac8")
    ax.set_axisbelow(True)
    ax.tick_params(length=3)
    ax.grid(axis=grid, color=GRID, linewidth=.65)


def _panel(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=10, weight="bold", pad=8)


def _legend(fig, axis, *, cols=4, y=.05):
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, y), ncols=cols,
               frameon=False, fontsize=8, handlelength=2.25)


def _model_line(ax, model, x, y):
    ax.plot(x, y, label=f"{model} {MODELS[model]}", color=COLORS[model],
            linestyle="--" if model == "M7" else "-", linewidth=1.35, marker=MARKS[model],
            markersize=4.5 if model == "M7" else 3.6, markerfacecolor="white" if model == "M7" else COLORS[model])


def chronology(data):
    fig, axes = _figure("Ratings through time", "Daily recorded events accumulate within the saved chronological partitions.",
                        ncols=2, legend=True, left=.095, wspace=.29)
    for i, (ax, release) in enumerate(zip(axes, DATASETS, strict=True)):
        rows = [row for row in data if row["dataset"] == release]
        total = sum(row["event_count"] for row in rows)
        carry = 0
        for part, label in PARTITIONS.items():
            subset = [row for row in rows if row["partition"] == part]
            x = [datetime.fromtimestamp(row["last_timestamp"], UTC) for row in subset]
            y = (carry + np.cumsum([row["event_count"] for row in subset])) / total
            ax.step(x, y, where="post", color=PART_COLORS[part], label=label, linewidth=1.65)
            ax.scatter(x[-1], y[-1], s=15, color=PART_COLORS[part], zorder=3)
            carry += sum(row["event_count"] for row in subset)
        _panel(ax, "AB"[i], DATASETS[release])
        locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set(xlabel="Rating date (UTC)", ylabel="Cumulative share", ylim=(0, 1.05))
        _style(ax)
    _legend(fig, axes[0], cols=3)
    return fig


def distribution(data):
    fig, axes = _figure("Training rating distributions",
                        "Each bar is the share of that release's training ratings at its recorded star value.",
                        ncols=2, left=.095, wspace=.28)
    for i, (ax, release) in enumerate(zip(axes, DATASETS, strict=True)):
        subset = [row for row in data if row["dataset"] == release]
        ratings = [row["rating"] for row in subset]
        ax.bar(ratings, [row["fraction"] for row in subset], width=.33, color=DATA_COLORS[i])
        ax.set_xticks(ratings, [f"{rating:g}" for rating in ratings])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set(xlim=(.17, 5.33), ylim=(0, .40), xlabel="Rating (stars)", ylabel="Share of training ratings")
        _panel(ax, "AB"[i], DATASETS[release])
        _style(ax)
    return fig


def activity(data):
    fig, axes = _figure("Training activity is concentrated",
                        "Complementary cumulative distributions for observed users and movies. Both axes use log scales.",
                        ncols=2, legend=True, left=.105, wspace=.29)
    for i, (ax, entity) in enumerate(zip(axes, ("user", "movie"), strict=True)):
        for j, (release, name) in enumerate(DATASETS.items()):
            rows = sorted((r for r in data if r["dataset"] == release and r["entity"] == entity),
                          key=lambda r: r["event_count"])
            counts = np.array([r["entities"] for r in rows])
            fraction = np.cumsum(counts[::-1])[::-1] / counts.sum()
            ax.step([r["event_count"] for r in rows], fraction, where="pre", label=name,
                    color=DATA_COLORS[j], linewidth=1.45)
        ax.set(xscale="log", yscale="log", xlabel=f"Ratings per {entity}",
               ylabel=f"Share of {entity}s with at least x ratings")
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v * 100:g}%"))
        _panel(ax, "AB"[i], f"{entity.title()} activity")
        _style(ax)
    _legend(fig, axes[0], cols=2)
    return fig


def holdout_composition(data):
    fig, (ax,) = _figure("Training presence across holdout windows",
                         "Shares of rating events. Presence is defined using the original training partition.",
                         left=.255, legend=True)
    groups = list(dict.fromkeys((r["dataset"], r["partition"]) for r in data))
    offsets = np.zeros(len(groups))
    for (key, label), color in zip(COHORTS.items(), COHORT_COLORS, strict=True):
        values = [next(r["fraction"] for r in data if (r["dataset"], r["partition"], r["cohort"]) == (*group, key))
                  for group in groups]
        ax.barh(range(len(groups)), values, left=offsets, label=label, color=color, height=.58)
        offsets += values
    ax.set_yticks(range(len(groups)), [f"{DATASETS[d]} · {PARTITIONS[p]}" for d, p in groups])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlim=(0, 1), xlabel="Share of holdout rating events")
    _style(ax, grid="x")
    _legend(fig, ax)
    return fig


def rating_errors(data):
    fig, axes = _figure("MovieLens 1M rating prediction error",
                        "Observed test ratings pooled by event. Smaller errors are better. M1 supplies ranking scores.",
                        ncols=2, left=.205, wspace=.55)
    for i, (ax, metric) in enumerate(zip(axes, ("mae", "rmse"), strict=True)):
        rows = sorted((r for r in data if r["metric"] == metric), key=lambda r: r["value"])
        for j, row in enumerate(rows):
            ax.scatter(row["value"], j, c=COLORS[row["model"]], s=32, zorder=3)
            ax.annotate(f'{row["value"]:.6f}', (row["value"], j), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8)
        spread = rows[-1]["value"] - rows[0]["value"]
        ax.set(xlim=(rows[0]["value"] - .18 * spread, rows[-1]["value"] + .62 * spread),
               xlabel="Error (stars)", ylim=(len(rows) - .52, -.48))
        ax.set_yticks(range(len(rows)), [f'{r["model"]} {MODELS[r["model"]]}' if i == 0 else r["model"] for r in rows])
        _panel(ax, "AB"[i], metric.upper())
        _style(ax, grid="x")
    return fig


def rank_cutoffs(data):
    fig, axes = _figure("Ranking quality across cutoffs", "MovieLens 1M test set. The same eligible users and candidates are scored by every model.",
                        nrows=2, ncols=2, height=6.35, legend=True, wspace=.28)
    for i, (ax, metric, label) in enumerate(zip(axes, ("precision", "recall", "ndcg", "hit_rate"),
                                               ("Precision", "Recall", "NDCG", "Hit rate"), strict=True)):
        for model in MODELS:
            rows = sorted((r for r in data if r["model"] == model and r["metric"] == metric), key=lambda r: r["k"])
            _model_line(ax, model, [r["k"] for r in rows], [r["value"] for r in rows])
        ax.set(xticks=(5, 10, 20), xlabel="Cutoff K", ylabel=label)
        _panel(ax, "ABCD"[i], label)
        _style(ax)
    _legend(fig, axes[0], y=.055)
    return fig


def coverage(data):
    fig, (ax,) = _figure("Catalog coverage and ranking quality",
                         "MovieLens 1M at K = 10. Coverage uses all nonempty queries. NDCG uses eligible queries.",
                         left=.11)
    points = defaultdict(list)
    for row in data:
        points[(row["coverage"], row["ndcg"])].append(row["model"])
    offsets = {"M0": (8, 4), "M1": (-8, 9), "M2": (5, -12), "M3": (9, -12),
               "M4": (-7, 10), "M5": (9, 1), "M6": (8, 7)}
    for (x, y), group in points.items():
        model = group[0]
        dx, dy = offsets.get(model, (8, 4))
        ax.scatter(x, y, c=COLORS[model], marker=MARKS[model], s=40, zorder=3)
        ax.annotate(" / ".join(group), (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx > 0 else "right", va="center", fontsize=8, weight="bold")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlabel="Training catalog coverage@10", ylabel="NDCG@10")
    ax.margins(x=.16, y=.20)
    _style(ax)
    return fig


def cross_dataset(data):
    fig, axes = _figure("Model results across the two releases",
                        "Full held-out evaluation for each release. The datasets differ in catalog, rating scale, and cohort mix.",
                        ncols=2, left=.205, wspace=.50, legend=True, height=4.65)
    for i, (ax, metric, title) in enumerate(zip(axes, ("rmse", "ndcg"), ("RMSE (stars)", "NDCG@10"), strict=True)):
        rows = [r for r in data if r["metric"] == metric]
        for j, row in enumerate(rows):
            a, b = row["movielens_1m"], row["movielens_latest_small"]
            ax.plot([a, b], [j, j], color="#bdcad6", linewidth=1.2, zorder=1)
            ax.scatter(a, j, label="MovieLens 1M" if j == 0 else None, color=DATA_COLORS[0], s=28, zorder=2)
            ax.scatter(b, j, label="Latest Small" if j == 0 else None, color=DATA_COLORS[1], marker="D", s=25, zorder=2)
        ax.set_yticks(range(len(rows)), [f'{r["model"]} {MODELS[r["model"]]}' if i == 0 else r["model"] for r in rows])
        ax.set(ylim=(len(rows) - .5, -.5), xlabel=title)
        ax.margins(x=.13)
        _panel(ax, "AB"[i], title)
        _style(ax, grid="x")
    _legend(fig, axes[0], cols=2)
    return fig


def cohort_errors(data):
    fig, axes = _figure("Prediction error by training presence",
                        "MovieLens 1M test ratings. Column counts are rating events. Darker cells indicate larger errors.",
                        ncols=2, height=4.6, left=.19, wspace=.35)
    models = [m for m in MODELS if m != "M1"]
    for i, (ax, metric) in enumerate(zip(axes, ("mae", "rmse"), strict=True)):
        rows = {(r["model"], r["cohort"]): r for r in data if r["metric"] == metric}
        matrix = np.array([[rows[m, c]["value"] for c in COHORTS] for m in models])
        color = ax.pcolormesh(matrix, cmap="Blues", shading="flat", edgecolors="white", linewidth=.8)
        for (row, col), val in np.ndenumerate(matrix):
            ax.text(col + .5, row + .5, f"{val:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if color.norm(val) > .59 else INK)
        names = [f'{label}\n{rows[models[0], key]["denominator"]:,}' for key, label in COHORTS.items()]
        ax.set_xticks(np.arange(4) + .5, names, fontsize=7)
        ax.set_yticks(np.arange(len(models)) + .5,
                      [f"{m} {MODELS[m]}" if i == 0 else m for m in models], fontsize=8)
        ax.set(ylim=(len(models), 0))
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        _panel(ax, "AB"[i], metric.upper() + " (stars)")
    return fig


def cohort_ranking(data):
    fig, (ax,) = _figure("Ranking for known and unseen users",
                         "MovieLens 1M NDCG@10. Unseen users share the popularity ranking under the fallback policy.",
                         left=.23, legend=True, height=4.7)
    for i, (cohort, name) in enumerate((("known_user", "Known user"), ("unknown_user", "Unseen user"))):
        values = {r["model"]: r for r in data if r["cohort"] == cohort}
        n = values["M0"]["users"]
        ax.scatter([values[m]["value"] for m in MODELS], np.arange(len(MODELS)) + (-.14 if i == 0 else .14),
                   color=DATA_COLORS[i], marker=("o", "D")[i], label=f"{name} ({n:,})", s=32, zorder=2)
    ax.set_yticks(range(len(MODELS)), [f"{m} {label}" for m, label in MODELS.items()])
    ax.set(ylim=(len(MODELS) - .5, -.5), xlim=(0, .386), xlabel="NDCG@10")
    _style(ax, grid="x")
    _legend(fig, ax, cols=2)
    return fig


def fallbacks(data):
    fig, axes = _figure("Reliance on evaluator fallbacks",
                        "MovieLens 1M test workload. The two panels use different denominators.",
                        ncols=2, left=.195, wspace=.48, height=4.65)
    for i, (ax, task, field, label) in enumerate(zip(axes, ("rating", "ranking"),
                ("fallback_rate", "fallback_candidate_rate"), ("Rating events", "Ranking candidates"), strict=True)):
        rows = [r for r in data if r["task"] == task]
        ax.barh(range(len(rows)), [r[field] for r in rows], color=[COLORS[r["model"]] for r in rows], height=.56)
        for j, row in enumerate(rows):
            ax.annotate(f"{row[field]:.1%}", (row[field], j), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7.5)
        ax.set_yticks(range(len(rows)), [f'{r["model"]} {MODELS[r["model"]]}' if i == 0 else r["model"] for r in rows])
        ax.set(xlim=(0, 1.13), ylim=(len(rows) - .5, -.5), xlabel="Share receiving a fallback")
        ax.xaxis.set_major_locator(FixedLocator([0, .25, .5, .75, 1]))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        _panel(ax, "AB"[i], label)
        _style(ax, grid="x")
    return fig


def efficiency(data):
    fig, axes = _figure("CPU cost by task and model",
                        "MovieLens 1M, seed 42, one thread. Fit excludes shared preparation. M7 fit is assembly time.",
                        ncols=3, height=4.75, left=.196, wspace=.44, legend=True)
    for i, (ax, field, title) in enumerate(zip(axes,
                ("fit_seconds", "inference_seconds", "inference_seconds"),
                ("Model fit", "Rating inference", "Ranking inference"), strict=True)):
        for j, (task, marker, color) in enumerate((("rating", "o", DATA_COLORS[0]), ("ranking", "D", DATA_COLORS[1]))):
            if i and task != ("rating", "ranking")[i - 1]:
                continue
            rows = [r for r in data if r["task"] == task and r[field] is not None]
            ax.scatter([r[field] for r in rows], [list(MODELS).index(r["model"]) + ((-.14, .14)[j] if i == 0 else 0) for r in rows],
                       color=color, marker=marker, s=27, label=task.title(), zorder=2)
        ax.set_yticks(range(len(MODELS)), [f"{m} {label}" if i == 0 else m for m, label in MODELS.items()])
        ax.set(xscale="log", ylim=(len(MODELS) - .5, -.5), xlabel="Seconds (log scale)")
        _panel(ax, "ABC"[i], title)
        _style(ax, grid="x")
    _legend(fig, axes[0], cols=2)
    return fig


def sparsity(data):
    fig, axes = _figure("Accuracy under training sparsity",
                        "MovieLens 1M. All levels share the warm test cohort, 25% catalog, and original seen-item mask.",
                        ncols=2, height=4.6, legend=True, wspace=.30)
    for i, (ax, metric, label) in enumerate(zip(axes, ("rmse", "ndcg"), ("RMSE (stars)", "NDCG@10"), strict=True)):
        for model in MODELS:
            rows = sorted((r for r in data if r["model"] == model and r["metric"] == metric),
                          key=lambda r: r["retention"])
            if rows:
                _model_line(ax, model, [r["retention"] for r in rows], [r["value"] for r in rows])
        ax.set(xticks=(25, 50, 100), xlabel="Training events retained (%)", ylabel=label)
        _panel(ax, "AB"[i], label)
        _style(ax)
    _legend(fig, axes[1], y=.035)
    return fig


def variability(data):
    fig, axes = _figure("Score variability across stochastic fits",
                        "MovieLens 1M test set. Diamonds show the mean, bars show ±1 sample SD, and dots show individual seeds.",
                        ncols=2, height=4.4, left=.23, wspace=.42)
    for i, (ax, metric, label) in enumerate(zip(axes, ("rmse", "ndcg"), ("RMSE (stars)", "NDCG@10"), strict=True)):
        rows = [r for r in data if r["metric"] == metric]
        for j, row in enumerate(rows):
            ax.errorbar(row["mean"], j, xerr=row["sample_sd"], fmt="D", markersize=4.5,
                        color=COLORS[row["model"]], capsize=3, linewidth=1.25)
            points = [row[f"seed_{seed}"] for seed in (42, 43, 44)]
            ax.scatter(points, [j - .15, j - .23, j - .31], color=COLORS[row["model"]], s=14, alpha=.77)
        ax.set_yticks(range(len(rows)), [f'{r["model"]} {MODELS[r["model"]]}' if not i else r["model"] for r in rows])
        ax.set(ylim=(len(rows) - .46, -.52), xlabel=label)
        _panel(ax, "AB"[i], label)
        ax.margins(x=.16)
        _style(ax, grid="x")
    return fig


def weight_sweep(data):
    fig, axes = _figure("Hybrid weight selection on validation",
                        "MovieLens 1M validation only. Outlined markers identify the weight frozen for each test task.",
                        ncols=2, wspace=.30)
    for i, (ax, task, label) in enumerate(zip(axes, ("rating", "ranking"), ("RMSE (stars)", "NDCG@10"), strict=True)):
        subset = sorted((r for r in data if r["task"] == task), key=lambda r: r["weight"])
        ax.plot([r["weight"] for r in subset], [r["value"] for r in subset], marker="o", markersize=4,
                linewidth=1.45, color=DATA_COLORS[i])
        chosen = next(r for r in subset if r["selected"])
        ax.scatter(chosen["weight"], chosen["value"], s=75, facecolors="white", edgecolors=DATA_COLORS[i],
                   zorder=4, linewidth=1.7)
        ax.set(xlabel=f"Weight on {'XGBoost' if i == 0 else 'content cosine'}", ylabel=label,
               xticks=[r["weight"] for r in subset])
        _panel(ax, "AB"[i], label)
        _style(ax)
    return fig


def contrasts(data):
    fig, axes = _figure("Hybrid contrasts on the held-out benchmark",
                        "MovieLens 1M. Points are hybrid minus comparator. Bars show paired 95% user-bootstrap intervals.",
                        ncols=2, left=.28, wspace=.55)
    labels = ("Validation-selected", "Pure SVD", "Other pure component")
    for i, (ax, task, xlabel) in enumerate(zip(axes, ("rating", "ranking"),
                                               ("Difference in RMSE (stars)", "Difference in NDCG@10"), strict=True)):
        rows = [r for r in data if r["task"] == task]
        ax.axvline(0, color="#7b8794", linestyle="--", linewidth=1.0)
        for j, row in enumerate(rows):
            a, b = row["bootstrap_low"], row["bootstrap_high"]
            if a is not None and b is not None:
                ax.hlines(j, a, b, color=DATA_COLORS[i], linewidth=1.5)
                ax.plot([a, b], [j, j], marker="|", linestyle="none", color=DATA_COLORS[i])
            ax.scatter(row["hybrid_minus_comparator"], j, color=DATA_COLORS[i], s=29, zorder=3)
        ax.set_yticks(range(len(rows)), [f'{label} ({row["comparator"]})' if not i else row["comparator"]
                                       for label, row in zip(labels, rows, strict=True)])
        ax.set(ylim=(len(rows) - .45, -.55), xlabel=xlabel)
        ax.margins(x=.14)
        _panel(ax, "AB"[i], "Rating" if i == 0 else "Ranking")
        _style(ax, grid="x")
    return fig


def learning(data):
    fig, axes = _figure("Neural collaborative filtering learning curves",
                        "MovieLens 1M tuning trials. Dashed validation lines use warm user–movie pairs.",
                        ncols=2, height=4.65, legend=True, wspace=.30)
    for trial, color in zip(sorted({r["trial"] for r in data}), DATA_COLORS, strict=True):
        rows = sorted((r for r in data if r["trial"] == trial), key=lambda r: r["epoch"])
        epochs = [r["epoch"] for r in rows]
        axes[0].plot(epochs, [r["training_rmse"] for r in rows], color=color, marker="o", markersize=3)
        for name, style, scope in (("validation_rmse", "-", "all"), ("validation_warm_rmse", "--", "warm")):
            axes[1].plot(epochs, [r[name] for r in rows], color=color, linestyle=style, marker="o",
                         markersize=3, label=f"Trial {trial}, {scope}")
    for i, ax in enumerate(axes):
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        ax.set(xlabel="Epoch", ylabel="RMSE (stars)")
        _panel(ax, "AB"[i], ("Training batches", "Chronological validation")[i])
        _style(ax)
    _legend(fig, axes[1], cols=4)
    return fig


def schematic(data):
    fig = Figure(figsize=(9.1, 5.25), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.05, .946, data["title"], fontsize=17, weight="bold", va="top")
    ax.text(.05, .869, data["subtitle"], fontsize=9, color=SUBTLE, va="top")
    for arrow in data["arrows"]:
        ax.annotate("", xy=arrow[1], xytext=arrow[0],
                    arrowprops={"arrowstyle": "-|>", "color": "#627d94", "linewidth": 1.35,
                                "shrinkA": 0, "shrinkB": 0, "mutation_scale": 12}, zorder=1)
    for x, y, w, h, title, lines, color in data["boxes"]:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.01",
                               linewidth=.8, edgecolor=color, facecolor="#f6f9fb", zorder=2)
        ax.add_patch(patch)
        ax.text(x + .011, y + h - .023, title, fontsize=9.5, color=color, weight="bold", va="top", zorder=3)
        ax.text(x + .011, y + h - .067, "\n".join(lines), fontsize=7.7, va="top",
                linespacing=1.44, zorder=3)
    return fig
