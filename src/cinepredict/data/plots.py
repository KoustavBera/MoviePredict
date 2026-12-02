"""Render the dataset profile from aggregate Phase 2 statistics."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

from .sources import Release
from .split import PARTITIONS

INK = "#172639"
MUTED = "#485970"
GRID = "#dfe6ee"
COLORS = ("#205a86", "#a84f1e", "#17786b")
LABELS = {"ml-latest-small": "MovieLens Latest Small", "ml-1m": "MovieLens 1M"}


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=10)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#aab8c8")
    ax.tick_params(length=3, color="#aab8c8")
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)


def _chronology(ax, daily: pd.DataFrame, stats: dict) -> None:
    total = stats["dataset"]["events"]
    previous_time = stats["dataset"]["first_timestamp"]
    cumulative = 0
    for name, color in zip(PARTITIONS, COLORS):
        frame = daily[daily["partition"] == name]
        time = pd.to_datetime(np.r_[previous_time, frame["last_timestamp"].to_numpy()], unit="s")
        share = (cumulative + np.r_[0, frame["event_count"].to_numpy().cumsum()]) / total
        ax.step(time, share, where="post", color=color, label=name.title(), linewidth=1.8)
        ax.scatter(time[-1], share[-1], s=14, color=color, zorder=3)
        previous_time = int(frame["last_timestamp"].iloc[-1])
        cumulative += int(frame["event_count"].sum())
    locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, 1.06)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    _style(ax, "A   Chronological split", "Rating date (UTC)", "Cumulative share of events")


def _ratings(ax, distribution: list[dict], release: Release) -> None:
    ratings = np.arange(release.minimum_rating, 5 + release.rating_step / 2, release.rating_step)
    fractions = {row["rating"]: row["fraction"] for row in distribution}
    values = [fractions.get(rating, 0) for rating in ratings]
    ax.bar(ratings, values, width=release.rating_step * 0.72, color=COLORS[0])
    ax.set_xticks(ratings, [f"{rating:g}" for rating in ratings])
    ax.set_ylim(0, max(values) * 1.12)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    _style(ax, "B   Training rating distribution", "Rating (stars)", "Share of training events")


def _activity(ax, activity: pd.DataFrame, entity: str, panel: str) -> None:
    counts = activity.loc[activity["entity"] == entity]
    entities = counts["entities"].to_numpy()
    share_at_least = entities[::-1].cumsum()[::-1] / entities.sum()
    ax.step(counts["event_count"], share_at_least, where="pre", color=COLORS[0], linewidth=1.8)
    if len(counts) == 1:
        ax.scatter(counts["event_count"], share_at_least, color=COLORS[0], s=16)
    ax.set(xscale="log", yscale="log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:.3g}%"))
    _style(ax, f"{panel}   Training {entity} activity", f"Ratings per {entity} (log scale)",
           f"Share of {entity}s with at least x ratings")


def plot_profile(
    directory: Path, release: Release, stats: dict, daily: pd.DataFrame, activity: pd.DataFrame
) -> None:
    with mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42,
    }):
        fig = Figure(figsize=(11, 7.4), facecolor="white")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 2)
        fig.subplots_adjust(left=0.105, right=0.968, top=0.825, bottom=0.14, wspace=0.32, hspace=0.49)
        fig.text(0.105, 0.937, f"{LABELS[release.name]} dataset profile", fontsize=19, fontweight="bold")
        dataset = stats["dataset"]
        fig.text(0.105, 0.888, (
            f"{dataset['events']:,} ratings  |  {dataset['users']:,} users  |  "
            f"{dataset['rated_movies']:,} rated movies  |  {dataset['matrix_density']:.1%} observed pairs"
        ), fontsize=9.5, color=MUTED)
        _chronology(axes[0, 0], daily, stats)
        _ratings(axes[0, 1], stats["training_ratings"]["distribution"], release)
        _activity(axes[1, 0], activity, "user", "C")
        _activity(axes[1, 1], activity, "movie", "D")
        fig.text(0.105, 0.047,
                 "Source: GroupLens MovieLens. Panel A uses timestamps from all partitions. Panels B-D use training events.",
                 fontsize=8, color=MUTED)
        fig.savefig(directory / "dataset_profile.png", dpi=320)
        fig.savefig(directory / "dataset_profile.pdf", metadata={"CreationDate": None, "ModDate": None})
