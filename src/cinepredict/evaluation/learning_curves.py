"""Measure saved neural checkpoints and export validation learning curves."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from cinepredict.data.artifacts import write_json

from .metrics import rating_metrics
from .scoring import infer_ratings


def evaluate_epochs(model, cases, prior, bounds, batch_size, trial, variant) -> list[dict]:
    warm = (cases.users >= 0) & (cases.movies >= 0)
    rows = []
    try:
        for point in model.training_curve:
            model.select_epoch(point["epoch"])
            predictions, _ = infer_ratings(model, cases, prior, bounds, batch_size)
            rows.append({
                "trial": trial, "variant": variant, **point,
                "training_rmse": float(np.sqrt(point["training_mse"])),
                "validation_rmse": rating_metrics(cases.ratings, predictions)["rmse"],
                "validation_warm_rmse": rating_metrics(cases.ratings[warm], predictions[warm])["rmse"],
            })
    finally:
        model.select_epoch(model.epochs)
    return rows


def save_curves(directory: Path, rows: list[dict]) -> None:
    write_json(directory / "learning_curves.json", rows)
    with (directory / "learning_curves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    figure = Figure(figsize=(10, 4.2), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    figure.suptitle("M6 neural collaborative filtering", fontsize=15, fontweight="bold")
    variants = dict.fromkeys(row["trial"] for row in rows)
    for trial, color in zip(variants, ("#205a86", "#a84f1e", "#17786b", "#713e77") * 3, strict=False):
        points = [row for row in rows if row["trial"] == trial]
        epochs = [row["epoch"] for row in points]
        axes[0].plot(epochs, [row["training_rmse"] for row in points], color=color,
                     marker="o", markersize=3, label=f"Trial {trial}")
        axes[1].plot(epochs, [row["validation_rmse"] for row in points], color=color,
                     marker="o", markersize=3, label=f"Trial {trial}, all")
        if any(row["validation_warm_rmse"] is not None for row in points):
            axes[1].plot(epochs, [row["validation_warm_rmse"] for row in points], color=color,
                         linestyle="--", label=f"Trial {trial}, warm")
    for axis, title in zip(axes, ("Training batches", "Chronological validation"), strict=True):
        axis.set(title=title, xlabel="Epoch", ylabel="RMSE (stars)")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dfe6ee")
        axis.legend(frameon=False, fontsize=8)
    figure.savefig(directory / "learning_curves.png", dpi=250)
