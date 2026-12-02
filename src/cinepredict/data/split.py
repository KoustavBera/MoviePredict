"""Globally chronological partitions that keep equal timestamps together."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

PARTITIONS = ("train", "validation", "test")
SPLIT_RULE = "minimize_total_absolute_cumulative_count_error_earliest_ties"


def load_split_config(path: Path) -> dict[str, int]:
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    percentages = config.get("split", {})
    if not isinstance(percentages, dict) or set(percentages) != set(PARTITIONS):
        raise ValueError(f"{path}: [split] must define train, validation, and test percentages")
    _check_percentages(percentages)
    return percentages


def _check_percentages(percentages: dict[str, int]) -> None:
    if set(percentages) != set(PARTITIONS) or any(
        type(value) is not int or value <= 0 for value in percentages.values()
    ) or sum(percentages.values()) != 100:
        raise ValueError("Train, validation, and test percentages must be positive integers summing to 100")


def split_events(events: pd.DataFrame, percentages: dict[str, int]) -> dict[str, pd.DataFrame]:
    """Return nonempty slices of the sorted frame using two optimal boundaries."""
    _check_percentages(percentages)
    timestamps = events["timestamp"].to_numpy()
    if (timestamps[1:] < timestamps[:-1]).any():
        raise ValueError("Events must be ordered by timestamp")
    boundaries = np.flatnonzero(timestamps[1:] > timestamps[:-1]).astype(np.int64) + 1
    if len(boundaries) < 2:
        raise ValueError("Three distinct timestamp groups are required")
    train_target = len(events) * percentages["train"]
    validation_target = len(events) * (percentages["train"] + percentages["validation"])
    train_cost = np.abs(boundaries * 100 - train_target)
    validation_cost = np.abs(boundaries * 100 - validation_target)
    best_later_cost = np.minimum.accumulate(validation_cost[::-1])[::-1]
    # argmin takes the earliest index on ties, first for train, then for validation.
    first = int(np.argmin(train_cost[:-1] + best_later_cost[1:]))
    second = first + 1 + int(np.argmin(validation_cost[first + 1:]))
    train_end, validation_end = boundaries[[first, second]]
    return dict(zip(PARTITIONS, (
        events.iloc[:train_end],
        events.iloc[train_end:validation_end],
        events.iloc[validation_end:],
    )))
