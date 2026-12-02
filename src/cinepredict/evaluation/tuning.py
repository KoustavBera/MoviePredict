"""Choose task-specific configurations on one validation workload."""

from dataclasses import dataclass

from cinepredict.models.base import Recommender

OBJECTIVES = {"rating": ("rmse", None, "min"), "ranking": ("ndcg", 10, "max")}


@dataclass
class Trial:
    model: Recommender
    record: dict
    metrics: list[dict]

    def objective(self, task: str) -> float | None:
        metric, k, _ = OBJECTIVES[task]
        return next((row["value"] for row in self.metrics
                     if (row["task"], row["cohort"], row["metric"], row["k"]) == (task, "all", metric, k)), None)


def update_winners(winners: dict[str, Trial], trial: Trial) -> None:
    for task in OBJECTIVES:
        if task == "rating" and not trial.model.supports_ratings:
            continue
        if task not in winners:
            winners[task] = trial
            continue
        current, challenger = winners[task].objective(task), trial.objective(task)
        maximize = OBJECTIVES[task][2] == "max"
        if challenger is not None and (current is None or (challenger > current if maximize else challenger < current)):
            winners[task] = trial


def selected_record(winners: dict[str, Trial]) -> dict:
    variants = {task: trial.record["variant"] for task, trial in winners.items()}
    common_variant = next(iter(variants.values())) if len(set(variants.values())) == 1 else None
    record = {
        "status": "complete", "rating_applicable": "rating" in winners, "variant": common_variant,
        "selections": {}, "timings_seconds": {},
    }
    if common_variant:
        record["timings_seconds"]["fit"] = next(iter(winners.values())).record["timings_seconds"]["fit"]
    for task, trial in winners.items():
        metric, cutoff, direction = OBJECTIVES[task]
        timings = trial.record["timings_seconds"]
        record["selections"][task] = {
            "variant": variants[task], "parameters": trial.record["parameters"], "trial": trial.record["trial"],
            "metric": metric, "k": cutoff, "direction": direction, "value": trial.objective(task),
            "fit_seconds": timings["fit"],
        }
        record["timings_seconds"][f"{task}_inference"] = timings[f"{task}_inference"]
        record[f"{task}_diagnostics"] = trial.record[f"{task}_diagnostics"]
        if "effective_rank" in trial.record:
            record["effective_rank"] = trial.record["effective_rank"]
    return record
