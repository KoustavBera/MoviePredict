# CinePredict

CinePredict supports the undergraduate research paper *Predicting User Behaviour Using Machine Learning-Based Recommendation Systems: A Comparative Study Using the MovieLens Dataset*. It compares eight approaches to predicting future logged ratings and ranking unseen movies from a user's historical interactions.

The project provides reproducible data preparation for both MovieLens releases, eight recommenders, validation-based model selection, and the formal MovieLens 1M benchmark. See the [research specification](RESEARCH_SPEC.md), [experimental protocol](docs/experimental_protocol.md), and [roadmap](ROADMAP.md).

## Set up the environment

Use Python 3.12. Run these commands from the project root on Linux or macOS.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`, then run the same `python -m pip` commands. The requirements install CinePredict in editable mode and include dependencies for data preparation, classical models, plotting, and testing. Formal experiment runs will archive their exact resolved versions and hardware details.

Install each optional dependency when you reach its implementation phase.

- M5 (XGBoost) uses `python -m pip install -r requirements/xgboost.txt`. For this study, run the estimator on CPU. [XGBoost installation guide](https://xgboost.readthedocs.io/en/release_3.0.0/install.html)
- M6 (PyTorch) uses `python -m pip install -r requirements/torch.txt --index-url https://download.pytorch.org/whl/cpu` on Linux or Windows platforms with CPU wheels. On macOS, use `python -m pip install -r requirements/torch.txt`. Check supported combinations in the [official PyTorch installer](https://pytorch.org/get-started/locally/).
- The dashboard uses `python -m pip install -r requirements/dashboard.txt`.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/cinepredict/` | Reusable Python package for data adapters and splits, features, models, evaluation, and shared utilities. |
| `configs/`, `experiments/`, `scripts/` | Versioned experiment settings, the experiment runner, and data preparation entry points. |
| `data/raw/`, `data/processed/` | Local source datasets and reproducible derivatives. See the [data guide](data/README.md). |
| `notebooks/`, `tests/` | Exploratory analysis and automated checks. |
| `results/`, `figures/` | Local run artifacts and publication figure exports. |
| `dashboard/`, `paper/` | Future Streamlit demonstration and paper notes. |
| `docs/` | Evaluation protocol and, in later phases, mathematical and methodological notes. |

## Prepare MovieLens data

Run these commands from the project root in the activated environment.

```sh
cinepredict-prepare ml-latest-small
cinepredict-prepare ml-1m
python -m pytest
```

The command reuses official ZIP files already in `data/raw/` or at the project root and downloads missing releases to `data/raw/`. Use `--archive /path/to/release.zip` to select a local copy explicitly. The default [split configuration](configs/data.toml) targets 70:10:20 by event count, with entire equal-timestamp groups kept together. Use `--config` to supply another TOML file.

Each command prints its run manifest path. The manifest identifies the processed splits, training-only features, sparse matrices, statistics, and publication figures for that run. [Data and artifact guide](data/README.md)

## Evaluate the baselines

Pass the `paths.processed` directory from a completed MovieLens Latest Small preparation manifest. This command uses the Phase 2 train and validation files and checks their fingerprints against the split manifest.

```sh
cinepredict-evaluate "data/processed/ml-latest-small/your-phase-2-run-directory"
```

The default runs M0–M3 using [configs/baselines.toml](configs/baselines.toml). Use `--models M0` for a standalone baseline run or `--config` to provide settings explicitly. The command prints a manifest under `results/<run_id>/`. That directory includes `metrics.csv`, `metrics.json`, and the exact TOML input. The manifest records the resolved model parameters, split and evaluation fingerprints, fallback and eligibility counts, and fit and inference timings. [Baseline model formulas and timing details](docs/baseline_models.md)

## Tune and evaluate all eight models

Install XGBoost and CPU PyTorch as described in the setup section. Pass the completed MovieLens Latest Small preparation directory to the same evaluation command.

```sh
cinepredict-evaluate "data/processed/ml-latest-small/your-phase-2-run-directory" \
  --config configs/phase4.toml --models M0 M1 M2 M3 M4 M5 M6 M7 --development-test
```

`metrics.csv` and `metrics.json` contain the selected validation variant for each task. `trial_metrics.json` and `tuning.json` keep all trials and hybrid ablations. The M6 run saves `learning_curves.csv`, `learning_curves.json`, and `learning_curves.png`. With `--development-test`, the command saves the selections before loading the Latest Small test file and writes `test_metrics.csv` and `test_metrics.json` separately. Selecting M7 also fits and evaluates the M1, M3, and M5 components it needs. [Phase 4 feature engineering, models, and tuning](docs/phase4_models.md)

## Run the formal benchmark

The Phase 5 runbook gives the commands for the 1M validation search, frozen test scoring, matched sparsity analysis, repeated seeds, and the Latest Small comparison. It also describes how to regenerate the CSV and JSON tables and the publication figure from finished runs. [Benchmark protocol and reproduction commands](docs/benchmark.md)

## Prepare the paper

The handoff connects the study objectives and methods to measured results, limitations, and reproducibility commands. The publication inventory lists the vector figures, high-resolution PNGs, and LaTeX table fragments. [Paper handoff](PAPER_HANDOFF.md) · [Publication inventory](paper/publication/INDEX.md)
