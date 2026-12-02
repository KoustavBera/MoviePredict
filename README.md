# CinePredict

CinePredict supports the undergraduate research paper *Predicting User Behaviour Using Machine Learning-Based Recommendation Systems: A Comparative Study Using the MovieLens Dataset*. It compares eight approaches to predicting future logged ratings and ranking unseen movies from a user's historical interactions.

Phase 1 provides the architecture, environment setup, and proposed evaluation protocol. Data preparation begins in Phase 2. See the [research specification](RESEARCH_SPEC.md), [experimental protocol](docs/experimental_protocol.md), and [roadmap](ROADMAP.md).

## Set up the environment

Use Python 3.12. Run these commands from the project root on Linux or macOS.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`, then run the same `python -m pip` commands. The core requirements cover data preparation, classical models, plotting, and testing. The ranges describe compatible installations. Formal experiment runs will archive their exact resolved versions and hardware details.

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

## Proceed to Phase 2

Install the core environment, review the split and data-quality proposals in the [protocol](docs/experimental_protocol.md), and follow the [Phase 2 acceptance criteria](ROADMAP.md#phase-2--data-foundation). Build and debug the common adapter with **MovieLens Latest Small**, then validate it against **MovieLens 1M**, the formal benchmark. Phase 2 should reuse the root-level `ml-1m.zip` and `ml-1m/` already in this workspace as local inputs. Python package entry points, dataset automation, and tests begin in Phase 2.
