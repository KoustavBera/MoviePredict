# CinePredict research specification

**Paper title**  
*Predicting User Behaviour Using Machine Learning-Based Recommendation Systems: A Comparative Study Using the MovieLens Dataset*

**Study design**  
A retrospective offline comparison using chronological holdouts. The study measures how models learn from past ratings to predict the value of later logged ratings and to rank unseen movies that a user later rates highly. The measured outcomes are proxies for preference and are conditional on the interactions MovieLens recorded.

## Research questions

| Question | Planned evidence |
| --- | --- |
| RQ1. How do the recommenders differ in predicting future explicit ratings? | RMSE and MAE on a shared holdout, with error by training-history cohort. |
| RQ2. How do the recommenders differ in ranking unseen movies users later rate highly? | NDCG@10 as the primary ranking endpoint, with Precision@K, Recall@K, Hit Rate@K, and catalog coverage. |
| RQ3. What computational trade-offs do the models exhibit on a consumer CPU? | Training, feature preparation, and inference times under a shared hardware and thread budget. |
| RQ4. How does performance change under sparse training histories and cold start? | Controlled reductions of observed training data and natural cold-start cohorts from the chronological test split. |
| RQ5. Does combining signals improve prediction or ranking? | Compare M7 with its individual components and a single model selected on validation for each task. Examine predefined component ablations. |

Treat improvements as empirical questions. Compare predictive errors and ranking results separately, including when models trade accuracy against latency or coverage.

## Data and population

- **MovieLens Latest Small** supports development, debugging, and smoke tests. **MovieLens 1M** is the primary benchmark for paper results. Run the same data interfaces on both and keep their releases and results separate. [GroupLens releases](https://grouplens.org/datasets/movielens/)
- The observation is a timestamped user–movie rating. Item metadata comes from the matching release. Available rating increments differ by release. Confirm file encoding and range against the release documentation and record schema checks in the data manifest. [Data formats and terms](data/README.md)
- The primary study uses ratings and released movie title and genre metadata under the availability rule in the protocol. Keep free-text tags, external movie data, and 1M demographics outside the primary feature set. Define any expanded-feature comparison before exposing benchmark test scores.
- MovieLens users, historical catalog coverage, and voluntary rating behavior bound the population studied. The data lack exposure logs and timestamps for when metadata became available. Offline rankings cannot establish watch behavior, recommendation uplift, or causal effects.

## Models and capabilities

M0–M7 are implemented and evaluated on frozen chronological holdouts. The experimental runner compares the tasks each variant supports. [Baseline models](docs/baseline_models.md) · [Supervised, neural, and hybrid models](docs/phase4_models.md) · [Benchmark findings](docs/benchmark.md)

| ID | Model | Planned comparative role |
| --- | --- | --- |
| M0 | Popularity baseline | Rank by training interaction counts. Predict explicit ratings with a shrinkage-adjusted item mean and use the shared fallback for unknown movies. |
| M1 | Content-based cosine similarity | Learn each user's rating-weighted profile from past movies and compare it with vectors of movie genres and title features. Evaluate top-K ranking. |
| M2 | Collaborative K-nearest neighbours | Use item similarities computed from co-ratings, with overlap controls and rating centering. Predict ratings and rank by the native scores. |
| M3 | SVD matrix factorization | Apply truncated SVD to a sparse matrix of observed, bias-centered training residuals. Unobserved residuals default to zero in this representation. Recover rating predictions and ranking scores with the fitted biases. |
| M4 | Random Forest | Regress explicit ratings from shared historical and item features. Evaluate top-K using its native scores under the common candidate policy. |
| M5 | XGBoost | Fit boosted trees using the same features and task formulation as M4 to support a direct comparison. |
| M6 | Neural Collaborative Filtering | Use user and item embeddings with a small multilayer network. Start with observed-rating regression and rank by its native scores. Any implicit-feedback variant has its own labeled training objective and sampling protocol. |
| M7 | Hybrid | Combine a small number of complementary model scores with validation-selected weights, with a rating or ranking blend where the component outputs support the task. Compare against the contributing models and predefined ablations. |

## Architecture and experiment record

- `src/cinepredict/data/` owns adapters, normalization, validation, and split manifests. A release exposes canonical rating events and movie metadata. Preserve integer IDs and epoch-second timestamps, a stable event identifier, and the dataset-specific rating scale.
- `src/cinepredict/features/` fits and transforms historical and content features given an explicit training snapshot. It supplies shared supervised feature tables to M4 and M5.
- `src/cinepredict/models/` implements a shared fitting contract, a batch rating prediction capability, and a batch candidate scoring capability. Declare capabilities per variant and send unsupported or non-finite scores to the documented fallback where applicable. The evaluator owns candidate selection and tie-breaking.
- `src/cinepredict/evaluation/` owns metrics, eligibility, coverage, cohorts, and timing boundaries. `src/cinepredict/utils/` contains shared configuration, seeding, provenance, and logging utilities as needed.
- `configs/` stores settings used to reproduce runs. `experiments/` coordinates tuning, benchmark runs, and aggregation by calling the package. `scripts/` contains thin data preparation entry points. `notebooks/` consumes prepared data and run artifacts for exploration.
- Each run emits a resolved configuration, event-split and dataset fingerprints, software and hardware details, timings, and metric records with denominators. Keep per-run artifacts under `results/<run_id>/` and route figures exported as PDF and PNG to `figures/`. Plans and acceptance criteria are in the [roadmap](ROADMAP.md).

## Interpretation and reporting

The benchmark uses a single historical cutoff pair, with possible temporal drift between periods. Results can depend on the relevance threshold, cold-start eligibility, and catalog definition. GroupLens's 1M release selects active users and the sparsity analysis uses a controlled reduction of recorded interactions. Neither yields a representative sample of the general movie-going population. Collaborative signals, engineered features, and text or genre metadata offer different information, so comparisons measure complete recommender pipelines. Record feature access per model and use common-input ablations when making a claim about algorithm choice alone.

The final research package will include dataset statistics and EDA, model comparison CSV and JSON, tuning configurations, timing and robustness summaries, reproducible logs, publication figures, model mathematics, and a Streamlit demonstration. Paper materials will document the decisions, evidence, and limitations needed for later writing. The [experimental protocol](docs/experimental_protocol.md) defines the proposed evaluation and the decisions to freeze before the benchmark.
