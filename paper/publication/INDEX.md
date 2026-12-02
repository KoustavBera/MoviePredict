# CinePredict publication artifacts

The figure data and table values are extracted from completed runs. The manifest lists
[source paths and SHA-256 checksums](manifest.json). The conceptual diagrams describe the
implementation and protocol.

## Figures

| ID | Type | Figure and exports | Plot data or diagram definition | Sources |
| --- | --- | --- | --- | --- |
| F01 | measured | Chronological rating activity · [PDF](figures/F01_chronology.pdf) · [PNG](figures/F01_chronology.png) | [JSON](figure_data/F01_chronology.json) | eda_1m_daily_chronology, eda_small_daily_chronology |
| F02 | measured | Training rating distributions · [PDF](figures/F02_rating_distribution.pdf) · [PNG](figures/F02_rating_distribution.png) | [JSON](figure_data/F02_rating_distribution.json) | eda_1m_stats, eda_small_stats |
| F03 | measured | User and movie activity · [PDF](figures/F03_activity.pdf) · [PNG](figures/F03_activity.png) | [JSON](figure_data/F03_activity.json) | eda_1m_training_activity, eda_small_training_activity |
| F04 | measured | Holdout rating-event composition · [PDF](figures/F04_holdout_composition.pdf) · [PNG](figures/F04_holdout_composition.png) | [JSON](figure_data/F04_holdout_composition.json) | eda_1m_stats, eda_small_stats |
| F05 | measured | Primary rating prediction error · [PDF](figures/F05_rating_errors.pdf) · [PNG](figures/F05_rating_errors.png) | [JSON](figure_data/F05_rating_errors.json) | report_primary, main_1m_manifest |
| F06 | measured | Primary ranking metrics across cutoffs · [PDF](figures/F06_ranking_cutoffs.pdf) · [PNG](figures/F06_ranking_cutoffs.png) | [JSON](figure_data/F06_ranking_cutoffs.json) | report_primary, main_1m_manifest |
| F07 | measured | Coverage–quality trade-off · [PDF](figures/F07_coverage_quality.pdf) · [PNG](figures/F07_coverage_quality.png) | [JSON](figure_data/F07_coverage_quality.json) | report_primary, main_1m_manifest |
| F08 | measured | Comparison across MovieLens releases · [PDF](figures/F08_cross_dataset.pdf) · [PNG](figures/F08_cross_dataset.png) | [JSON](figure_data/F08_cross_dataset.json) | report_cross_dataset, main_1m_manifest, main_small_manifest |
| F09 | measured | Rating errors by training presence · [PDF](figures/F09_errors_by_cohort.pdf) · [PNG](figures/F09_errors_by_cohort.png) | [JSON](figure_data/F09_errors_by_cohort.json) | report_cold_start, main_1m_manifest |
| F10 | measured | Ranking by user training presence · [PDF](figures/F10_ranking_by_cohort.pdf) · [PNG](figures/F10_ranking_by_cohort.png) | [JSON](figure_data/F10_ranking_by_cohort.json) | report_cold_start, main_1m_manifest |
| F11 | measured | Fallback use by task · [PDF](figures/F11_fallback_rates.pdf) · [PNG](figures/F11_fallback_rates.png) | [JSON](figure_data/F11_fallback_rates.json) | report_fallbacks, main_1m_manifest |
| F12 | measured | Measured CPU cost · [PDF](figures/F12_cpu_efficiency.pdf) · [PNG](figures/F12_cpu_efficiency.png) | [JSON](figure_data/F12_cpu_efficiency.json) | report_efficiency, main_1m_manifest |
| F13 | measured | Accuracy under matched training sparsity · [PDF](figures/F13_training_sparsity.pdf) · [PNG](figures/F13_training_sparsity.png) | [JSON](figure_data/F13_training_sparsity.json) | report_sparsity, main_1m_manifest, sparsity_1m_manifest |
| F14 | measured | Variation across stochastic seeds · [PDF](figures/F14_seed_variation.pdf) · [PNG](figures/F14_seed_variation.png) | [JSON](figure_data/F14_seed_variation.json) | report_variability, main_1m_manifest, repeats_1m_manifest |
| F15 | measured | Hybrid validation weight sweep · [PDF](figures/F15_hybrid_validation.pdf) · [PNG](figures/F15_hybrid_validation.png) | [JSON](figure_data/F15_hybrid_validation.json) | validation_trials, validation_metrics, frozen_1m |
| F16 | measured | Hybrid test contrasts and uncertainty · [PDF](figures/F16_hybrid_test_contrasts.pdf) · [PNG](figures/F16_hybrid_test_contrasts.png) | [JSON](figure_data/F16_hybrid_test_contrasts.json) | report_hybrid, main_1m_manifest, frozen_1m |
| F17 | measured | Neural learning curves · [PDF](figures/F17_neural_learning.pdf) · [PNG](figures/F17_neural_learning.png) | [JSON](figure_data/F17_neural_learning.json) | validation_learning, validation_trials, validation_manifest |
| D01 | conceptual | CinePredict research architecture · [PDF](figures/D01_architecture.pdf) · [PNG](figures/D01_architecture.png) | [JSON](figure_data/D01_architecture.json) | architecture_spec, prepare_code, feature_code, evaluator_code, benchmark_code |
| D02 | conceptual | Chronological evaluation protocol · [PDF](figures/D02_methodology.pdf) · [PNG](figures/D02_methodology.png) | [JSON](figure_data/D02_methodology.json) | protocol, selection_code, benchmark_code, sparsity_code |

## Tables

| ID | Table | Formats | Sources |
| --- | --- | --- | --- |
| T01 | Dataset and split summary | [CSV](tables/T01_dataset_splits.csv) · [JSON](tables/T01_dataset_splits.json) · [TEX](tables/T01_dataset_splits.tex) | eda_1m_stats, eda_small_stats |
| T02 | Primary MovieLens 1M scores | [CSV](tables/T02_primary_scores.csv) · [JSON](tables/T02_primary_scores.json) · [TEX](tables/T02_primary_scores.tex) | report_primary, main_1m_manifest |
| T03 | Ranking quality and coverage at all cutoffs | [CSV](tables/T03_ranking_cutoffs.csv) · [JSON](tables/T03_ranking_cutoffs.json) · [TEX](tables/T03_ranking_cutoffs.tex) | report_primary, main_1m_manifest |
| T04 | Computational efficiency | [CSV](tables/T04_efficiency.csv) · [JSON](tables/T04_efficiency.json) · [TEX](tables/T04_efficiency.tex) | report_efficiency, main_1m_manifest |
| T05 | Natural cold-start accuracy | [CSV](tables/T05_cold_start.csv) · [JSON](tables/T05_cold_start.json) · [TEX](tables/T05_cold_start.tex) | report_cold_start, main_1m_manifest |
| T06 | Matched sparsity endpoints | [CSV](tables/T06_sparsity.csv) · [JSON](tables/T06_sparsity.json) · [TEX](tables/T06_sparsity.tex) | report_sparsity, main_1m_manifest, sparsity_1m_manifest |
| T07 | Repeated-seed test endpoints | [CSV](tables/T07_seed_variability.csv) · [JSON](tables/T07_seed_variability.json) · [TEX](tables/T07_seed_variability.tex) | report_variability, main_1m_manifest, repeats_1m_manifest |
| T08 | Held-out accuracy across releases | [CSV](tables/T08_cross_dataset.csv) · [JSON](tables/T08_cross_dataset.json) · [TEX](tables/T08_cross_dataset.tex) | report_cross_dataset, main_1m_manifest, main_small_manifest |
| T09 | Hybrid component and comparator contrasts | [CSV](tables/T09_hybrid_contrasts.csv) · [JSON](tables/T09_hybrid_contrasts.json) · [TEX](tables/T09_hybrid_contrasts.tex) | report_hybrid, frozen_1m |

## Captions and LaTeX labels

### F01 — Chronological rating activity

Cumulative event shares by saved partition. The date axes represent each release's own time range. LaTeX label <code>\label{fig:f01-chronology}</code>.

### F02 — Training rating distributions

Training rating frequencies divided by each release's training total, using its recorded star increments. LaTeX label <code>\label{fig:f02-rating-distribution}</code>.

### F03 — User and movie activity

At event count x, the curve shows the proportion of training users or movies with at least x recorded ratings. LaTeX label <code>\label{fig:f03-activity}</code>.

### F04 — Holdout rating-event composition

Validation and test rating events grouped by user and movie presence in the frozen training partition. LaTeX label <code>\label{fig:f04-holdout-composition}</code>.

### F05 — Primary rating prediction error

Seed-42 pooled MAE and RMSE on the 1M test partition. Each point summarizes the full rating workload. M1 supports ranking only. LaTeX label <code>\label{fig:f05-rating-errors}</code>.

### F06 — Primary ranking metrics across cutoffs

Precision, Recall, NDCG, and Hit Rate across K = 5, 10, and 20 on the shared 1M test ranking workload. LaTeX label <code>\label{fig:f06-ranking-cutoffs}</code>.

### F07 — Coverage–quality trade-off

Coverage@10 uses the training catalog and all nonempty queries. NDCG@10 averages over eligible queries. Coincident points share a label. LaTeX label <code>\label{fig:f07-coverage-quality}</code>.

### F08 — Comparison across MovieLens releases

Matched model IDs and task metrics for each release's separate test workload. Dataset and cohort contrasts are descriptive. LaTeX label <code>\label{fig:f08-cross-dataset}</code>.

### F09 — Rating errors by training presence

1M test MAE and RMSE by four mutually exclusive user/movie training-presence cohorts. Counts are events. Each panel uses its own color scale. LaTeX label <code>\label{fig:f09-errors-by-cohort}</code>.

### F10 — Ranking by user training presence

1M NDCG@10 with eligible-user counts for known and unseen cohorts. Popularity supplies the common ordering for unseen users. LaTeX label <code>\label{fig:f10-ranking-by-cohort}</code>.

### F11 — Fallback use by task

Rating divides fallback predictions by rating events. Ranking divides fallback scores by scored candidate pairs. M0 directly scores popularity. LaTeX label <code>\label{fig:f11-fallback-rates}</code>.

### F12 — Measured CPU cost

Seconds for task-specific fit and one inference pass. M7 fit is assembly time and its component costs appear separately in T04. LaTeX label <code>\label{fig:f12-cpu-efficiency}</code>.

### F13 — Accuracy under matched training sparsity

Original full-training parameters are held fixed at 25%, 50%, and 100% of events. The warm ratings and eligible ranking cohort/candidates are fixed. M3 and M7 overlap. LaTeX label <code>\label{fig:f13-training-sparsity}</code>.

### F14 — Variation across stochastic seeds

Mean and one sample standard deviation from fits with seeds 42, 43, and 44 on the same 1M test split. Dots show individual seeds. LaTeX label <code>\label{fig:f14-seed-variation}</code>.

### F15 — Hybrid validation weight sweep

Each weight was scored on 1M validation. The hollow marker shows the choice frozen before opening the test labels. LaTeX label <code>\label{fig:f15-hybrid-validation}</code>.

### F16 — Hybrid test contrasts and uncertainty

Hybrid minus comparator with paired 95% user-bootstrap percentile intervals. The axes are task-specific. The pure SVD contrast is zero under the frozen weight. LaTeX label <code>\label{fig:f16-hybrid-test-contrasts}</code>.

### F17 — Neural learning curves

Training-batch and validation RMSE from completed 1M tuning. The warm validation series requires both entities to appear in training. LaTeX label <code>\label{fig:f17-neural-learning}</code>.

### D01 — CinePredict research architecture

Conceptual module and data flow. Input, model and evaluation components reflect the repository implementation. LaTeX label <code>\label{fig:d01-architecture}</code>.

### D02 — Chronological evaluation protocol

Conceptual order of training, validation selection, frozen test scoring, and robustness experiments. Box width represents layout only. LaTeX label <code>\label{fig:d02-methodology}</code>.

### T01 — Dataset and split summary

Density uses distinct users and rated movies in each row's population. LaTeX label <code>\label{tab:dataset_splits}</code>.

### T02 — Primary MovieLens 1M scores

Seed 42. Lower MAE and RMSE are better. Coverage is a catalog share. LaTeX label <code>\label{tab:primary_scores}</code>.

### T03 — Ranking quality and coverage at all cutoffs

MovieLens 1M test. Ranking accuracy uses eligible queries and coverage uses all nonempty queries. LaTeX label <code>\label{tab:ranking_cutoffs}</code>.

### T04 — Computational efficiency

One timed pass. M7 fit measures assembly and components report the logged component fit sum. LaTeX label <code>\label{tab:efficiency}</code>.

### T05 — Natural cold-start accuracy

The four rating columns show RMSE in stars. The last two columns show NDCG@10. LaTeX label <code>\label{tab:cold_start}</code>.

### T06 — Matched sparsity endpoints

Warm rating events and ranking users/candidates are fixed. Retention is a share of original training events. LaTeX label <code>\label{tab:sparsity}</code>.

### T07 — Repeated-seed test endpoints

The standard deviation is the sample SD across three fits on the same holdout. LaTeX label <code>\label{tab:seed_variability}</code>.

### T08 — Held-out accuracy across releases

Cross-release differences are descriptive. LaTeX label <code>\label{tab:cross_dataset}</code>.

### T09 — Hybrid component and comparator contrasts

Differences are M7 minus comparator. Rating uses RMSE and ranking uses NDCG@10. Intervals use paired user resampling. LaTeX label <code>\label{tab:hybrid_contrasts}</code>.

## Source files

- report_manifest · [file](../../results/phase5-report/manifest.json) · <code>999e4937fa48</code>
- main_1m_manifest · [file](../../results/phase5-main-20261202T152041354332Z/manifest.json) · <code>7ebd1b7ac6bd</code>
- main_small_manifest · [file](../../results/phase5-main-20261202T154234772006Z/manifest.json) · <code>e96f74a924ae</code>
- sparsity_1m_manifest · [file](../../results/phase5-sparsity-20261202T153104608979Z/manifest.json) · <code>76f544c00c07</code>
- repeats_1m_manifest · [file](../../results/phase5-repeats-20261202T153530856512Z/manifest.json) · <code>f57b0879a22a</code>
- frozen_1m · [file](../../results/phase5-main-20261202T152041354332Z/frozen.json) · <code>866b5baebd6e</code>
- eda_1m_split · [file](../../results/phase2-ml-1m-20261202T112750745224Z/split_manifest.json) · <code>0ae317c4564c</code>
- frozen_small · [file](../../results/phase5-main-20261202T154234772006Z/frozen.json) · <code>87fc9f879c70</code>
- eda_small_split · [file](../../results/phase2-ml-latest-small-20261202T112651877361Z/split_manifest.json) · <code>010c37f5c37d</code>
- frozen_sparsity · [file](../../results/phase5-sparsity-20261202T153104608979Z/frozen.json) · <code>68ba890a9ddd</code>
- frozen_repeats · [file](../../results/phase5-repeats-20261202T153530856512Z/frozen.json) · <code>dcb9ab61a4be</code>
- validation_manifest · [file](../../results/phase4-validation-20261202T151321480330Z/manifest.json) · <code>ac1e67966cfd</code>
- builder_code · [file](../build_artifacts.py) · <code>fb368f7dffdc</code>
- plot_code · [file](../publication_plots.py) · <code>a69427ccb22b</code>
- eda_1m_stats · [file](../../results/phase2-ml-1m-20261202T112750745224Z/dataset_statistics.json) · <code>f6f80f15ed3f</code>
- eda_1m_daily_chronology · [file](../../results/phase2-ml-1m-20261202T112750745224Z/daily_chronology.csv) · <code>5ad3bd0daae5</code>
- eda_1m_training_activity · [file](../../results/phase2-ml-1m-20261202T112750745224Z/training_activity.csv) · <code>7c75bc228ee9</code>
- eda_small_stats · [file](../../results/phase2-ml-latest-small-20261202T112651877361Z/dataset_statistics.json) · <code>287e6a8076e4</code>
- eda_small_daily_chronology · [file](../../results/phase2-ml-latest-small-20261202T112651877361Z/daily_chronology.csv) · <code>5c834b3e30bb</code>
- eda_small_training_activity · [file](../../results/phase2-ml-latest-small-20261202T112651877361Z/training_activity.csv) · <code>79bd1277f272</code>
- report_primary · [file](../../results/phase5-report/primary.json) · <code>e72691b60bff</code>
- report_cross_dataset · [file](../../results/phase5-report/cross_dataset.json) · <code>64c16ed36ab7</code>
- report_cold_start · [file](../../results/phase5-report/cold_start.json) · <code>137aad509a14</code>
- report_fallbacks · [file](../../results/phase5-report/fallbacks.json) · <code>c4cb90cb455e</code>
- report_efficiency · [file](../../results/phase5-report/efficiency.json) · <code>bfc6fb5aeafc</code>
- report_sparsity · [file](../../results/phase5-report/sparsity.json) · <code>55901919a9c2</code>
- report_variability · [file](../../results/phase5-report/variability.json) · <code>cded566d2467</code>
- report_hybrid · [file](../../results/phase5-report/hybrid.json) · <code>0666b3b281ed</code>
- validation_trials · [file](../../results/phase4-validation-20261202T151321480330Z/tuning.json) · <code>fc26750d3418</code>
- validation_metrics · [file](../../results/phase4-validation-20261202T151321480330Z/trial_metrics.json) · <code>c120d18d885c</code>
- validation_learning · [file](../../results/phase4-validation-20261202T151321480330Z/learning_curves.json) · <code>c49b3a8c5344</code>
- architecture_spec · [file](../../RESEARCH_SPEC.md) · <code>9869e96c472f</code>
- protocol · [file](../../docs/experimental_protocol.md) · <code>c8b07da00a1f</code>
- prepare_code · [file](../../src/cinepredict/prepare.py) · <code>ea52e58ab00a</code>
- selection_code · [file](../../src/cinepredict/evaluate.py) · <code>de7295cb3d3d</code>
- benchmark_code · [file](../../src/cinepredict/benchmark.py) · <code>d45de201b50e</code>
- feature_code · [file](../../src/cinepredict/features/historical.py) · <code>b925517a2939</code>
- evaluator_code · [file](../../src/cinepredict/evaluation/scoring.py) · <code>f87c0b96fcf5</code>
- sparsity_code · [file](../../src/cinepredict/evaluation/sparsity.py) · <code>0ff0c9838a22</code>
