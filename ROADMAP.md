# CinePredict roadmap

Review each phase before starting the next. Use MovieLens Latest Small for development and MovieLens 1M for formal experiment runs after the methodology and configurations are frozen.

## Phase 1 — Research design and scaffolding

- **Deliverables** include the directory layout, environment instructions, dependency groups, data terms, research specification, experimental protocol, and development instructions.
- **Acceptance** requires the planned model and task coverage, explicit evaluation and leakage rules, a clean setup path, and Git ignore rules for local data and generated outputs.

## Phase 2 — Data foundation

- **Status** complete. The installed preparation command ran on both official archives. It saved source hashes, chronological partitions, training-only entity features and CSR matrices, data-quality details, and dataset profiles in PDF and PNG. The same inputs and configuration reproduced the event and partition fingerprints. [Reproduction instructions](README.md#prepare-movielens-data)
- **Deliverables** include acquisition and reuse of official releases, data adapters and a common schema, source fingerprints, chronology and split manifests, and a data-quality report. Summarize interaction counts, rating and timestamp distributions, user and movie activity, and matrix density. Add an installable Python package with a reproducible command to prepare each release.
- **Acceptance** requires processing Latest Small end to end first, then validating the same path against 1M. Local inputs keep their original hashes. A repeated preparation from the same archive and configuration gives identical normalized event and split fingerprints. Tests cover both formats, encoding and schema rules, duplicate policy, equal-timestamp groups, disjoint event membership, and cutoff ordering.

| Release | Train events | Validation events | Test events | Test events from users unseen in training |
| --- | ---: | ---: | ---: | ---: |
| MovieLens Latest Small | 70,585 | 10,084 | 20,167 | 19,296 (95.7%) |
| MovieLens 1M | 700,148 | 100,020 | 200,041 | 115,137 (57.6%) |

The 1M validation window spans roughly ten days. Its test window runs from December 2000 to February 2003. Preserve separate warm-start and cold-start reporting for this split. In the two test windows, 5,147 Latest Small pairs and 137 1M pairs involve movies outside the training catalog. These structural counts include all ratings. Review the catalog rule again during the 1M training and validation pilot before freezing the benchmark protocol.

## Phase 3 — Evaluation harness and baselines

- **Status** complete. The installed validation command ran M0 through M3 on the same MovieLens Latest Small split. It saved applicable rating and ranking metrics in CSV and JSON, along with workload fingerprints, timings, cohort counts, and fallback diagnostics. [Reproduction instructions](README.md#evaluate-the-baselines) · [Model formulas](docs/baseline_models.md)
- **Verification** covered hand-computable metrics, candidate masking, fallbacks, ties, empty cohorts, and input fingerprint checks. A standalone M0 run reproduced the full run's M0 metrics and evaluation fingerprint.
- **Validation finding** All 84 validation users had a reachable positive at the 4.0 threshold. Of those, 69 were unseen in training and received the same popularity ranking from all four models. The training catalog excluded 794 positive user–movie pairs. Use the warm and cold cohort results when interpreting aggregate scores from this development split.

## Phase 4 — Supervised, neural, and hybrid models

- **Status** complete. M4–M7 ran on CPU with M0–M3 in the shared Latest Small evaluator. The run saved validation trials, task-specific selections, hybrid ablations, neural learning curves, and development holdout metrics measured after freezing the selections. [Reproduction instructions](README.md#tune-and-evaluate-all-eight-models) · [Model and feature notes](docs/phase4_models.md)
- **Verification** covered target and tied-timestamp leakage, future interactions, cold-start fallbacks, independent tuning objectives, and holdout access after selection. All 35 tests passed. The four baseline variants reproduced their Phase 3 validation metrics and workload fingerprint.
- **Development finding** The Latest Small test run scored 20,167 rating events and 116 ranking queries. Of those queries, 106 came from users unseen in training. The final results include cohort metrics because aggregate scores depend heavily on the shared cold-start fallbacks.
- **Benchmark budget** The 1M training and validation pilot completed all eight models in 393 seconds and peaked at 636 MiB. Use the resource settings frozen in the [1M pilot notes](docs/phase4_models.md#movielens-1m-resource-pilot) for Phase 5. The 1M test partition stays sealed until benchmark execution.

## Phase 5 — Benchmark and robustness studies

- **Status** complete. The 1M validation search selected configurations before the benchmark loaded the test data. All eight models completed the applicable rating and ranking tasks, with cohorts, eligibility counts, resource measurements, and separate Latest Small results. [Reproduction and findings](docs/benchmark.md)
- **Robustness** covers matched 100%, 50%, and 25% training retention, natural cold-start cohorts, hybrid component contrasts with paired user bootstrap intervals, and seed-42/43/44 variability for the stochastic fits.
- **Primary findings** KNN has the lowest 1M MAE and RMSE. Popularity leads NDCG@10 and the content model leads coverage@10. On 1M, the selected hybrid reduces to SVD. The nearest competitors and the effects of training retention are documented in the benchmark report.
- **Verification** confirmed frozen input fingerprints, common workload denominators, and complete trial logs. The CSV, JSON, PDF, and PNG outputs reproduced from a second aggregation of the saved runs.

## Phase 6 — Demonstration and research handoff

- **Research handoff** complete. The publication package includes 17 measured figures, two conceptual diagrams, nine comparative tables, editable captions and LaTeX labels, and a verified bibliography. The package records source and output checksums and can be regenerated from the saved aggregate results. [Paper handoff](PAPER_HANDOFF.md) · [Artifact inventory](paper/publication/INDEX.md)
- **Verification** covered vector PDF rendering, 320 dpi PNG export, LaTeX table compilation, and source traceability. The package contains aggregate exports and retains the official release terms in the handoff.
- **Streamlit demonstration** pending. Acceptance requires a local CPU demo with documented unknown-user behavior.
