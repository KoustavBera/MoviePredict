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

The 1M validation window spans roughly ten days. Its test window runs from December 2000 to February 2003. Preserve separate warm-start and cold-start reporting for this split. In the two test windows, 5,147 Latest Small pairs and 137 1M pairs involve movies outside the training catalog. These structural counts include all ratings. Phase 3 will compute threshold-based ranking eligibility and review the catalog rule before the benchmark protocol is frozen.

## Phase 3 — Evaluation harness and baselines

- **Deliverables** include the shared model and evaluation contracts, candidate definition, metrics, fallbacks, run logging, and M0 through M3. Document the mathematical formulations and important implementation choices.
- **Acceptance** requires a scripted smoke run on Latest Small. Hand-computable tests verify rating and ranking metrics, candidate masking, fallback behavior, ties, and empty cases. Independent model runs use the same split and evaluation fingerprints and emit matching output schemas. Compare on validation during development.

## Phase 4 — Supervised, neural, and hybrid models

- **Deliverables** include strict-past feature construction, shared features for M4 and M5, CPU implementations of M4 through M7, validation tuning, and mathematical notes and hybrid ablations.
- **Acceptance** requires tests for leakage from the target, tied timestamps, or future interactions, plus CPU smoke runs for all variants. M7 weights and M4–M6 configurations must be selectable without opening the benchmark test scores. A 1M training/validation pilot establishes a feasible resource budget and freezes it before benchmark runs.

## Phase 5 — Benchmark and robustness studies

- **Deliverables** include the frozen 1M benchmark, rating and ranking comparison tables in CSV and JSON, resource and variability logs, cold-start and sparsity results, and publication figures in PDF and PNG.
- **Acceptance** requires auditable test execution against frozen files and configurations. Include denominators, exclusions, seeds, selection metrics, and failures. Verify that a second aggregation of the same run artifacts reproduces the figures and tables. Interpret model differences and resource trade-offs in the report.

## Phase 6 — Demonstration and research handoff

- **Deliverables** include a Streamlit demonstration using the trained package, an experiment reproduction guide, and a paper handoff that links research questions to available results, figures, code, and methodology.
- **Acceptance** requires a local CPU demo with documented unknown-user behavior, a traceable paper handoff, and a review that the shared artifacts respect the release terms.
