# CinePredict roadmap

Review each phase before starting the next. Use MovieLens Latest Small for development and MovieLens 1M for formal experiment runs after the methodology and configurations are frozen.

## Phase 1 — Research design and scaffolding

- **Deliverables** include the directory layout, environment instructions, dependency groups, data terms, research specification, experimental protocol, and development instructions.
- **Acceptance** requires the planned model and task coverage, explicit evaluation and leakage rules, a clean setup path, and Git ignore rules for local data and generated outputs.

## Phase 2 — Data foundation

- **Deliverables** include acquisition and reuse of official releases, data adapters and a common schema, source fingerprints, chronology and split manifests, and a data-quality report. Summarize interaction counts, rating and timestamp distributions, user and movie activity, and matrix density. Add an installable Python package with a reproducible command to prepare each release.
- **Acceptance** requires processing Latest Small end to end first, then validating the same path against 1M. Local inputs keep their original hashes. A repeated preparation from the same archive and configuration gives identical normalized event and split fingerprints. Tests cover both formats, encoding and schema rules, duplicate policy, equal-timestamp groups, disjoint event membership, and cutoff ordering.
- **Review** the timestamp windows, achieved proportions, metadata joins, cold-start cohort counts, and ranking eligibility before freezing the split and catalog rules. Use these structural checks to assess feasibility before model selection.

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
