# CinePredict development instructions

## Scope and architecture

- Read `RESEARCH_SPEC.md`, `ROADMAP.md`, and `docs/experimental_protocol.md` before changing the study. Work within the phase the user authorizes and check its acceptance criteria. Record approved methodological changes in the protocol and version the corresponding configuration.
- Put reusable Python logic in `src/cinepredict/`. Keep data adapters, feature builders, estimators, and metric computation independent. Keep scripts, notebooks, the experiment runner, and the dashboard as callers of the package.
- Share canonical input schemas, split manifests, task interfaces, fallback policies, and evaluation routines across models. Keep CPU execution viable and place framework-specific dependencies in the corresponding optional requirements files.
- Use MovieLens Latest Small for development and MovieLens 1M for formal evaluation. Preserve original data and license files. Treat existing local archive and extraction paths as read-only inputs. Keep raw data, row-level derivatives, and per-run output out of Git. See `data/README.md`.

## Scientific integrity

- Generate results by executing experiments against the official data. Never fabricate, simulate as evidence, hand-edit, or hardcode results. Small synthetic fixtures are acceptable for unit tests and must stay outside benchmark outputs.
- Use the shared chronological splits and keep entire timestamp groups on one side of each cutoff. Fit with training-only information. Use strictly earlier training history for interaction-derived supervised features and leave the test set sealed during model and protocol selection.
- Use fixed, recorded seeds and compare models on the same examples, candidates, relevance rules, and resource budgets within each task. Tune on validation only. Record exclusions, failures, unavailable metrics, and fallback use with their denominators. Follow the protocol for unknown users and items.
- Preserve a resolved configuration, data and split fingerprints, code identity, package versions, hardware, seeds, and timings alongside every run. Store outputs by run ID and retain failed-run metadata. Derive summaries and figures from those run artifacts.
- Keep rating prediction and top-K ranking distinct. Compare models without presuming a winner. Qualify offline results using the data and protocol limitations, and report whether conclusions hold in the cold-start and sparsity analyses.

## Verification

- Run targeted tests for changed behavior and a development smoke run when its entry point exists. Cover format adapters, split integrity, time-aware feature construction, cold-start behavior, and metric edge cases as those components are added.
- Scope any benchmark work to the requested phase. Report the verification actually performed, the artifacts produced, and unresolved protocol decisions at the end of each phase.
