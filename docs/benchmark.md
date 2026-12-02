# Phase 5 benchmark protocol and reproduction

MovieLens 1M provides the primary benchmark. Latest Small provides a secondary check under the same scoring rules. The runner verifies the chronological split fingerprints and uses the frozen training snapshot for both validation and test. A run writes its exact selections, task-specific hyperparameters, comparisons, and seed plan to `frozen.json` before opening the test file.

- On 1M, search the ordered configurations in [benchmark.toml](../configs/benchmark.toml) with validation RMSE and NDCG@10. Select the best nonhybrid comparator for each task on validation. M0–M3 use their prespecified configurations. The benchmark uses the Phase 4 Latest Small validation selections for the secondary comparison.
- Score applicable rating metrics and full-catalog ranking at K = 5, 10, and 20. Apply the same 4.0 relevance threshold, original training seen-item mask, score ordering, and shared fallbacks. Report the natural availability cohorts and held-out positive exclusions.
- Fit at 100%, 50%, and 25% of the original 1M training events for the sparsity study. Use nested chronological subsets with a seed-42 BLAKE2b ordering of stable event IDs. At every level, keep the common warm rating events and rank the same eligible warm users against the 25% training catalog, masked by the full training history. Use the full-training validation settings at all levels. Density uses the number of possible cells in the original training universe.
- Use seed 42 for the primary scores. Repeat M3, M4, M6, and M7 at seeds 43 and 44. Repeat M7 through its stochastic SVD component with the content and full-sampling XGBoost components fixed. Report sample standard deviations across completed seeds. For hybrid endpoint contrasts, resample aligned users 1,000 times with seed 42 and report percentile intervals. Rating resamples pool squared errors and counts within users.
- Use one computation thread, batches of 4,096 rating events and 512 candidates, and one timed pass per task. The 1,200-second trial ceiling and 2 GiB process RSS ceiling come from Phase 4. RSS is checked using the process high-water mark. Record any trial that reaches a limit with its status and error. Report M7 assembly and component fit costs separately.

## Run the experiments

Use the directories from the two completed Phase 2 manifests. Set `prepared_1m` and `prepared_small` to their `paths.processed` values, and set `small_selection` to the completed Phase 4 validation manifest for Latest Small. With the core and CPU optional dependencies installed, run:

```sh
selection_1m="$(cinepredict-evaluate "$prepared_1m" --config configs/benchmark.toml \
  --models M0 M1 M2 M3 M4 M5 M6 M7)"
main_run="$(python -m cinepredict.benchmark "$prepared_1m" "$selection_1m" --stage main)"
sparse_run="$(python -m cinepredict.benchmark "$prepared_1m" "$selection_1m" --stage sparsity)"
repeat_run="$(python -m cinepredict.benchmark "$prepared_1m" "$selection_1m" --stage repeats)"
small_run="$(python -m cinepredict.benchmark "$prepared_small" "$small_selection" --stage main)"
python -m cinepredict.benchmark_report --main "$main_run" --small "$small_run" \
  --sparsity "$sparse_run" --repeats "$repeat_run" --output results/phase5-report \
  --figures-dir figures/phase5-report
```

Each benchmark stage saves metrics and a manifest with training counts, workload fingerprints, fallbacks, durations, CPU and software details, and trial status. The report aggregates existing artifacts so it can be regenerated without fitting models.

## Primary MovieLens 1M results

The seed-42 test evaluation covers 200,041 rating events and 1,762 ranking users with at least one reachable positive. It scores 6,277,221 candidate pairs from 1,783 users, including the queries used only for coverage. The training catalog excludes 62 held-out positive pairs.

| Model | MAE | RMSE | NDCG@10 |
| --- | ---: | ---: | ---: |
| M0 Popularity | 0.77195 | 0.97014 | **0.26186** |
| M1 Content cosine | — | — | 0.17256 |
| M2 Item KNN | **0.74998** | **0.94875** | 0.16988 |
| M3 Bias-centered SVD | 0.75330 | 0.95148 | 0.22351 |
| M4 Random Forest | 0.76060 | 0.95928 | 0.23067 |
| M5 XGBoost | 0.76070 | 0.95944 | 0.22590 |
| M6 Neural collaborative filtering | 0.75330 | 0.94937 | 0.23853 |
| M7 Hybrid | 0.75330 | 0.95148 | 0.22351 |

Popularity also led Precision@10 (0.24580), Recall@10 (0.05070), and Hit Rate@10 (0.70148). The content model reached the largest share of the catalog at 10 (27.80%). Neural collaborative filtering had the highest Recall@5 (0.02800). Item KNN took 7.12 seconds to score ratings and 174.39 seconds to score the primary ranking workload after a 12.37-second fit. Popularity completed those workloads in 0.003 and 0.749 seconds. Its fit time excludes the shared prior preparation.

The 806 eligible users absent from training had identical NDCG@10 across models (0.34082) under popularity scoring. Among the 956 eligible known users, popularity also led (0.19528). The two cohorts have different histories and held-out behavior. The common cold-start strategy cannot personalize to unavailable histories.

The 1M validation search selected zero weight on the added component for both hybrid tasks. The fitted hybrid therefore reproduces SVD on test. Against the validation-selected solo comparators, the hybrid's RMSE difference versus KNN was +0.00274 (paired 95% interval −0.00146 to +0.00793), and its NDCG@10 difference versus popularity was −0.03834 (−0.04584 to −0.03137). The hybrid contrasts are conditional on this split and the declared component families.

## Matched sparsity results

The three training sets retain 700,148, 350,074, and 175,037 events. Density in the original training universe is 3.96%, 1.98%, and 0.99%. The matched workloads hold 83,766 warm rating events and 945 eligible ranking users fixed across all levels. Their ranking universe has 3,390 movies.

KNN has the lowest matched RMSE at 100% (0.91032). Neural collaborative filtering leads at 50% (0.92898), and SVD and its identical hybrid variant lead at 25% (0.94669). KNN's matched RMSE rises to 1.00295 at 25%, an increase of 0.09263 from full training. Popularity leads matched NDCG@10 at all levels with scores of 0.19540, 0.19232, and 0.19294. The figure's SVD and hybrid lines overlap.

## Seed variability and secondary comparison

All three seeds completed for each planned stochastic model. Reported standard deviations describe variation across fits to this one split.

| Model | RMSE mean ± sample SD | NDCG@10 mean ± sample SD |
| --- | ---: | ---: |
| M3 SVD | 0.95144 ± 0.00015 | 0.22506 ± 0.00136 |
| M4 Random Forest | 0.95935 ± 0.00011 | 0.23177 ± 0.00096 |
| M6 Neural collaborative filtering | 0.94949 ± 0.00027 | 0.23299 ± 0.00509 |
| M7 Hybrid | 0.95144 ± 0.00015 | 0.22506 ± 0.00136 |

On Latest Small, Random Forest leads MAE and RMSE (0.80143 and 1.02716), and SVD leads NDCG@10 (0.26490). The secondary workload uses the same metric definitions and one CPU thread. The two releases differ in ratings scale, historical window, catalog and cohort mix. In particular, 106 of 116 Latest Small test users were absent from training, compared with 810 of 1,783 on 1M. Treat these differences as descriptive rather than attributing them to dataset size alone.

The formal validation search and all four test stages completed. The main 1M run peaked at 728.33 MiB of process RSS. The phase retains the observed-rating definition of cold start and the training-catalog policy for ranking. The 137 test ratings involving an unseen movie are included in rating evaluation through the common fallback. Cold-movie ranking is outside the primary candidate catalog.
