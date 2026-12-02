# CinePredict paper handoff

**Working title**  
*Predicting User Behaviour Using Machine Learning-Based Recommendation Systems: A Comparative Study Using the MovieLens Dataset*

**Study design**  
Retrospective offline evaluation of eight recommender pipelines. MovieLens 1M is the primary benchmark and Latest Small is a secondary comparison. The analysis measures the value of future logged ratings and the ranking of unseen movies later rated highly. These are observed preference proxies.

The [publication inventory](paper/publication/INDEX.md) contains captions, LaTeX labels, and individual figure and table exports. Its [provenance manifest](paper/publication/manifest.json) records the SHA-256 hashes of the saved sources and generated outputs. Each measured figure has a JSON snapshot of the exact plotted values. The diagrams describe the implemented system and protocol.

## Research objectives

| Objective | Endpoint and evidence |
| --- | --- |
| RQ1. Compare explicit-rating prediction | Held-out MAE and RMSE by model and training-presence cohort. [T02](paper/publication/tables/T02_primary_scores.tex) · [T05](paper/publication/tables/T05_cold_start.tex) |
| RQ2. Compare top-K recommendation quality | Primary endpoint NDCG@10, supported by Precision, Recall, Hit Rate, and catalog coverage at K = 5, 10, 20. [T03](paper/publication/tables/T03_ranking_cutoffs.tex) |
| RQ3. Compare CPU cost | Wall-clock fit and inference times with a common workload and one computation thread. [T04](paper/publication/tables/T04_efficiency.tex) · [Raw efficiency records](results/phase5-report/efficiency.json) |
| RQ4. Examine sparsity, cold start, and fit variability | Three matched retention levels, four natural rating cohorts, two ranking cohorts, and three seeds for the selected stochastic pipelines. [T05](paper/publication/tables/T05_cold_start.tex) · [T06](paper/publication/tables/T06_sparsity.tex) · [T07](paper/publication/tables/T07_seed_variability.tex) |
| RQ5. Test the hybrid against its components | Validation weight sweep, test comparison with the validation-selected single models, pure-component ablations, and paired bootstrap intervals. [T09](paper/publication/tables/T09_hybrid_contrasts.tex) · [Frozen choices](results/phase5-main-20261202T152041354332Z/frozen.json) |

## Datasets and methodology

| Release | Ratings | Users | Rated movies | Rating values | Train / validation / test |
| --- | ---: | ---: | ---: | --- | --- |
| MovieLens 1M | 1,000,209 | 6,040 | 3,706 | 1–5 in whole stars | 700,148 / 100,020 / 200,041 |
| MovieLens Latest Small | 100,836 | 610 | 9,724 | 0.5–5 in half stars | 70,585 / 10,084 / 20,167 |

The movie count is the distinct number of movies with observed ratings. Movie metadata provides title and genres for the permitted training catalog. The 1M validation window spans about ten days in November–December 2000. Its test window runs from December 2000 to February 2003. Latest Small covers a different historical period and supports the separate development comparison. Cite the official release documentation for data formats and the saved statistics for these processed counts and dates. [Dataset table](paper/publication/tables/T01_dataset_splits.csv) · [1M statistics](results/phase2-ml-1m-20261202T112750745224Z/dataset_statistics.json) · [Latest Small statistics](results/phase2-ml-latest-small-20261202T112651877361Z/dataset_statistics.json) · [GroupLens 1M README](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) · [GroupLens Latest Small README](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html)

1. **Chronological split.** Sort timestamped ratings globally. Choose the group-preserving boundaries nearest 70% and 80% of events under the sum of absolute cumulative count errors. Preserve equal-timestamp groups. The run records archive, partition, candidate-workload, and configuration fingerprints. [Data preparation](src/cinepredict/data/split.py) · [Protocol](docs/experimental_protocol.md)
2. **Training snapshot and validation.** Build histories, catalog, encodings, fitted features, and model parameters from training only. For each supervised training event, derive historical aggregates from timestamps strictly earlier than its timestamp. Fit M4 and M5 on the same feature table. Choose applicable configurations by validation RMSE or NDCG@10 and record the selections before opening test labels. Use the original training partition for test fitting. [Strict-past features](src/cinepredict/features/historical.py) · [Validation search manifest](results/phase4-validation-20261202T151321480330Z/manifest.json) · [Frozen test selections](results/phase5-main-20261202T152041354332Z/frozen.json)
3. **Rating task.** Predict future observed ratings, including cold-start cases. Clip predictions to the release scale. Use a shrunk movie mean for unsupported scores with a known movie, then a shrunk user mean for an unknown movie with a known user, and the global training mean with both entities unseen. Aggregate errors over events. [Scoring code](src/cinepredict/evaluation/scoring.py) · [Cohort records](results/phase5-report/cold_start.json)
4. **Ranking task.** Start with the full training catalog and remove each user's training-rated movies. Label a unique reachable movie relevant when a held-out rating is at least 4.0. Score full candidate sets with a common fallback to popularity for unsupported scores and break exact ties by movie ID. Average accuracy over users with a reachable positive. Use all nonempty candidate queries for coverage. [Workload construction](src/cinepredict/evaluation/workload.py) · [1M workload and diagnostics](results/phase5-main-20261202T152041354332Z/manifest.json)
5. **Robustness and timing.** Use nested training subsets ordered by a seed-42 hash of stable event IDs. Fit each retention level from scratch using full-training validation parameters. Compare on the shared warm rating cohort and the eligible ranking users with the 25% catalog and original seen-item mask. Repeat M3, M4, M6, and M7 at seeds 42, 43, and 44. Benchmark one CPU thread with one timed inference pass per task. Report model fit separately from shared preparation and disclose the hybrid component fit cost. [Sparsity runs](results/phase5-sparsity-20261202T153104608979Z/manifest.json) · [Repeated-seed runs](results/phase5-repeats-20261202T153530856512Z/manifest.json) · [Resource settings](configs/benchmark.toml)

## Mathematical foundations and implementation

For rating events \(j=1,\ldots,n\), let \(e_j=\hat r_j-r_j\). The pooled metrics are \(\operatorname{MAE}=n^{-1}\sum_j |e_j|\) and \(\operatorname{RMSE}=\sqrt{n^{-1}\sum_j e_j^2}\). At cutoff \(K\), let \(h_u\) be hits and \(R_u\) be reachable relevant movies for eligible user \(u\). Precision is \(h_u/K\), recall is \(h_u/R_u\), and hit rate is the mean of \(\mathbb{1}[h_u>0]\). With binary relevance, DCG is \(\sum_{j=1}^{K}\mathrm{rel}_{uj}/\log_2(j+1)\). NDCG divides DCG by its ideal value for \(\min(K,R_u)\) relevant movies, then averages across users. Coverage is the size of the union of recommended movies divided by the training catalog size. [Metric implementation](src/cinepredict/evaluation/metrics.py) · [Evaluator](src/cinepredict/evaluation/scoring.py)

| Model | Implemented scoring principle |
| --- | --- |
| M0 Popularity | Rank by training rating count. Rating predictions use \((n_i\bar r_i+\lambda\mu)/(n_i+\lambda)\) with training means and \(\lambda=10\). |
| M1 Content cosine | L2-normalize weighted title TF–IDF and binary genre blocks. Build a user profile from movie vectors weighted by \(\max(r_{ui}-3,0)\). Score with cosine similarity. Ranking only. |
| M2 Item KNN | Center by movie training means. Compute item cosine similarities over co-rater residual dot products with full observed-item norms. Keep positive similarities with at least three co-raters and shrink by \(n/(n+10)\). Add the weighted residual of up to 30 rated neighbors to the target item's mean. |
| M3 Bias-centered SVD | Estimate regularized user and item biases on the observed training cells. Approximate the observed residual matrix, with zero residual at unobserved cells, by randomized truncated SVD of rank 32. Add the biases and training global mean to the residual estimate. |
| M4 Random Forest | Average bootstrapped regression trees with feature subsampling. Inputs include strict-past counts, rating means, global aggregates, and permitted genre indicators. The validation search can select different task variants. |
| M5 XGBoost | Fit histogram-built boosted trees under squared error on the same historical feature table as M4. |
| M6 Neural collaborative filtering | Learn user and item embeddings, concatenate them with their elementwise product, and use a ReLU hidden layer to predict a rating residual. Train with Adam and MSE. |
| M7 Score hybrid | Blend SVD with XGBoost for rating and SVD with content cosine for ranking. Scale SVD ranking scores with fixed release bounds and renormalize interior weights over available scores. Freeze weights separately for rating and ranking. |

Use the implementation notes for fit equations and edge cases, and the frozen manifest for exact selected parameters and component variants. F15 is validation evidence. F16 is a held-out comparison of the frozen hybrid and declared comparators. [Baseline implementation](docs/baseline_models.md) · [Tree, neural, and hybrid implementation](docs/phase4_models.md) · [Selected task variants](results/phase5-main-20261202T152041354332Z/frozen.json)

## Experimental findings

- **Rating and ranking lead to different choices.** On the primary 1M seed-42 run, KNN has the lowest MAE and RMSE (0.74998 and 0.94875), while popularity has the highest NDCG@10 (0.26186). Popularity also leads Precision@10, Recall@10, and Hit Rate@10. Content cosine has the highest coverage@10 (27.80%). The primary workload includes 200,041 rating events and 1,762 eligible ranking users. [Primary scores](paper/publication/tables/T02_primary_scores.csv) · [Eligibility counts](results/phase5-main-20261202T152041354332Z/manifest.json)
- **Efficiency is a separate result.** The 1M fit ran on an Intel Core Ultra 5 226V with one computation thread. KNN takes 174.39 seconds for the full primary ranking workload and popularity takes 0.75 seconds. The recorded 1M benchmark process peaks at 728.33 MiB RSS. These timings describe this hardware, software stack, and pass count. [Timing table](paper/publication/tables/T04_efficiency.csv) · [Hardware and versions](results/phase5-main-20261202T152041354332Z/manifest.json)
- **Cold-start behavior follows the shared fallback.** For the 806 eligible users unseen in 1M training, every model produces the same popularity ordering (NDCG@10 0.34082). Among the 956 eligible users seen in training, popularity also leads (0.19528). The 1M test rating evaluation includes 137 events involving an unseen movie. Under the training-catalog rule, 62 otherwise positive pairs are outside ranking candidates. [Cohort table](paper/publication/tables/T05_cold_start.csv) · [Fallback records](results/phase5-report/fallbacks.json) · [Workload manifest](results/phase5-main-20261202T152041354332Z/manifest.json)
- **The rating winner changes under training reduction.** With 83,766 warm rating events and 945 eligible ranking users fixed, the lowest RMSE is KNN at 100% retention (0.91032), neural CF at 50% (0.92898), and SVD and its identical hybrid at 25% (0.94669). Popularity leads NDCG@10 at all three levels. [Sparsity table](paper/publication/tables/T06_sparsity.csv) · [Matched workload manifest](results/phase5-sparsity-20261202T153104608979Z/manifest.json)
- **The selected 1M hybrid is the pure SVD endpoint.** Both tasks choose zero weight on the added component. Hybrid minus KNN test RMSE is +0.00274 (paired 95% interval −0.00146 to +0.00793). Hybrid minus popularity test NDCG@10 is −0.03834 (−0.04584 to −0.03137). These comparisons use 1,000 paired user-cluster resamples of the same test split. [Frozen weights](results/phase5-main-20261202T152041354332Z/frozen.json) · [Hybrid contrasts](paper/publication/tables/T09_hybrid_contrasts.csv)
- **Fit variability and cross-release comparison.** Neural CF has a 1M three-seed RMSE of 0.94949 ± 0.00027 and NDCG@10 of 0.23299 ± 0.00509 (mean ± sample SD). Latest Small favors Random Forest for RMSE (1.02716) and SVD for NDCG@10 (0.26490). The releases have different catalogs, historical windows, rating increments, and user mix. [Repeat table](paper/publication/tables/T07_seed_variability.csv) · [Cross-release table](paper/publication/tables/T08_cross_dataset.csv)

## Limitations and interpretation

- The benchmark represents one offline split per release. Voluntary recorded ratings proxy preferences. Exposure, watching, uplift, and causal effects require different data and designs. Cross-release differences describe two study settings.
- Known-user and unseen-user outcomes refer to different populations. Comparisons within each cohort use its fixed denominator. Rare cold-movie cohorts are small. The ranking policy excludes movies outside the training catalog, so auxiliary cold-item ranking remains outside scope.
- Sparsity conclusions apply to the fixed common warm cohort under nested thinning and the original seen-item mask. Full-ranking and matched-ranking scores use different populations.
- Fit SD measures sensitivity to three seeds. Paired bootstrap intervals condition on the split, model selection, and measured users. The implementation compares complete pipelines, including differences in available features. Observed metadata timing remains a limitation.
- Saved error records are aggregate MAE and RMSE. They support the aggregate and cohort error plots. Residual distributions and calibration analysis require per-rating predictions.

## Figure inventory

| Figures | Use in the paper |
| --- | --- |
| F01–F04 | Chronology, rating distributions, user/movie activity, and holdout composition |
| F05–F08 | Rating error, ranking by cutoff, coverage versus NDCG, and cross-dataset comparison |
| F09–F12 | Cohort error, cohort ranking, fallback frequency, and CPU timings |
| F13–F14 | Matched training sparsity and variability across fitted seeds |
| F15–F17 | Hybrid weight selection, held-out hybrid contrasts, and neural learning curves |
| D01–D02 | Conceptual system architecture and chronological evaluation methodology |

Use the [expanded inventory](paper/publication/INDEX.md) for individual filenames, captions, and plot data. F01–F17 are measured. D01–D02 are conceptual. Figures are vector PDF and 320 dpi PNG. Tables T01–T09 have CSV, JSON, and LaTeX fragments.

## Reproducibility and LaTeX

From the repository root, activate the environment described in the README. Rebuild the paper package directly from the saved reports:

```sh
python paper/build_artifacts.py --report results/phase5-report --output paper/publication
```

The [benchmark runbook](docs/benchmark.md#run-the-experiments) gives the upstream preparation, validation, frozen test, sparsity, repeat, and aggregation commands. The [Phase 5 report index](results/phase5-report/manifest.json) names the four benchmark inputs and their status. The [publication manifest](paper/publication/manifest.json) links each figure and table to its recorded input files. The package uses aggregate data extracts. Keep MovieLens archives and row-level derivatives subject to the [release terms](data/README.md#usage-terms).

With `graphicx` loaded, use the PDF in a LaTeX figure and use `\input` for a table fragment. The examples assume paths relative to the repository root:

```latex
\includegraphics[width=\linewidth]{paper/publication/figures/F05_rating_errors.pdf}
\input{paper/publication/tables/T02_primary_scores.tex}
```

Use `\caption` and `\label` in the paper's float environments. The inventory provides editable captions and labels. For the dataset citation, use `\cite{harper2015movielens}` and [paper/references.bib](paper/references.bib).

## Verified references

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems 5(4), Article 19, 19:1–19:19. [DOI](https://doi.org/10.1145/2827872) · [University of Minnesota publication record](https://experts.umn.edu/en/publications/the-movielens-datasets-history-and-context/)

The following references describe the method families. The implementation notes and manifests specify the variants evaluated in this study.

- **Item-based collaborative filtering (M2).** Badrul Sarwar, George Karypis, Joseph A. Konstan, and John Riedl (2001), *Item-Based Collaborative Filtering Recommendation Algorithms*. [GroupLens author copy](https://files.grouplens.org/papers/www10_sarwar.pdf)
- **Randomized matrix decomposition (M3).** Nathan Halko, Per-Gunnar Martinsson, and Joel A. Tropp (2011), *Finding Structure with Randomness*. [SIAM](https://epubs.siam.org/doi/10.1137/090771806)
- **Random forests (M4).** Leo Breiman (2001), *Random Forests*. [Machine Learning](https://link.springer.com/article/10.1023/A:1010933404324)
- **Tree boosting (M5).** Tianqi Chen and Carlos Guestrin (2016), *XGBoost: A Scalable Tree Boosting System*. [KDD proceedings](https://www.kdd.org/kdd2016/papers/files/rfp0697-chenAemb.pdf)
- **Neural collaborative filtering (M6).** Xiangnan He and colleagues (2017), *Neural Collaborative Filtering*. CinePredict applies the neural scoring idea to explicit-rating regression. [WWW proceedings](https://archives.iw3c2.org/www2017/proceedings/proceedings/p173.pdf)
