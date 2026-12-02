# Phase 4 supervised, neural, and hybrid recommenders

The validation runner uses the persisted Phase 2 training and validation partitions and verifies their fingerprints before fitting. All eight models use the same rating events, ranking candidates, relevance threshold, cutoffs, and shared fallback rules. Training-catalog metadata stays within the frozen snapshot. [Experimental protocol](experimental_protocol.md)

## Strict-past tree features

Training features for a rating at timestamp \(t\) use only rating events with time strictly earlier than \(t\). For each user and movie, the feature table contains \(\log(1+n)\) and the mean rating from those earlier events. It also contains the expanding global mean. Missing entity means use the earlier global mean, which starts at a fixed 3.0 before the first event. Counts and totals are aggregated by timestamp, accumulated, and shifted one timestamp group before alignment to the input events.

The remaining columns indicate metadata availability and movie genres under a fixed MovieLens genre schema. A movie receives metadata features only after its first observed training interaction. Ratings, entity IDs, and timestamp values are outside the predictor columns. Validation transforms use the full frozen training summaries. M4 and M5 consume one shared table with the same column order and values.

## M4 — Random Forest regression

Fit an ensemble of bootstrapped regression trees with feature subsampling and bounded depth. Each tree predicts the mean rating in its reached leaf, and the forest averages the tree predictions. The ordered validation trials vary the number of trees, maximum depth, and minimum leaf size. Ranking uses the regressor scores before rating clipping.

## M5 — XGBoost regression

Fit a sum of shallow regression trees by gradient boosting under squared error. Use the histogram tree builder on CPU. The ordered trials vary boosting rounds, depth, and the learning rate, with a minimum child weight to regularize small leaves. Ranking uses the same raw predictions as rating scoring.

## M6 — Neural collaborative filtering

Learn user and movie embeddings from the observed training ratings. Concatenate the two embeddings and their elementwise product and pass that vector through a single ReLU hidden layer to a scalar residual prediction. Add the training global mean to recover the rating score. Train on CPU with Adam, mean squared error, and a seeded shuffle. The two trials vary embedding width, hidden width, learning rate, and fixed epoch count.

The learning curves report the aggregate squared error of the batches encountered during each training epoch and the validation RMSE of saved epoch checkpoints. Validation checkpoints use rating clipping and the same fallback as the final evaluation. Warm validation RMSE is shown separately for pairs whose user and movie both appear in training. Checkpoint scoring happens once training finishes. Each trial's metrics and selection use its prescribed final epoch.

## M7 — Score hybrid

For ratings, blend M3 and the validation-selected rating variant of M5 on the star scale. For ranking, blend M3 and M1 after scaling M3 by the fixed release rating bounds and leaving the M1 cosine scores on their native scale. Specifically, the ranking transform is \((s_{\mathrm{M3}}-r_{\min})/(r_{\max}-r_{\min})\). Interior weights are renormalized per pair over finite component scores. The pure endpoints use the component's own scores and form two ablations for each task.

The coefficient on M5 for rating and on M1 for ranking is selected separately from \(\{0, 0.25, 0.5, 0.75, 1\}\). The manifest names the fitted variants used as components. Hybrid assembly time is timed separately from the component fits, and those component fit times are in the trial diagnostics.

## Evaluation and CPU limits

M4–M7 emit unavailable native scores for unknown entities and use the same evaluator as M0–M3. An unknown user gets the item-mean rating fallback for known movies and popularity for ranking. Unknown movies are excluded from the training-catalog ranking task. Rating diagnostics distinguish four entity-presence cohorts, and ranking diagnostics separate known and unknown users.

The ordered settings in [phase4.toml](../configs/phase4.toml) specify two trials per learned regressor and five hybrid weight trials. Choose minimum validation RMSE for rating and maximum validation NDCG@10 for ranking. An exact tie uses the first trial. Different task winners retain different variant IDs. The results are development measurements whose configurations were chosen on the same validation window.

The development run caps numerical libraries and PyTorch intra-op execution at one thread. It times fit and inference separately, using one warm-up and the median of three inference passes. With `--development-test`, the runner writes the frozen validation selections before loading the Latest Small test partition. It evaluates those same train-fitted variants with the common protocol and saves the holdout metrics separately. The [1M pilot config](../configs/phase4_pilot.toml) uses one fixed configuration per model and one timed pass on validation to measure benchmark feasibility.

## MovieLens 1M resource pilot

The training and validation pilot completed all eight models in 393 seconds with a peak resident set of 636 MiB. Its validation workload contained 100,020 ratings and 3,350,619 candidate pairs from 945 queries. A full KNN ranking pass took 202 seconds and was the slowest inference workload.

For the Phase 5 benchmark, use one computation thread, rating batches of 4,096, candidate batches of 512, and one timed inference pass per task with no warm-up. The frozen ceiling is 1,200 seconds per fitted variant including its evaluated workload, and 2 GiB peak resident memory per process. The ceilings allow headroom for the larger test workload. Record any limit reached as an incomplete trial and keep the shared evaluation population and candidate rules. Select benchmark hyperparameters on the designated 1M validation split.
