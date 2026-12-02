# Phase 3 baseline models

Each model fits the same frozen training snapshot. The evaluator supplies arrays of training-axis indices and uses `-1` for unknown users or movies. Models return one scalar score per requested pair or candidate. The evaluator handles unavailable scores, candidate filtering, rating clipping, tie-breaking, and metrics. User profiles and interaction matrices use the latest training rating per user–movie pair. Event-based counts and means use all training rating events.

## M0 — Popularity baseline

Rank a movie by its count of training rating events, independent of the user. The rating prediction for movie \(i\) is the shrunk item mean

\[
\widehat r_i = \frac{n_i\,\bar r_i + \lambda\,\mu}{n_i + \lambda},
\]

where \(n_i\) and \(\bar r_i\) are its training event count and mean rating, \(\mu\) is the global training mean, and \(\lambda=10\) in the Phase 3 configuration. The same item mean is the evaluator's rating fallback whenever a movie is known. For an unknown movie and a known user, the evaluator shrinks the user's mean using the same formula. It uses the global mean when both entities are unknown.

## M1 — Content cosine

Build a binary genre block and a TF–IDF title block from the training catalog. Title preprocessing strips accents and a trailing parenthesized four-digit year, and TF–IDF uses lowercase word tokens. Normalize each available block to unit L2 length, weight the blocks equally by default, concatenate them, and normalize again. For user \(u\), form a profile from the sum of vectors of rated items, weighted by \(\max(r_{ui}-3,0)\), and normalize the sum. Ranking scores are cosine similarities between the user profile and candidate movie vectors.

A candidate without a usable content vector receives the shared fallback. Users with no positive-weight content history use popularity for the whole query. M1 supports top-K ranking.

## M2 — Item-based KNN

Center observed movie ratings by their training event means to obtain \(e_{ui}=r_{ui}-\bar r_i\). Compute item cosine similarity with a dot product over co-raters and L2 norms over each item's own observed residuals. If \(n_{ij}\) is the number of co-raters, scale the cosine by \(n_{ij}/(n_{ij}+10)\). Keep positive similarities with at least three co-raters.

For a query \((u,i)\), select up to 30 neighbors from the movies the user rated in training. Exclude the target movie itself and break neighborhood ties by canonical movie ID. Add the similarity-weighted mean of their residuals to \(\bar r_i\). Use the resulting score for rating prediction and ranking. The evaluator supplies the fallback if no neighbors qualify. Similarities are computed between a block of candidates and the user's history with sparse matrices.

## M3 — Bias-centered truncated SVD

Estimate regularized user and item biases from the observed training cells with ten alternating updates. With \(\mu\) fixed at the global training mean, those updates optimize the objective

\[
\sum_{(u,i)\in\Omega} (r_{ui}-\mu-b_u-b_i)^2
+10\Big(\sum_u b_u^2 + \sum_i b_i^2\Big),
\]

where \(\Omega\) is the set of observed training user–movie pairs. Fill those sparse residual cells with \(r_{ui}-\mu-b_u-b_i\). In the SVD input, unobserved residuals have value zero. Apply randomized truncated SVD with requested rank 32, five power iterations, and seed 42. Recover rating predictions and ranking scores by adding the biases and global mean to the low-rank residual estimate. The evaluator handles unknown users and movies.

## Validation and timing

The Phase 3 configuration in [configs/baselines.toml](../configs/baselines.toml) defines one configuration per model. Both task workloads come from the same verified chronological validation split. Ranking uses the full training catalog minus the user's training interactions, a 4.0 relevance threshold, and K in {5, 10, 20}. Rating predictions are clipped to the release scale for error metrics. Rankings use native scores before clipping. All four models use the same candidate sets and fallback rules. [Experimental protocol](experimental_protocol.md)

Each run records one wall-clock fit per model, after shared loading and feature preparation. Inference times are the medians of three full passes following one warm-up pass, with a one-thread numerical-library cap. Ranking inference includes model scoring, fallback, and top-K selection. Rating inference includes scoring, fallback, and clipping. Metric aggregation and writes occur after inference timing. MovieLens Latest Small results are development measurements from a single split and seed.
