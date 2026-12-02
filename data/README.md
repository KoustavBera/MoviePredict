# MovieLens data

Use the official releases from GroupLens. Keep each release separate, including its ID namespace, rating scale, archive checksum, and preprocessing manifest.

| Release | Project role | Files used | Official sources |
| --- | --- | --- | --- |
| `ml-latest-small` | Development, debugging, and smoke tests | `ratings.csv`, `movies.csv` | [Archive](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip), [release README](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) |
| `ml-1m` | Formal research benchmark | `ratings.dat`, `movies.dat` | [Archive](https://files.grouplens.org/datasets/movielens/ml-1m.zip), [release README](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) |

The preparation command reads the required ZIP members directly. It uses an explicit `--archive` first, then an archive in `data/raw/` or the project root, then the official download. It never modifies source files or extracts over an existing release directory. The run manifest records the source URL, archive and input-member SHA-256 hashes, and ingestion time.

## Prepared artifacts

Use the files referenced by a completed run's manifest. The same archive and split configuration yield the same event, movie metadata, and partition fingerprints.

| Artifact | Contents |
| --- | --- |
| `data/processed/<release>/<run_id>/{train,validation,test}.csv.gz` | Canonical event IDs, user and movie IDs, numeric ratings, and UTC Unix seconds, sorted by timestamp, user ID, and movie ID. |
| `split_manifest.json` in the processed and results directories | Requested percentages, achieved fractions, first and last timestamps, normalization and partition fingerprints. |
| `metadata/movies.jsonl.gz` in the processed directory | Full descriptive movie metadata with genre lists. Use the training feature directory for model feature fitting. |
| `train_features/users.csv.gz` and `train_features/movies.jsonl.gz` | Training event counts, distinct counterparts, rating means, and first/last event times. The movie table also contains training-catalog title, genres, and a missing-metadata flag. The zero-based indices define the matrix axes. |
| `train_features/{ratings,observed,genres}.npz` | SciPy CSR matrices. Rating and observation rows are users and columns are movies. A rating cell holds the latest training rating for that pair. Genre rows are movies and column labels come from `genre_columns.json`. |
| `results/<run_id>/` | Run manifest, frozen configuration copy, split manifest, dataset statistics, and source tables for the figure. |
| `figures/<release>/<run_id>/dataset_profile.{pdf,png}` | Vector PDF and 320 DPI PNG with chronology, training rating distribution, and user/movie activity. |

The saved train features are a single frozen training snapshot for scoring later interactions. Strictly earlier, per-event supervised features belong to Phase 4. The Phase 2 holdout summaries use event times, entity IDs, and observed pairs. They preserve relevance thresholding and evaluation for later phases.

## Usage terms

- Both releases require acknowledging the dataset in publications, prohibit implying GroupLens or University of Minnesota endorsement, and require prior permission for commercial or revenue-bearing use.
- The 1M license requires separate permission to redistribute the dataset. Latest Small allows redistribution and transformations under the original license conditions. This project keeps both datasets and row-level derivatives out of Git and uses the official downloads as its distribution source.
- Cite F. Maxwell Harper and Joseph A. Konstan (2015), “The MovieLens Datasets: History and Context,” *ACM Transactions on Interactive Intelligent Systems*, 5(4), Article 19. [DOI](https://doi.org/10.1145/2827872)

Read each release's original terms before sharing materials derived from it. Share aggregate results, analysis code, and run settings for paper reproduction.
