# MovieLens data

Use the official releases from GroupLens. Keep each release separate, including its ID namespace, rating scale, archive checksum, and preprocessing manifest.

| Release | Project role | Files used | Official sources |
| --- | --- | --- | --- |
| `ml-latest-small` | Development, debugging, and smoke tests | `ratings.csv`, `movies.csv` | [Archive](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip), [release README](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) |
| `ml-1m` | Formal research benchmark | `ratings.dat`, `movies.dat` | [Archive](https://files.grouplens.org/datasets/movielens/ml-1m.zip), [release README](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) |

Place new archives and their extracted releases under `data/raw/`. Keep the originals byte-for-byte and store normalized tables and split manifests under `data/processed/<release>/`. The existing workspace copies, `ml-1m.zip` and `ml-1m/`, may be supplied as explicit inputs in Phase 2. Record the source URL, archive SHA-256, file SHA-256 hashes, and extraction or ingestion date for each local copy used in a run.

## Usage terms

- Both releases require acknowledging the dataset in publications, prohibit implying GroupLens or University of Minnesota endorsement, and require prior permission for commercial or revenue-bearing use.
- The 1M license requires separate permission to redistribute the dataset. Latest Small allows redistribution and transformations under the original license conditions. This project keeps both datasets and row-level derivatives out of Git and uses the official downloads as its distribution source.
- Cite F. Maxwell Harper and Joseph A. Konstan (2015), “The MovieLens Datasets: History and Context,” *ACM Transactions on Interactive Intelligent Systems*, 5(4), Article 19. [DOI](https://doi.org/10.1145/2827872)

Read each release's original terms before sharing materials derived from it. Share aggregate results, analysis code, and run settings for paper reproduction.
