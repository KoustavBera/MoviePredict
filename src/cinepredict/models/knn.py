"""Item-based KNN with overlap-regularized cosine on rating residuals."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.preprocessing import normalize

from .base import Recommender


@dataclass
class ItemKNN(Recommender):
    neighbors: int = 30
    min_overlap: int = 3
    similarity_shrinkage: float = 10.0
    supports_ratings = True

    def __post_init__(self):
        if type(self.neighbors) is not int or self.neighbors < 1:
            raise ValueError("neighbors must be a positive integer")
        if type(self.min_overlap) is not int or self.min_overlap < 1:
            raise ValueError("min_overlap must be a positive integer")
        if not np.isfinite(self.similarity_shrinkage) or self.similarity_shrinkage < 0:
            raise ValueError("similarity_shrinkage must be finite and nonnegative")

    def fit(self, snapshot, prior, *, seed):
        self.means = snapshot.movies["mean_rating"].to_numpy(dtype=np.float64)
        self.residuals = snapshot.ratings.astype(np.float64)
        self.residuals.data -= self.means[self.residuals.indices]
        centered_items = self.residuals.T.tocsr()
        centered_items.eliminate_zeros()
        self.item_vectors = normalize(centered_items)
        self.item_observed = snapshot.observed.T.tocsr().astype(np.int32)
        self.affinity = None
        if len(self.means) <= 4000:
            # Cache train-only similarities in bounded blocks for the 1M catalog.
            all_items = np.arange(len(self.means))
            self.affinity = vstack([
                self._weights(all_items[start:start + 128], all_items).tocsr()
                for start in range(0, len(all_items), 128)
            ], format="csr")

    def _weights(self, movies, items):
        similarity = (self.item_vectors[movies] @ self.item_vectors[items].T).tocoo()
        positive = (similarity.data > 0) & (movies[similarity.row] != items[similarity.col])
        rows, cols = similarity.row[positive], similarity.col[positive]
        if not rows.size:
            return csr_matrix((len(movies), len(items)), dtype=np.float64)
        overlap = self.item_observed[movies] @ self.item_observed[items].T
        common = np.asarray(overlap[rows, cols]).ravel()
        enough = common >= self.min_overlap
        rows, cols, common = rows[enough], cols[enough], common[enough]
        weights = similarity.data[positive][enough] * common / (common + self.similarity_shrinkage)
        return csr_matrix((weights, (rows, cols)), shape=(len(movies), len(items)))

    def predict_ratings(self, users, movies):
        valid = (users >= 0) & (movies >= 0)
        result = np.full(len(users), np.nan)
        indices = np.flatnonzero(valid)
        order = indices[np.argsort(users[indices], kind="stable")]
        cuts = np.flatnonzero(np.diff(users[order])) + 1
        for group in np.split(order, cuts):
            if group.size:
                result[group] = self.score_candidates(int(users[group[0]]), movies[group])
        return result

    def score_candidates(self, user, movies):
        result = np.full(len(movies), np.nan)
        if user < 0 or not len(movies):
            return result
        history = self.residuals[user]
        items = history.indices
        affinity = self._weights(movies, items) if self.affinity is None else self.affinity[movies][:, items]
        similarity = affinity.tocoo()
        rows, cols, weights = similarity.row, similarity.col, similarity.data
        if not rows.size:
            return result
        # Keep the top neighbors per candidate, breaking equal similarity by movie ID.
        order = np.lexsort((items[cols], -weights, rows))
        starts = np.r_[0, np.flatnonzero(np.diff(rows[order])) + 1]
        counts = np.diff(np.r_[starts, len(order)])
        ranks = np.arange(len(order)) - np.repeat(starts, counts)
        best = order[ranks < self.neighbors]
        chosen_rows = rows[best]
        totals = np.bincount(chosen_rows, weights=weights[best], minlength=len(movies))
        residuals = np.bincount(chosen_rows, weights=weights[best] * history.data[cols[best]],
                                minlength=len(movies))
        scored = totals > 0
        result[scored] = self.means[movies[scored]] + residuals[scored] / totals[scored]
        return result
