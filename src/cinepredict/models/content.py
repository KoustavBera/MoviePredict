"""Cosine similarity over training-catalog genres and title tokens."""

from dataclasses import dataclass
import re

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .base import Recommender

TITLE_TOKEN = r"(?u)\b\w+\b"


@dataclass
class ContentCosine(Recommender):
    preference_center: float = 3.0
    genre_weight: float = 1.0
    title_weight: float = 1.0

    def __post_init__(self):
        settings = (self.preference_center, self.genre_weight, self.title_weight)
        if (not np.isfinite(settings).all() or not 0 <= self.preference_center <= 5
                or min(self.genre_weight, self.title_weight) < 0
                or self.genre_weight + self.title_weight <= 0):
            raise ValueError("Invalid content center or block weights")

    def fit(self, snapshot, prior, *, seed):
        blocks = []
        if self.genre_weight > 0 and snapshot.genres.shape[1]:
            genres = normalize(snapshot.genres.astype(np.float32))
            blocks.append(genres * self.genre_weight)
        titles = [re.sub(r"\s*\(\d{4}\)\s*$", "", title or "") for title in snapshot.movies["title"]]
        if self.title_weight > 0 and any(re.search(TITLE_TOKEN, title) for title in titles):
            vectorizer = TfidfVectorizer(
                token_pattern=TITLE_TOKEN, strip_accents="unicode", dtype=np.float32,
            )
            blocks.append(vectorizer.fit_transform(titles) * self.title_weight)
        if blocks:
            self.items = normalize(hstack(blocks, format="csr"))
            weights = snapshot.ratings.copy()
            weights.data = np.maximum(weights.data - self.preference_center, 0)
            weights.eliminate_zeros()
            self.profiles = normalize((weights @ self.items).tocsr())
        else:
            self.items = csr_matrix((len(titles), 0), dtype=np.float32)
            self.profiles = csr_matrix((len(snapshot.users), 0), dtype=np.float32)
        self.has_metadata = np.diff(self.items.indptr) > 0

    def score_candidates(self, user, movies):
        result = np.full(len(movies), np.nan)
        if user < 0 or self.profiles.indptr[user] == self.profiles.indptr[user + 1]:
            return result
        known = self.has_metadata[movies]
        result[known] = (self.items[movies[known]] @ self.profiles[user].T).toarray().ravel()
        return result
