"""Truncated SVD of a train-only, bias-centered sparse ratings matrix."""

from dataclasses import dataclass

import numpy as np
from sklearn.utils.extmath import randomized_svd

from .base import Recommender


@dataclass
class BiasedSVD(Recommender):
    rank: int = 32
    bias_regularization: float = 10.0
    bias_iterations: int = 10
    svd_iterations: int = 5
    supports_ratings = True

    def __post_init__(self):
        for label, value in (("rank", self.rank), ("bias_iterations", self.bias_iterations),
                             ("svd_iterations", self.svd_iterations)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{label} must be a positive integer")
        if not np.isfinite(self.bias_regularization) or self.bias_regularization < 0:
            raise ValueError("bias_regularization must be finite and nonnegative")

    def fit(self, snapshot, prior, *, seed):
        residual = snapshot.ratings.astype(np.float64)
        n_users, n_movies = residual.shape
        user_counts = np.diff(residual.indptr)
        rows = np.repeat(np.arange(n_users), user_counts)
        columns = residual.indices
        movie_counts = np.bincount(columns, minlength=n_movies)
        centered = residual.data - prior.global_mean
        user_bias = np.zeros(n_users)
        movie_bias = np.zeros(n_movies)
        for _ in range(self.bias_iterations):
            user_bias = np.bincount(rows, weights=centered - movie_bias[columns], minlength=n_users)
            user_bias /= user_counts + self.bias_regularization
            movie_bias = np.bincount(columns, weights=centered - user_bias[rows], minlength=n_movies)
            movie_bias /= movie_counts + self.bias_regularization
        residual.data[:] = centered - user_bias[rows] - movie_bias[columns]
        residual.eliminate_zeros()
        self.effective_rank = min(self.rank, n_users, n_movies)
        left, singular_values, right = randomized_svd(
            residual, n_components=self.effective_rank, n_iter=self.svd_iterations, random_state=seed,
        )
        self.users = left * singular_values
        self.movies = right.T
        self.user_bias, self.movie_bias = user_bias, movie_bias
        self.global_mean = prior.global_mean

    def predict_ratings(self, users, movies):
        known = (users >= 0) & (movies >= 0)
        result = np.full(len(users), np.nan)
        rows, columns = users[known], movies[known]
        result[known] = (self.global_mean + self.user_bias[rows] + self.movie_bias[columns]
                         + np.einsum("ij,ij->i", self.users[rows], self.movies[columns]))
        return result

    def score_candidates(self, user, movies):
        if user < 0:
            return np.full(len(movies), np.nan)
        residuals = np.einsum("ij,j->i", self.movies[movies], self.users[user])
        return self.global_mean + self.user_bias[user] + self.movie_bias[movies] + residuals
