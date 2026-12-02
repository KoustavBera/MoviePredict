"""Small CPU neural collaborative filter with epoch checkpoints."""

from dataclasses import dataclass

import numpy as np

from .base import Recommender


@dataclass
class NeuralCF(Recommender):
    factors: int = 12
    hidden: int = 32
    epochs: int = 5
    batch_size: int = 1024
    learning_rate: float = 0.003
    weight_decay: float = 0.0001
    supports_ratings = True

    def __post_init__(self):
        for key in ("factors", "hidden", "epochs", "batch_size"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")

    def fit(self, snapshot, prior, *, seed):
        try:
            import torch
            from torch import nn
        except ImportError as error:
            raise ImportError("Install the CPU PyTorch from requirements/torch.txt to run M6") from error

        class Network(nn.Module):
            def __init__(self, users, movies, factors, hidden):
                super().__init__()
                self.users = nn.Embedding(users, factors, device="cpu")
                self.movies = nn.Embedding(movies, factors, device="cpu")
                self.head = nn.Sequential(nn.Linear(3 * factors, hidden, device="cpu"), nn.ReLU(),
                                          nn.Linear(hidden, 1, device="cpu"))
                nn.init.normal_(self.users.weight, std=0.1)
                nn.init.normal_(self.movies.weight, std=0.1)

            def forward(self, users, movies):
                left, right = self.users(users), self.movies(movies)
                return self.head(torch.cat((left, right, left * right), dim=1)).squeeze(1)

        events = snapshot.events
        if events is None:
            raise ValueError("Neural collaborative filtering requires verified training events")
        users = torch.from_numpy(np.searchsorted(snapshot.users["user_id"], events["user_id"]))
        movies = torch.from_numpy(np.searchsorted(snapshot.movies["movie_id"], events["movie_id"]))
        targets = torch.from_numpy(events["rating"].to_numpy(dtype=np.float32, copy=True)) - prior.global_mean
        self.torch = torch
        self.global_mean = prior.global_mean
        self.checkpoints = []
        self.training_curve = []
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = Network(len(snapshot.users), len(snapshot.movies), self.factors, self.hidden)
            optimizer = torch.optim.Adam(self.network.parameters(), lr=self.learning_rate,
                                         weight_decay=self.weight_decay)
            for epoch in range(1, self.epochs + 1):
                squared_error = 0.0
                for batch in torch.randperm(len(targets), generator=generator, device="cpu").split(self.batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    prediction = self.network(users[batch], movies[batch])
                    loss = (prediction - targets[batch]).square().mean()
                    loss.backward()
                    optimizer.step()
                    squared_error += loss.detach().item() * len(batch)
                self.training_curve.append({"epoch": epoch, "training_mse": squared_error / len(targets)})
                self.checkpoints.append({key: value.detach().clone() for key, value in self.network.state_dict().items()})
        self.network.eval()

    def select_epoch(self, epoch: int) -> None:
        self.network.load_state_dict(self.checkpoints[epoch - 1])

    def predict_ratings(self, users, movies):
        scores = np.full(len(users), np.nan)
        known = (users >= 0) & (movies >= 0)
        if known.any():
            with self.torch.inference_mode():
                prediction = self.network(self.torch.from_numpy(users[known].astype(np.int64, copy=False)),
                                          self.torch.from_numpy(movies[known].astype(np.int64, copy=False)))
                scores[known] = prediction.numpy() + self.global_mean
        return scores

    def score_candidates(self, user, movies):
        return self.predict_ratings(np.full(len(movies), user), movies)
