"""Neural conditional mean and Cholesky precision-factor estimator."""

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


def _mlp(input_dim, output_dim, width, depth):
    layers = []
    for _ in range(depth):
        layers.extend((nn.Linear(input_dim, width), nn.ReLU()))
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class PhysicsConstrainedPrecisionNet(nn.Module):
    def __init__(self, input_dim, output_dim, width=64, depth=1, negative_entries=(), mean_depth=None):
        super().__init__()
        self.mean = _mlp(input_dim, output_dim, width, mean_depth if mean_depth is not None else depth + 1)
        self.diagonal = _mlp(input_dim, output_dim, width, depth)
        indices = torch.tril_indices(output_dim, output_dim, offset=-1)
        entries = [tuple(pair) for pair in indices.T.tolist()]
        if set(map(tuple, negative_entries)).difference(entries):
            raise ValueError("Precision sign constraints must refer to the strict lower triangle")
        self.negative_positions = [
            entries.index(tuple(pair)) for pair in negative_entries
        ]
        self.register_buffer("off_rows", indices[0])
        self.register_buffer("off_cols", indices[1])
        self.off_diagonal = _mlp(input_dim, len(entries), width, depth) if entries else None

    def forward(self, x):
        mean = self.mean(x)
        factor = torch.diag_embed(self.diagonal(x).exp() + 1e-6)
        if self.off_diagonal is not None:
            off = self.off_diagonal(x)
            if self.negative_positions:
                off = off.clone()
                positions = self.negative_positions
                off[:, positions] = -F.softplus(off[:, positions]) - 1e-4
            factor[:, self.off_rows, self.off_cols] = off
        return mean, factor


def cholesky_nll(y, mean, factor):
    centered = (y - mean).unsqueeze(-1)
    transformed = factor.transpose(1, 2) @ centered
    half_log_det = factor.diagonal(dim1=-2, dim2=-1).log().sum(dim=1)
    return (0.5 * transformed.square().sum(dim=(1, 2)) - half_log_det).mean()


class NeuralEstimator:
    def __init__(
        self, width=64, depth=1, epochs=100, batch_size=64, learning_rate=0.001,
        negative_entries=(), seed=42, scaling="minmax", mean_depth=None,
    ):
        self.width = width
        self.depth = depth
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.negative_entries = negative_entries
        self.seed = seed
        self.scaling = scaling
        self.mean_depth = mean_depth

    def fit(self, x, residuals):
        torch.manual_seed(self.seed)
        scalers = {"minmax": MinMaxScaler, "standard": StandardScaler}
        self.scaler_ = scalers[self.scaling]().fit(x) if self.scaling else None
        tx = torch.as_tensor(self.scaler_.transform(x) if self.scaler_ else x, dtype=torch.float32)
        ty = torch.as_tensor(residuals, dtype=torch.float32)
        self.net_ = PhysicsConstrainedPrecisionNet(
            x.shape[1], residuals.shape[1], self.width, self.depth, self.negative_entries, self.mean_depth
        )
        optimizer = torch.optim.Adam(self.net_.parameters(), lr=self.learning_rate)
        loader = DataLoader(TensorDataset(tx, ty), batch_size=self.batch_size, shuffle=True)
        for _ in range(self.epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = cholesky_nll(yb, *self.net_(xb))
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite neural Cholesky training loss")
                loss.backward()
                optimizer.step()
        return self

    def predict_factor(self, x):
        self.net_.eval()
        with torch.no_grad():
            tx = torch.as_tensor(self.scaler_.transform(x) if self.scaler_ else x, dtype=torch.float32)
            mean, factor = self.net_(tx)
        return mean.numpy(), factor.numpy()

    def predict(self, x):
        mean, factor = self.predict_factor(x)
        precision = (factor @ factor.transpose(0, 2, 1)).astype(float)
        return mean, np.linalg.inv(precision + 1e-8 * np.eye(precision.shape[-1]))
