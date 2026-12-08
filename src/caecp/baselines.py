"""Empirical copula and global and local ellipsoidal baselines."""

import math

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .regions import Prediction, evaluate_ellipsoids, mahalanobis


class ResidualScaleNet(nn.Module):
    """The normalized empirical copula's residual magnitude predictor."""

    def __init__(self, n_features, n_targets):
        super().__init__()
        width = 64
        self.input_layer = nn.Linear(n_features, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(width, width), nn.SELU(), nn.BatchNorm1d(width))
            for _ in range(3)
        ])
        self.skip = nn.ModuleList([nn.Linear(width, width) for _ in self.blocks])
        self.dropout = nn.Dropout(0.1)
        self.activation = nn.SELU()
        self.output_layer = nn.Linear(width, n_targets)

    def forward(self, x):
        x = self.activation(self.input_layer(x))
        for block, skip in zip(self.blocks, self.skip, strict=True):
            x = self.activation(block(self.dropout(x)) + skip(x))
        return self.output_layer(x)

    def predict(self, x):
        self.eval()
        with torch.no_grad():
            return self(torch.as_tensor(x, dtype=torch.float32)).numpy()


def fit_residual_scale(x, errors, epochs, batch_size, seed):
    x_train, _, e_train, _ = train_test_split(x, errors, test_size=0.1, random_state=8)
    target = np.log(np.maximum(np.abs(e_train), 1e-12))
    torch.manual_seed(seed)
    net = ResidualScaleNet(x.shape[1], errors.shape[1])
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-4)
    loss_fn = nn.L1Loss()
    dataset = TensorDataset(torch.as_tensor(x_train, dtype=torch.float32),
                            torch.as_tensor(target, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True, drop_last=True)
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            optimizer.step()
    return net


def evaluate_copula(fold, alphas, config, seed, n_geometry, *, normalized, quick=False):
    if normalized:
        opts = config["nec"]
        epochs = config["quick"]["epochs"] if quick else opts["epochs"]
        network = fit_residual_scale(fold.x_model, fold.res_model, epochs, opts["batch_size"], seed)
        cal_scale = np.exp(network.predict(fold.x_cal)) + opts["scale_floor"]
        test_scale = np.exp(network.predict(fold.x_test)) + opts["scale_floor"]
    else:
        cal_scale = test_scale = 1.0

    residuals = np.abs(fold.res_cal) / cal_scale
    n = len(residuals)
    ranks = rankdata(residuals, axis=0, method="average") / (n + 1)
    candidates = np.linspace(0.0001, 0.999, 300)
    # Joint empirical CDF along the diagonal of the empirical copula.
    maximum = np.sort(ranks.max(axis=1))
    joint = np.searchsorted(maximum, candidates, side="right") / n
    sorted_residuals = np.sort(residuals, axis=0)

    results = {}
    for alpha in alphas:
        index = np.argmin(np.abs(joint - 1 + alpha))
        marginal = sorted_residuals[int(candidates[index] * n)]
        half_widths = np.broadcast_to(marginal * test_scale, fold.base_test.shape)
        covered = (np.abs(fold.res_test) <= half_widths).all(axis=1)
        volumes = np.prod(2 * half_widths, axis=1)
        geometry = None
        if n_geometry:
            geometry = dict(kind="box", center=fold.base_test[:n_geometry].tolist(),
                            half_widths=half_widths[:n_geometry].tolist())
        results[alpha] = Prediction(covered, volumes, geometry)
    return results


def _neighbor_covariances(x, knn, residuals, global_covariance, shrinkage):
    indices = knn.kneighbors(x, return_distance=False)
    centered = residuals[indices]
    centered -= centered.mean(axis=1, keepdims=True)
    local = centered.transpose(0, 2, 1) @ centered / (indices.shape[1] - 1)
    return shrinkage * local + (1 - shrinkage) * global_covariance


def evaluate_ellipsoid_baseline(fold, alphas, config, protocol, n_geometry, *, local):
    global_covariance = np.cov(fold.res_model, rowvar=False)
    if local:
        opts = config["nle"]
        neighbors = max(2, math.ceil(len(fold.x_model) * opts["neighbor_fraction"]))
        knn = NearestNeighbors(n_neighbors=neighbors).fit(fold.x_model)
        cal_cov, test_cov = [
            _neighbor_covariances(x, knn, fold.res_model, global_covariance, opts["shrinkage"])
            for x in (fold.x_cal, fold.x_test)
        ]
    else:
        cal_cov = test_cov = global_covariance
    return evaluate_ellipsoids(
        alphas, mahalanobis(fold.res_cal, cal_cov), fold.res_test, test_cov, fold.base_test,
        n_geometry, protocol,
    )
