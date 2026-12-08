"""Shared region evaluation in the standardized response coordinates."""

from dataclasses import dataclass
from math import gamma

import numpy as np


@dataclass
class Prediction:
    covered: np.ndarray
    volumes: np.ndarray
    geometry: dict | None = None


def conformal_threshold(scores, alpha):
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    if rank > len(scores):
        raise ValueError(f"Alpha {alpha:g} requires more than {len(scores)} calibration samples")
    return float(np.partition(scores, rank - 1)[rank - 1])


def mahalanobis(residuals, covariance):
    solved = np.linalg.solve(covariance, residuals[..., None])[..., 0]
    return np.sqrt(np.maximum((residuals * solved).sum(axis=1), 0))


def evaluate_ellipsoids(
    alphas, cal_scores, test_residuals, covariance, centers, n_geometry, protocol,
    *, adaptive=False
):
    test_scores = mahalanobis(test_residuals, covariance)
    dimension = centers.shape[1]
    unit_ball = np.pi ** (dimension / 2) / gamma(1 + dimension / 2)
    sign, logdet = np.linalg.slogdet(covariance)
    if np.any(sign <= 0):
        raise ValueError("An ellipsoidal baseline returned a non-positive covariance determinant")
    scale = np.exp(0.5 * logdet)
    results = {}
    for alpha in alphas:
        if protocol == "paper":
            threshold = conformal_threshold(cal_scores, alpha)
            covered = test_scores <= threshold
        else:
            level = (1 - alpha) * (1 + 1 / len(cal_scores)) if adaptive else 1 - alpha
            threshold = float(np.quantile(cal_scores, min(level, 1.0)))
            covered = test_scores < threshold
        volumes = np.broadcast_to(unit_ball * threshold**dimension * scale, (len(centers),))
        geometry = None
        if n_geometry:
            matrices = np.broadcast_to(covariance, (len(centers), dimension, dimension))
            geometry = dict(
                kind="ellipse", center=centers[:n_geometry].tolist(),
                shape=(threshold**2 * matrices[:n_geometry]).tolist(),
            )
        results[alpha] = Prediction(covered, volumes, geometry)
    return results
