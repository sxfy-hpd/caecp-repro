"""Synthetic-only dataset loading and generators for Appendix D and Appendix E."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm, logm
from scipy.stats import multivariate_normal, special_ortho_group

PAPER_CASES = ("cpm", "npm")
CASES = (*PAPER_CASES, "simulation2-legacy")


def manifest(root: Path) -> dict:
    return {
        entry["id"]: entry
        for entry in json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    }


def load_dataset(root: Path, case: str, limit: int | None = None):
    spec = manifest(root)[case]
    path = root / spec["file"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"Dataset checksum differs from data/manifest.json: {path}")
    df = pd.read_csv(BytesIO(raw), nrows=limit)
    columns = spec["features"] + spec["targets"]
    if list(df.columns) != columns or len(df) != min(spec["rows"], limit or spec["rows"]):
        raise ValueError(f"Unexpected schema or row count for {case}: {path}")
    x = df[spec["features"]].to_numpy(dtype=float)
    y = df[spec["targets"]].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Dataset contains non-finite values: {path}")
    return x, y


def generate_cpm(samples: int, seed: int):
    """Generate the archived CPM formulation, including its diagonal and sign epsilons."""
    rng = np.random.RandomState(seed)
    x = rng.randn(samples, 3)
    weights = np.array([[1.0, -0.5, 0.3], [0.5, 1.0, -0.2]])
    slopes = np.array([[0.3, -0.2, 0.1], [0.1, 0.4, -0.1]])
    mu = x @ weights.T
    diagonals = np.exp(x @ slopes.T + [0.8, 0.6]) + 1e-6
    off_diagonal = -np.log1p(np.exp(x @ np.array([0.2, -0.3, 0.1]) + 0.2)) - 1e-4
    factor = np.zeros((samples, 2, 2))
    factor[:, [0, 1], [0, 1]] = diagonals
    factor[:, 1, 0] = off_diagonal
    covariance = np.linalg.inv(factor @ factor.transpose(0, 2, 1))
    y = [
        multivariate_normal.rvs(mean=mean, cov=cov, random_state=rng)
        for mean, cov in zip(mu, covariance, strict=True)
    ]
    return tuple(np.asarray(values, dtype=np.float32) for values in (x, y, mu, factor))


def _rotation_anchors(p: int, d: int, seed: int):
    n_anchors = 10
    cloud = np.random.RandomState(seed).randn(1000, p)
    rng = np.random.RandomState(seed)
    anchors = cloud[rng.choice(len(cloud), n_anchors, replace=False)]
    for _ in range(300):
        closest = np.linalg.norm(cloud[:, None] - anchors, axis=2).argmin(axis=1)
        new = anchors.copy()
        for j, anchor in enumerate(anchors):
            members = cloud[closest == j]
            new[j] = members.mean(axis=0) if len(members) else anchor
        if np.linalg.norm(new - anchors) < 1e-4:
            break
        anchors = new
    log_rotations = np.stack([
        np.real_if_close(logm(special_ortho_group.rvs(d, random_state=rng))).real
        for _ in range(n_anchors)
    ])
    return anchors, log_rotations


def generate_perturbations(samples: int, p: int, d: int, seed: int, *, timing: bool = False):
    """Generate NPM (Appendix E), or the signal and radius used in the timing study."""
    sample_rng = np.random.RandomState(seed)
    x = sample_rng.randn(samples, p)
    noise = sample_rng.exponential(size=(samples, d))

    coefficient_rng = np.random.default_rng(seed)
    beta = coefficient_rng.standard_normal((p, d))
    beta_radius = coefficient_rng.standard_normal(p)
    signal = np.sin(x @ beta) + 0.5 * np.tanh((x**2) @ beta)
    if timing:
        radius = (np.linalg.norm(x, axis=1) + 10) / 10
    else:
        signal[:, :2] += x[:, :2]
        signal *= 2
        radius = 0.5 * np.linalg.norm(x, axis=1) + (x @ beta_radius)**2 / 10 + 0.15

    anchors, log_rotations = _rotation_anchors(p, d, seed)
    weights = (np.linalg.norm(x[:, None] - anchors, axis=-1) + 1e-6)**-4
    weights /= weights.sum(axis=1, keepdims=True)
    if d == 2:
        angles = weights @ log_rotations[:, 1, 0]
        cos, sin = np.cos(angles), np.sin(angles)
        rotated = np.column_stack((cos * noise[:, 0] - sin * noise[:, 1],
                                   sin * noise[:, 0] + cos * noise[:, 1]))
    else:
        rotations = expm(np.einsum("na,aij->nij", weights, log_rotations))
        rotated = (rotations @ noise[..., None])[..., 0]
    return x, signal + radius[:, None] * rotated


def generate_dataset(case: str, samples: int, seed: int, destination: Path):
    if case == "cpm":
        x, y, _, _ = generate_cpm(samples, seed)
    else:
        x, y = generate_perturbations(samples, 4, 2, seed)
    # Keep this write outside the archived data files.
    destination.parent.mkdir(parents=True, exist_ok=True)
    names = [f"x{j + 1}" for j in range(x.shape[1])] + ["y1", "y2"]
    df = pd.DataFrame(np.column_stack((x, y)), columns=names)
    with destination.open("x", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False, lineterminator="\n")
