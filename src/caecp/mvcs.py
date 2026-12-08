"""Adapter for the separately distributed upstream MVCS implementation."""

import ast
from copy import deepcopy
from pathlib import Path
from runpy import run_path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .regions import Prediction


def load_predictor(source: Path):
    """Accept upstream's code folder or the local MultiCP version of that folder."""
    if (source / "code" / "MVCS.py").is_file():
        source = source / "code"
    predictor_file = source / "MVCS.py"
    functions_file = source / "torch_functions.py"
    if not predictor_file.is_file() or not functions_file.is_file():
        raise FileNotFoundError(
            f"MVCS requires MVCS.py and torch_functions.py in {source}. "
            "Clone https://github.com/ElSacho/MVCS and pass --mvcs-source."
        )

    # Resolve both the upstream import and MultiCP's qualified import against
    # the two files in the chosen checkout without changing sys.path.
    helpers = run_path(str(functions_file))
    module = ast.parse(predictor_file.read_text(encoding="utf-8-sig"), filename=str(predictor_file))
    namespace = {"__name__": "_caecp_external_mvcs", "__file__": str(predictor_file)}
    adapted_body = []
    for statement in module.body:
        if isinstance(statement, ast.ImportFrom) and (statement.module or "").endswith("torch_functions"):
            for name in statement.names:
                if name.name == "*":
                    namespace.update({key: value for key, value in helpers.items() if not key.startswith("_")})
                else:
                    namespace[name.asname or name.name] = helpers[name.name]
        else:
            adapted_body.append(statement)
    module.body = adapted_body
    exec(compile(module, str(predictor_file), "exec"), namespace)
    return namespace["MVCSPredictor"], (predictor_file, functions_file)


def _network(n_features, width, n_outputs):
    layers = [nn.Linear(n_features, width), nn.ReLU()]
    for _ in range(3):
        layers.extend((nn.Linear(width, width), nn.ReLU()))
    return nn.Sequential(*layers, nn.Linear(width, n_outputs))


def _loader(x, y, batch_size, shuffle):
    data = TensorDataset(_tensor(x), _tensor(y))
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle)


def _tensor(values):
    return torch.as_tensor(values, dtype=torch.float64)


def _fit_center(center, train, valid, epochs):
    optimizer = torch.optim.Adam(center.parameters(), lr=1e-4)
    criterion = nn.MSELoss()
    best_loss = np.inf
    best_weights = None
    for _ in range(epochs):
        for xb, yb in train:
            optimizer.zero_grad()
            loss = criterion(center(xb), yb)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            loss = torch.stack([criterion(center(xb), yb) for xb, yb in valid]).mean().item()
        if loss < best_loss:
            best_weights = deepcopy(center.state_dict())
            best_loss = loss
    if best_weights is None:
        raise RuntimeError("MVCS center pretraining did not produce finite validation loss")
    center.load_state_dict(best_weights)


def evaluate_mvcs(fold, alphas, config, seed, n_geometry, predictor_class, quick, protocol):
    opts = config["mvcs"]
    width = min(opts["width"], 24) if quick else opts["width"]
    center_epochs = config["quick"]["epochs"] if quick else opts["center_epochs"]
    epochs = config["quick"]["epochs"] if quick else opts["epochs"]
    d = fold.res_model.shape[1]
    p = fold.x_model.shape[1]
    x, x_valid, residuals, residuals_valid = train_test_split(
        fold.x_model, fold.res_model, test_size=0.2, random_state=42,
    )
    loaders = (
        _loader(x, residuals, opts["batch_size"], shuffle=True),
        _loader(x_valid, residuals_valid, opts["batch_size"], shuffle=False),
    )
    calibration = _loader(fold.x_cal, fold.res_cal, opts["batch_size"], shuffle=False)
    test = _tensor(fold.x_test)
    results = {}
    for alpha in alphas:
        torch.manual_seed(seed)
        center = _network(p, width, d).double()
        matrix = nn.Sequential(_network(p, width, d**2), nn.Unflatten(-1, (d, d))).double()
        _fit_center(center, *loaders, center_epochs)
        predictor = predictor_class(center, matrix, q=torch.tensor(2.0, requires_grad=True))
        predictor.fit(
            *loaders, alpha=alpha, num_epochs=epochs,
            num_epochs_mat_only=min(opts["matrix_only_epochs"], epochs), lr_model=1e-4,
            lr_q=1e-2, lr_matrix_model=1e-3, use_lr_scheduler=True,
            stop_on_best=True, loss_strategy="log_volume", use_epsilon=False,
        )
        predictor.conformalize(calibrationloader=calibration, alpha=alpha)
        with torch.no_grad():
            order = float(predictor.q)
            radius = float(predictor.nu_conformal)
            shifted = predictor.center_model(test)
            transform = predictor.get_Lambdas(test)
            vectors = (transform @ (_tensor(fold.res_test) - shifted).unsqueeze(-1)).squeeze(-1)
            scores = torch.linalg.vector_norm(vectors, ord=order, dim=-1)
            covered = (scores < radius if protocol == "historical" else scores <= radius).numpy()
            volumes = predictor.get_volumes(x_test=test).numpy()
        geometry = None
        if n_geometry:
            geometry = dict(
                kind="lp", center=(fold.base_test[:n_geometry] + shifted[:n_geometry].numpy()).tolist(),
                transform=transform[:n_geometry].numpy().tolist(), order=order, radius=radius,
            )
        results[alpha] = Prediction(covered, volumes, geometry)
    return results
