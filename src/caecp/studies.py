"""Experiments behind the sensitivity, parameter recovery, and timing figures."""

from itertools import product
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor

from .datasets import generate_cpm, generate_perturbations
from .experiment import (
    evaluate_caecp, fit_caecp, measures, prepare_case, read_config, runtime_info,
    write_csv, write_json,
)
from .linear import BiconvexAlternatingEstimator
from .nonlinear import NeuralEstimator

def _sensitivity(root, out, config, protocol, quick, threads):
    folds = [0] if quick else list(range(config["folds"]))
    _, prepared = prepare_case(root, "npm", config, protocol, quick, threads, folds)
    regularizers = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
    grids = {
        "caecp-linear": (("lambda1", "lambda2"), product(regularizers, repeat=2)),
        "caecp-nonlinear": (("depth", "width"), product((1, 2, 3, 4), (32, 64, 128, 256))),
    }
    alpha = 0.05
    for method, (names, grid) in grids.items():
        rows = []
        for pair in grid:
            values = dict(zip(names, pair, strict=True))
            opts = values.copy()
            if method == "caecp-linear":
                opts["max_iter"] = 15
            else:
                opts["mean_depth"] = values["depth"]
            print(f"Sensitivity / {method} / {values}", flush=True)
            ec, prv = [], []
            for fold in prepared:
                estimator = fit_caecp(
                    fold, method, "npm", config, protocol, config["model_seed"] + fold.index, quick, opts
                )
                prediction = evaluate_caecp(estimator, fold, [alpha], 0, protocol)[alpha]
                metric = measures(prediction, method)
                ec.append(metric["ec"])
                prv.append(metric["prv"])
            rows.append(dict(
                **values, folds=len(folds), ec_mean=np.mean(ec), ec_std=np.std(ec),
                prv_mean=np.mean(prv), prv_std=np.std(prv),
            ))
            write_csv(out / f"sensitivity_{method}.csv", rows)


def _convergence(out, config, protocol, quick):
    rows = []
    sample_sizes = [240, 480] if quick else [1000, 2000, 5000, 10000, 30000]
    trials = 1 if quick else 5
    for method, test_n in (("caecp-linear", 2000), ("caecp-nonlinear", 1000)):
        x_test, _, true_mu, true_factor = generate_cpm(test_n if not quick else 120, 42)
        for n in sample_sizes:
            print(f"Convergence / {method} / n={n}", flush=True)
            mse_mu, mse_factor = [], []
            for trial in range(trials):
                x_train, y_train, _, _ = generate_cpm(n, seed=n + 100 * trial)
                if method == "caecp-linear":
                    estimator = BiconvexAlternatingEstimator(
                        d=2, p=3, lambda1=0, lambda2=0, max_iter=3 if quick else 30, tol=1e-5,
                        historical=protocol == "historical",
                    )
                else:
                    estimator = NeuralEstimator(
                        width=128, epochs=config["quick"]["epochs"] if quick else 200, scaling="standard",
                        negative_entries=((1, 0),), seed=config["model_seed"] + trial,
                    )
                estimate_mu, estimate_factor = estimator.fit(x_train, y_train).predict_factor(x_test)
                mse_mu.append(np.mean((estimate_mu - true_mu)**2))
                mse_factor.append(np.mean((estimate_factor - true_factor)**2))
            rows.append(dict(method=method, n_model=n, trials=trials,
                             mse_mu=np.mean(mse_mu), mse_cholesky=np.mean(mse_factor)))
            write_csv(out / "convergence.csv", rows)


def _scalability(out, config, protocol, quick, threads):
    sample_size = 490 if quick else 9000
    inputs = (2, 4) if quick else (2, 4, 8, 16, 32)
    outputs = (2, 4) if quick else (2, 4, 6, 8, 10)
    dimensions = [("input", p, 2) for p in inputs] + [("output", 8, d) for d in outputs]
    rows = []
    for axis, p, d in dimensions:
        x, y = generate_perturbations(sample_size, p, d, seed=config["model_seed"], timing=True)
        x_base, x_model, y_base, y_model = train_test_split(x, y, test_size=0.3, random_state=42)
        forest = RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42, n_jobs=threads)
        base = MultiOutputRegressor(forest).fit(x_base, y_base)
        residuals = y_model - base.predict(x_model)
        signs = ((1, 0),) if axis == "input" else ()
        estimators = {
            "caecp-linear": BiconvexAlternatingEstimator(
                d=d, p=p, lambda1=0.01, lambda2=0.01, max_iter=2 if quick else 5,
                historical=protocol == "historical", phys_constraints=signs,
            ),
            "caecp-nonlinear": NeuralEstimator(
                width=64, epochs=config["quick"]["epochs"] if quick else 30,
                negative_entries=signs, seed=config["model_seed"], scaling=None,
            ),
        }
        for method, estimator in estimators.items():
            print(f"Scalability / {method} / {axis} / p={p}, d={d}", flush=True)
            start = perf_counter()
            estimator.fit(x_model, residuals)
            rows.append(dict(
                method=method, axis=axis, input_dim=p, output_dim=d,
                seconds=perf_counter() - start, n_model=len(x_model),
            ))
            write_csv(out / "scalability.csv", rows)


def run_studies(root, out, studies, protocol, quick, threads):
    config = read_config(root)
    out.mkdir(parents=True, exist_ok=False)
    artifacts = dict(studies=studies, protocol=protocol, quick=quick, settings=config, prv_within_fold="median",
                     runtime=runtime_info(threads), status="running")
    write_json(out / "run.json", artifacts)
    for study in studies:
        if study == "sensitivity":
            _sensitivity(root, out, config, protocol, quick, threads)
        elif study == "convergence":
            _convergence(out, config, protocol, quick)
        else:
            _scalability(out, config, protocol, quick, threads)
    artifacts["status"] = "completed"
    write_json(out / "run.json", artifacts)
