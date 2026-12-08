"""Fixed-base experiments, fold definitions, and per-fold result export."""

from dataclasses import dataclass
from importlib import metadata
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from .datasets import load_dataset, manifest
from .linear import BiconvexAlternatingEstimator
from .regions import evaluate_ellipsoids, mahalanobis


METHODS = ("sec", "nec", "sge", "nle", "mr2c2r", "mvcs", "caecp-linear", "caecp-nonlinear")
PROTOCOLS = ("paper", "historical")


@dataclass
class Fold:
    index: int
    model_rows: np.ndarray
    cal_rows: np.ndarray
    test_rows: np.ndarray
    x_model: np.ndarray
    x_cal: np.ndarray
    x_test: np.ndarray
    res_model: np.ndarray
    res_cal: np.ndarray
    res_test: np.ndarray
    y_test: np.ndarray
    base_test: np.ndarray


def read_config(root):
    return json.loads((root / "configs" / "experiments.json").read_text(encoding="utf-8"))


def _replace_file(temporary, destination):
    # Windows sync clients can briefly hold the previous checkpoint open.
    for attempt in range(8):
        try:
            temporary.replace(destination)
            return
        except PermissionError as error:
            if attempt == 7 or getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            sleep(min(0.025 * 2**attempt, 0.5))


def write_json(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _replace_file(temporary, path)


def write_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False, lineterminator="\n")
    _replace_file(temporary, path)


def runtime_info(threads):
    dependencies = ("numpy", "pandas", "scipy", "scikit-learn", "torch", "matplotlib", "contourpy")
    return dict(
        python=sys.version.split()[0], os=platform.platform(),
        machine=platform.machine(), processor=platform.processor(), device="CPU", threads=threads,
        packages={name: metadata.version(name) for name in dependencies},
    )


def split_rows(count, config, protocol):
    base, pool = train_test_split(
        np.arange(count), test_size=1 - config["base_fraction"],
        random_state=config["base_split_seed"],
    )
    n_folds = config["folds"]
    k_fold = KFold(n_splits=n_folds, shuffle=True, random_state=config["fold_seed"])
    splits = list(k_fold.split(pool))
    out = {}
    for fold, (remain, test) in enumerate(splits):
        if protocol == "historical":
            model, calibration = train_test_split(remain, test_size=0.5, random_state=config["fold_seed"])
        else:
            half = n_folds // 2
            later_folds = [splits[(fold + offset) % n_folds][1] for offset in range(1, n_folds)]
            calibration = np.sort(np.concatenate(later_folds[:half]))
            model = np.sort(np.concatenate(later_folds[half:]))
        out[fold] = (pool[model], pool[calibration], pool[test])
    return base, out


def prepare_case(root, case, config, protocol, quick, jobs, folds):
    limit = config["quick"]["rows"] if quick else None
    x_raw, y_raw = load_dataset(root, case, limit)
    base, splits = split_rows(len(x_raw), config, protocol)
    # Match the column-major DataFrame input of the archived scaler. A
    # different summation order can change tied splits in the random forest.
    x = StandardScaler().fit(np.asfortranarray(x_raw[base])).transform(x_raw)
    y = StandardScaler().fit(np.asfortranarray(y_raw[base])).transform(y_raw)

    num_trees = config["quick"]["forest_trees"] if quick else config["forest_trees"]
    forest = RandomForestRegressor(n_estimators=num_trees, random_state=config["model_seed"], n_jobs=jobs)
    base_model = MultiOutputRegressor(forest).fit(x[base], y[base])
    # Every method reuses the same base predictions and row ordering.
    prediction = base_model.predict(x)
    errors = y - prediction
    cases = []
    for index in folds:
        model, cal, test = splits[index]
        cases.append(Fold(
            index, model, cal, test, x[model], x[cal], x[test], errors[model],
            errors[cal], errors[test], y[test], prediction[test],
        ))
    return base, cases


def fit_caecp(fold, method, case, config, protocol, seed, quick, overrides=None):
    signs = config["negative_precision_entries"]
    if method == "caecp-linear":
        opts = {**config["linear"][case], **(overrides or {})}
        if quick:
            opts["max_iter"] = config["quick"]["ao_iterations"]
        estimator = BiconvexAlternatingEstimator(
            d=fold.res_model.shape[1], p=fold.x_model.shape[1], phys_constraints=signs,
            historical=protocol == "historical", **opts,
        )
    else:
        from .nonlinear import NeuralEstimator

        opts = {**config["nonlinear"], **(overrides or {})}
        if quick:
            opts["epochs"] = config["quick"]["epochs"]
        estimator = NeuralEstimator(negative_entries=signs, seed=seed, **opts)
    return estimator.fit(fold.x_model, fold.res_model)


def evaluate_caecp(estimator, fold, alphas, n_geometry, protocol):
    mu_cal, cov_cal = estimator.predict(fold.x_cal)
    mu_test, cov_test = estimator.predict(fold.x_test)
    return evaluate_ellipsoids(
        alphas, mahalanobis(fold.res_cal - mu_cal, cov_cal), fold.res_test - mu_test,
        cov_test, fold.base_test + mu_test, n_geometry, protocol, adaptive=True,
    )


def _method_results(method, fold, case, alphas, config, protocol, quick, jobs, n_geometry, mvcs_class):
    seed = config["model_seed"] + fold.index
    if method in ("sec", "nec"):
        from .baselines import evaluate_copula

        return evaluate_copula(fold, alphas, config, seed, n_geometry,
                               normalized=method == "nec", quick=quick)
    if method in ("sge", "nle"):
        from .baselines import evaluate_ellipsoid_baseline

        return evaluate_ellipsoid_baseline(fold, alphas, config, protocol, n_geometry, local=method == "nle")
    if method == "mr2c2r":
        from .mr2c2r import MR2C2R

        opts = config["mr2c2r"]
        trees = config["quick"]["forest_trees"] if quick else opts["trees"]
        grid = config["quick"]["area_grid"] if quick else opts["area_grid"]
        estimator = MR2C2R(opts["bins"], trees, opts["max_depth"], config["model_seed"], jobs)
        return estimator.fit(fold.x_model, fold.res_model).evaluate(fold, alphas, grid, protocol, n_geometry)
    if method == "mvcs":
        from .mvcs import evaluate_mvcs

        return evaluate_mvcs(fold, alphas, config, seed, n_geometry, mvcs_class, quick, protocol)
    estimator = fit_caecp(fold, method, case, config, protocol, seed, quick)
    return evaluate_caecp(estimator, fold, alphas, n_geometry, protocol)


def measures(prediction, method):
    """Report fold-median PRV, preserving the original MVCS lower-median convention."""
    volumes = prediction.volumes
    if not np.isfinite(volumes).all() or np.any(volumes < 0):
        raise ValueError(f"Invalid region volumes for {method}")
    if method == "mvcs":
        index = (len(volumes) - 1) // 2
        prv, statistic = float(np.partition(volumes, index)[index]), "lower_median"
    else:
        prv, statistic = float(np.median(volumes)), "median"
    return dict(ec=float(prediction.covered.mean()), prv=prv, prv_statistic=statistic,
                prv_mean_test=float(np.mean(volumes)), prv_median_test=prv)


def summarize(rows):
    output = []
    groups = pd.DataFrame(rows).groupby(["dataset", "method", "alpha"], sort=True)
    for (dataset, method, alpha), group in groups:
        output.append(dict(
            dataset=dataset, method=method, alpha=alpha, folds=len(group),
            ec_mean=group.ec.mean(), ec_std=group.ec.std(ddof=0),
            prv_mean=group.prv.mean(), prv_std=group.prv.std(ddof=0),
        ))
    return output


def run_experiments(
    root: Path, out: Path, datasets, methods, alphas, folds, protocol, quick, threads,
    geometry_fold, mvcs_source
):
    config = read_config(root)
    alphas = alphas or config["alpha"]
    folds = folds or list(range(config["folds"]))
    if not set(folds).issubset(range(config["folds"])):
        raise ValueError(f"Fold IDs must be between 0 and {config['folds'] - 1}")
    if "mvcs" in methods:
        from .mvcs import load_predictor

        predictor, source_files = load_predictor(mvcs_source)
        mvcs_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    else:
        predictor, mvcs_hashes = None, {}

    out.mkdir(parents=True, exist_ok=False)
    run = dict(
        status="running", protocol=protocol, quick=quick, datasets=datasets, methods=methods,
        alpha=alphas, folds=folds, geometry_fold=geometry_fold, prv_within_fold="median",
        expected_rows=len(datasets) * len(methods) * len(alphas) * len(folds),
        settings=config, runtime=runtime_info(threads), mvcs_sha256=mvcs_hashes,
        datasets_sha256={case: manifest(root)[case]["sha256"] for case in datasets},
    )
    write_json(out / "run.json", run)
    rows = []
    for case in datasets:
        base, cases = prepare_case(root, case, config, protocol, quick, threads, folds)
        selected = {f"{part}_{f.index}": ids for f in cases for part, ids in (
            ("model", f.model_rows), ("calibration", f.cal_rows), ("test", f.test_rows)
        )}
        np.savez_compressed(out / f"splits_{case}.npz", base=base, **selected)
        for fold in cases:
            n_geometry = min(8, len(fold.test_rows)) if fold.index == geometry_fold and 0.10 in alphas else 0
            geometry = {}
            for method in methods:
                print(f"{case} / fold {fold.index} / {method}", flush=True)
                evaluated = _method_results(method, fold, case, alphas, config, protocol, quick,
                                            threads, n_geometry, predictor)
                for alpha, prediction in evaluated.items():
                    rows.append(dict(
                        dataset=case, fold=fold.index, method=method, alpha=alpha,
                        n_test=len(fold.test_rows), **measures(prediction, method),
                    ))
                if n_geometry:
                    geometry[method] = evaluated[0.10].geometry
                # Checkpoint after each method. An interrupted run keeps its status.
                write_csv(out / "fold_metrics.csv", rows)
            if n_geometry:
                write_json(out / f"regions_{case}.json", dict(
                    dataset=case, fold=fold.index, alpha=0.10, row_ids=fold.test_rows[:n_geometry].tolist(),
                    observed=fold.y_test[:n_geometry].tolist(), base=fold.base_test[:n_geometry].tolist(),
                    regions=geometry,
                ))
    write_csv(out / "comparison.csv", summarize(rows))
    run.update(status="completed", rows=len(rows))
    write_json(out / "run.json", run)
    print(f"Wrote {len(rows)} fold metrics to {out}", flush=True)
