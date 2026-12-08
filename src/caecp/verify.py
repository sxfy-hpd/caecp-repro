"""Validate the released reference inputs or a completed experiment run."""

from itertools import product
import json

import numpy as np
import pandas as pd

from .datasets import CASES, PAPER_CASES, load_dataset
from .experiment import METHODS, read_config, split_rows, summarize


def verify_artifacts(root, output=None):
    config = read_config(root)
    for case in CASES:
        load_dataset(root, case)

    reference = root / "reference"
    expected = set(product(PAPER_CASES, METHODS, config["alpha"]))
    keys = ["dataset", "method", "alpha"]
    for filename in ("paper_comparison.csv", "archive_comparison.csv"):
        table = pd.read_csv(reference / filename)
        actual = set(table[keys].itertuples(index=False, name=None))
        if len(table) != len(expected) or actual != expected:
            raise ValueError(f"Incomplete or duplicated combinations in {filename}")
    geometry = json.loads((reference / "regions_npm.json").read_text(encoding="utf-8"))
    _, old_splits = split_rows(30000, config, "historical")
    test_ids = old_splits[geometry["fold"]][2]
    if set(geometry["regions"]) != set(METHODS) or geometry["row_ids"] != test_ids[:8].tolist():
        raise ValueError("The stored NPM Figure 7 geometry is incomplete or uses unexpected rows")

    archive = pd.read_csv(reference / "archive_comparison.csv")
    print("Verified the synthetic datasets, reference tables, and Figure 7 sample IDs.")
    print("Archive entries:", dict(archive.status.value_counts()))
    if output is not None:
        _verify_run(output)


def _verify_run(output):
    meta = json.loads((output / "run.json").read_text(encoding="utf-8"))
    if meta["status"] != "completed":
        raise ValueError(f"Run is not complete: {output}")
    expected = set(product(meta["datasets"], meta["folds"], meta["methods"], meta["alpha"]))
    metrics = pd.read_csv(output / "fold_metrics.csv")
    columns = ["dataset", "fold", "method", "alpha"]
    actual = set(metrics[columns].itertuples(index=False, name=None))
    if len(metrics) != len(expected) or actual != expected or len(metrics) != meta["expected_rows"]:
        raise ValueError("Missing, duplicate, or unrequested fold metrics")
    if not metrics.ec.between(0, 1).all() or not np.isfinite(metrics.prv).all() or (metrics.prv < 0).any():
        raise ValueError("Fold metrics contain an invalid EC or PRV")
    if meta.get("prv_within_fold") == "median":
        expected_statistic = np.where(metrics.method == "mvcs", "lower_median", "median")
        if not np.array_equal(metrics.prv_statistic.to_numpy(), expected_statistic):
            raise ValueError("Expected a median prediction region volume for every fold")
        if not np.allclose(metrics.prv, metrics.prv_median_test, rtol=1e-12, atol=1e-12):
            raise ValueError("Reported PRV differs from the within-fold median")

    for case in meta["datasets"]:
        with np.load(output / f"splits_{case}.npz", allow_pickle=False) as indices:
            for fold in meta["folds"]:
                test_size = len(indices[f"test_{fold}"])
                selected = metrics.loc[(metrics.dataset == case) & (metrics.fold == fold)]
                parts = [indices[key] for key in ("base", f"model_{fold}", f"calibration_{fold}", f"test_{fold}")]
                all_rows = np.concatenate(parts)
                count = meta["settings"]["quick"]["rows"] if meta["quick"] else 30000
                if not (selected.n_test == test_size).all() or not np.array_equal(np.sort(all_rows), np.arange(count)):
                    raise ValueError(f"Wrong test size or overlapping split in {case}, fold {fold}")

    saved_summary = pd.read_csv(output / "comparison.csv")
    computed_summary = pd.DataFrame(summarize(metrics))
    pd.testing.assert_frame_equal(saved_summary, computed_summary, check_exact=False, atol=1e-12)
    print(f"Verified all {len(expected)} fold records, split IDs, and summary values for {output}.")
