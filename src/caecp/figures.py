"""Rebuild Figures 4–12 from explicit data and result files."""

import json

import matplotlib
matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd

from .datasets import load_dataset
from .experiment import METHODS, write_csv

LABELS = dict(zip(METHODS, ("SEC", "NEC", "SGE", "NLE", "M-R2C2R", "MVCS",
                            "CAECP-linear", "CAECP-nonlinear"), strict=True))
COLORS = ("#cf3446", "#2d7bbf", "#42a657", "#d78121", "#7c63a6", "#987345", "#bd5f94", "#555a60")
MARKERS = ("o", "s", "^", "D", "v", "p", "*", "X")
ANGLE = np.linspace(0, 2 * np.pi, 145)
CIRCLE = np.column_stack((np.cos(ANGLE), np.sin(ANGLE)))


def _save(fig, destination):
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)
    return destination


def _ellipse(center, shape):
    values, axes = np.linalg.eigh(shape)
    points = CIRCLE * np.sqrt(np.maximum(values, 0))
    return points @ axes.T + center


def _data_ellipses(root, destination):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.4), layout="constrained")
    generator = np.random.default_rng(42)
    for ax, case, lim in zip(axes, ("cpm", "npm"), ((-7, 6), (-9, 12)), strict=True):
        x, y = load_dataset(root, case)
        for group, color in zip((-3, 0, 3), (COLORS[0], COLORS[1], COLORS[2]), strict=True):
            points = y[np.abs(x[:, 2] - group) < 0.3][:, ::-1]
            curve = _ellipse(points.mean(axis=0), 9 * np.cov(points, rowvar=False))
            subset = points[generator.choice(len(points), min(100, len(points)), replace=False)]
            ax.scatter(*subset.T, color=color, s=8, alpha=0.3, label=rf"$x_3\approx {group}$")
            ax.plot(*curve.T, color=color, linewidth=1)
        ax.set(xlim=lim, ylim=lim, xlabel="$y_2$", ylabel="$y_1$", title=case.upper())
        ax.set_aspect("equal")
        ax.legend(fontsize=8)
    return _save(fig, destination)


def _comparison(path, case, destination, export_table, prv_within_fold):
    table = pd.read_csv(path)
    table = table.loc[table.dataset == case].copy()
    if table.empty:
        raise ValueError(f"No {case.upper()} rows in {path}")
    table["nominal_coverage_percent"] = 100 * (1 - table.alpha)
    table["ec_percent"] = 100 * table.ec_mean
    table["ec_std_percent"] = 100 * table.ec_std
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.35), layout="constrained")
    for method, color, marker in zip(METHODS, COLORS, MARKERS, strict=True):
        data = table.loc[table.method == method].sort_values("nominal_coverage_percent")
        if data.empty:
            continue
        x = data.nominal_coverage_percent
        for ax, center, spread in zip(axes, ("ec_percent", "prv_mean"),
                                      ("ec_std_percent", "prv_std"), strict=True):
            ax.errorbar(x, data[center], yerr=data[spread], label=LABELS[method],
                        color=color, marker=marker, markersize=4, linewidth=1.2, capsize=2)
    levels = np.sort(table.nominal_coverage_percent.unique())
    axes[0].plot(levels, levels, color="0.5", linewidth=0.8, linestyle=":", zorder=0)
    axes[0].set_ylabel("Empirical coverage (%)")
    axes[1].set_ylabel(_prv_label(prv_within_fold))
    for ax in axes:
        ax.set(xlabel="Nominal coverage (%)", xticks=levels)
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(loc="best", ncols=2, fontsize=6, frameon=True)
    columns = ["dataset", "method", "alpha", "nominal_coverage_percent", "ec_percent",
               "ec_std_percent", "prv_mean", "prv_std", "prv_within_fold"]
    table["prv_within_fold"] = prv_within_fold
    write_csv(export_table, table[columns])
    return _save(fig, destination)


def _paths(region, row):
    if region["kind"] == "contours":
        return [np.asarray(points) for points in region["paths"][row]]
    center = np.asarray(region["center"][row])
    if region["kind"] == "ellipse":
        return [_ellipse(center, np.asarray(region["shape"][row]))]
    if region["kind"] == "box":
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
        return [center + corners * region["half_widths"][row]]
    ball = np.sign(CIRCLE) * np.abs(CIRCLE)**(2 / region["order"]) * region["radius"]
    coordinates = np.linalg.solve(np.asarray(region["transform"][row]), ball.T).T
    return [center + coordinates]


def _regions(path, destination):
    data = json.loads(path.read_text(encoding="utf-8"))
    observed = np.asarray(data["observed"])
    base = np.asarray(data["base"])
    methods = [m for m in METHODS if m in data["regions"]]
    if not methods:
        raise ValueError(f"No prediction region geometry in {path}")
    columns = min(4, len(methods))
    rows = int(np.ceil(len(methods) / columns))
    fig = plt.figure(figsize=(3.15 * columns, 3.15 * rows), layout="constrained")
    fig.get_layout_engine().set(hspace=0.08)
    samples = np.arange(1, len(observed) + 1)
    paths = {method: [_paths(data["regions"][method], row) for row in range(len(observed))]
             for method in methods}
    extents = np.concatenate([observed, base] + [
        points for by_method in paths.values() for sample in by_method for points in sample
    ])
    lo, hi = extents.min(axis=0), extents.max(axis=0)
    pad = 0.045 * np.maximum(hi - lo, 1)
    for index, method in enumerate(methods, 1):
        ax = fig.add_subplot(rows, columns, index, projection="3d")
        for row, sample in enumerate(samples):
            for points in paths[method][row]:
                ax.plot(np.full(len(points), sample), *points.T, color="#25965f", linewidth=0.92)
        ax.scatter(samples, *observed.T, color="#bc3647", s=12, depthshade=False)
        ax.scatter(samples, *base.T, color="#345ea5", s=12, depthshade=False)
        xlabel = "Sample index" if index > (rows - 1) * columns else ""
        ax.set(xlabel=xlabel, ylabel="$y_1$", zlabel="$y_2$", xticks=samples,
               ylim=(lo[0] - pad[0], hi[0] + pad[0]), zlim=(lo[1] - pad[1], hi[1] + pad[1]),
               title=LABELS[method])
        ax.view_init(elev=26, azim=-52)
        ax.tick_params(labelsize=7)
    fig.legend(handles=[
        Line2D([], [], marker="o", linestyle="", color="#bc3647", label="Observed"),
        Line2D([], [], marker="o", linestyle="", color="#345ea5", label="Base prediction"),
    ], loc="outside upper center", ncols=2, fontsize=8)
    return _save(fig, destination)


def _sensitivity(path, method, destination, prv_within_fold):
    values = pd.read_csv(path)
    if method == "caecp-linear":
        row, col, yl, xl = "lambda1", "lambda2", "$\\lambda_1$", "$\\lambda_2$"
    else:
        row, col, yl, xl = "depth", "width", "Network depth", "Network width"
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, key, title, divisor, palette in zip(
        axes, ("ec_mean", "prv_mean"), ("Empirical coverage (%)", _prv_label(prv_within_fold)),
        (0.01, 1), ("Blues", "Purples"), strict=True,
    ):
        grid = values.pivot(index=row, columns=col, values=key) / divisor
        matrix = grid.to_numpy()
        image = ax.imshow(matrix, cmap=palette, aspect="auto")
        midpoint = (np.nanmin(matrix) + np.nanmax(matrix)) / 2
        for (i, j), value in np.ndenumerate(matrix):
            if np.isfinite(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center",
                        fontsize=7, color="white" if value > midpoint else "black")
        ax.set(xlabel=xl, ylabel=yl, title=title)
        ax.set_xticks(np.arange(len(grid.columns)), [_grid_tick(x) for x in grid.columns], fontsize=9)
        ax.set_yticks(np.arange(len(grid.index)), [_grid_tick(x) for x in grid.index], fontsize=9)
        fig.colorbar(image, ax=ax, shrink=0.85)
    return _save(fig, destination)


def _grid_tick(value):
    if value < 0.01:
        return f"$10^{{{int(np.round(np.log10(value)))}}}$"
    return f"{value:g}"


def _convergence(path, destination):
    table = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2), layout="constrained")
    for ax, method in zip(axes, ("caecp-linear", "caecp-nonlinear"), strict=True):
        rows = table.loc[table.method == method].sort_values("n_model")
        x = rows.n_model.to_numpy()
        ax.loglog(x, rows.mse_mu, "o-", label=r"MSE of $\mu$")
        ax.loglog(x, rows.mse_cholesky, "s--", label=r"MSE of $L$")
        ax.loglog(x, rows.mse_mu.iloc[0] * x[0] / x, ":", color="0.5", label=r"$1/N_{\mathrm{mod}}$")
        ax.set(xlabel="Modeling sample size", ylabel="Mean squared error", title=LABELS[method])
        ax.grid(True, which="both", alpha=0.22)
        ax.legend(fontsize=8)
    return _save(fig, destination)


def _scalability(path, method, destination):
    table = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), layout="constrained")
    specs = (("input", "input_dim", "Input dimension $p$ (fixed $d=2$)"),
             ("output", "output_dim", "Output dimension $d$ (fixed $p=8$)"))
    for ax, (kind, variable, label), color in zip(axes, specs, (COLORS[1], COLORS[3]), strict=True):
        rows = table.loc[(table.method == method) & (table.axis == kind)].sort_values(variable)
        ax.plot(rows[variable], rows.seconds, color=color, marker="o", markerfacecolor="white")
        ax.set(xlabel=label, ylabel="Training time (s)", xticks=rows[variable])
        if method == "caecp-linear":
            ax.set_yscale("log")
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.grid(alpha=0.25, linestyle=":")
    return _save(fig, destination)


def _prv_label(statistic):
    return {
        "median": "Median prediction region volume",
        "mean": "Mean prediction region volume",
    }.get(statistic, "Prediction region volume")


def _run_prv_within_fold(directory):
    path = directory / "run.json"
    if not path.is_file():
        return None
    metadata = json.loads(path.read_text(encoding="utf-8"))
    # Original reproduction-package runs used the mean in the paper protocol.
    legacy = {"paper": "mean", "historical": "median"}
    return metadata.get("prv_within_fold", legacy.get(metadata.get("protocol")))


def render_figures(root, out, numbers, source, run, studies):
    reference = root / "reference"
    comparison = reference / "paper_comparison.csv" if source == "reference" else run / "comparison.csv"
    geometry = (reference if source == "reference" else run) / "regions_npm.json"
    report = reference if source == "reference" else studies
    comparison_prv = "median" if source == "reference" else _run_prv_within_fold(run)
    sensitivity_prv = "median" if source == "reference" else _run_prv_within_fold(studies)
    out.mkdir(parents=True, exist_ok=True)
    tasks = {
        4: lambda target: _data_ellipses(root, target),
        5: lambda target: _comparison(comparison, "cpm", target, out / "table_05_cpm.csv", comparison_prv),
        6: lambda target: _comparison(comparison, "npm", target, out / "table_06_npm.csv", comparison_prv),
        7: lambda target: _regions(geometry, target),
        8: lambda target: _sensitivity(
            report / "sensitivity_caecp-linear.csv", "caecp-linear", target, sensitivity_prv
        ),
        9: lambda target: _sensitivity(
            report / "sensitivity_caecp-nonlinear.csv", "caecp-nonlinear", target, sensitivity_prv
        ),
        10: lambda target: _convergence(report / "convergence.csv", target),
        11: lambda target: _scalability(report / "scalability.csv", "caecp-linear", target),
        12: lambda target: _scalability(report / "scalability.csv", "caecp-nonlinear", target),
    }
    with plt.rc_context({"font.family": "DejaVu Serif", "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False}):
        for number in numbers:
            print(tasks[number](out / f"figure-{number:02d}.pdf"), flush=True)
