# Conditional Adaptive Ellipsoidal Conformal Prediction

Synthetic experiments for *Conditional Adaptive Ellipsoidal Conformal Prediction for Batch Process Quality Modeling* (IISE Transactions). CAECP-linear uses an affine conditional residual model and alternating optimization. CAECP-nonlinear learns conditional residual moments with a Cholesky precision network. Both use split conformal calibration to construct prediction regions for multiple responses.

## Install

Use Python 3.11 to match the verified environment. Run the commands below from the repository root.

```bash
python -m pip install -r requirements-tested.txt
python -m pip install -e .
```

The full comparison uses the separately distributed [MVCS implementation](https://github.com/ElSacho/MVCS). Obtain it in the ignored `external/` directory, or set `--mvcs-source` to an existing checkout or its `code/` directory. The adapter reads `MVCS.py` and `torch_functions.py`. Each run records the SHA-256 of both files.

```bash
git clone https://github.com/ElSacho/MVCS.git external/MVCS
caecp verify
```

## Data

| CLI dataset | Input dimensions | Responses | Original file in MultiCP |
| --- | ---: | ---: | --- |
| `cpm` | 3 | 2 | `data/Numbercase1/Numbercase1.csv` |
| `npm` | 4 | 2 | `data/Numbercase2/generated_data_2.csv` |
| `simulation2-legacy` | 3 | 2 | `data/Simulation2/Simulation2.csv` |

Each synthetic dataset has 30,000 rows. The first two are the datasets used in Section 4.3. The third is a historical experiment available through `caecp run --dataset simulation2-legacy --out outputs/simulation2-legacy`. The original names, schemas, and checksums are recorded in [data/manifest.json](data/manifest.json). Section 4.4 uses industrial datasets held by the authors.

```bash
caecp generate --dataset cpm --seed 42 --out outputs/generated/cpm.csv
caecp generate --dataset npm --seed 42 --out outputs/generated/npm.csv
```

The CPM generator includes the small numerical offsets used in the archived code. With seed 42 it recovers the published experiment's input and response values at the stored float32 precision. The NPM command implements Appendix E with a seeded coefficient draw. The historical generator drew its original signal and radius coefficients before setting its seed. The runner uses the archived NPM CSV to recover the original inputs and responses.

## Run the comparisons

```bash
# Small end-to-end check of all eight methods
caecp run --quick --out outputs/smoke
caecp verify --run outputs/smoke

# Full paper-protocol experiment
caecp run --out outputs/paper --threads 1
caecp verify --run outputs/paper

# Select a particular combination and zero-based test fold
caecp run --dataset npm --method caecp-linear caecp-nonlinear --alpha 0.10 --fold 4 --out outputs/npm-fold4

# Historical split, objective convention, and calibration
caecp run --protocol historical --out outputs/historical
```

The full comparison contains two datasets, eight methods, four miscoverage levels (0.01, 0.05, 0.10 and 0.15), and seven folds, for 448 fold records. The methods are SEC, NEC, SGE, NLE, M-R2C2R, MVCS, CAECP-linear, and CAECP-nonlinear. All methods share each dataset's fixed multi-output random forest. Its 30% training subset alone fits the input and target standardizers. The remaining rows go to modeling, calibration, and testing. NEC and MVCS use validation rows drawn from the modeling subset.

| Setting | `paper` (default) | `historical` |
| --- | --- | --- |
| Building the modeling and calibration sets | Three whole folds each. Calibration uses the next three folds cyclically. | Random 50/50 split of the rows remaining after the current test fold is removed. |
| CAECP-linear | Data-driven feasible warm start and the paper's quadratic term `||L.T @ r||²`. | Identity-based feasible start and the archived covariance update's `||L @ r||²` convention. |
| Calibration | CAECP and the distance-based baselines use the split-conformal order statistic. SEC and NEC use their empirical copula thresholds. MVCS uses the upstream calibration implementation. | Each method follows the corresponding legacy quantile convention. |

The historical protocol is for investigating the saved experiment outputs. Analytic gradients for SLSQP, explicit random seeds, and the version of the external MVCS code can affect the rerun. Estimator settings, random seeds, and smoke-test sizes are in [configs/experiments.json](configs/experiments.json).

For both protocols, EC is the fraction of test responses covered and PRV is the **median** of the per-sample prediction region volumes within each test fold, measured in standardized response coordinates. MVCS retains the original PyTorch convention of using the lower of the two middle values in an even-sized fold. The comparison and sensitivity tables report the mean and population standard deviation across folds. In these tables, `prv_mean` is the mean of the fold medians and `prv_std` is the standard deviation of those medians.

An output directory contains `run.json` with settings and environment details, `fold_metrics.csv`, `comparison.csv`, and the row IDs of the splits. The fold table stores the reported median as `prv` and the per-sample arithmetic mean as a diagnostic in `prv_mean_test`. Tables and plots use the reported PRV. The run also exports the first eight test regions at alpha 0.10 for fold 4 (or `--geometry-fold`). A failed run retains the fold records written so far and its incomplete status. Use a fresh output directory for a new run. Full runs and sensitivity scans can take substantial CPU time.

## Figures and tables

```bash
# Render all nine synthetic figures from their reference inputs.
caecp figures --source reference --out outputs/reference-figures

# Rerun the sensitivity, convergence, and timing studies.
caecp studies --out outputs/studies --threads 1

# Build the figures from recomputed results.
caecp figures --source run --run outputs/paper --studies outputs/studies --out outputs/paper-figures
```

Use `--numbers 5 6 7` to select figure numbers, or `caecp studies --study convergence` to select a study. The studies command also accepts `--quick` for a structural check, using a reduced modeling run and shorter convergence and timing grids.

| Figure | Data used by the plotting command |
| --- | --- |
| 4 | The archived CPM and NPM CSVs. Scatter coordinates use paired rows and a fixed subsampling seed. |
| 5 and 6 | A comparison CSV. The plotting command exports the same values as `table_05_cpm.csv` and `table_06_npm.csv`, with a column recording the within-fold PRV statistic. |
| 7 | NPM prediction-region geometry for alpha 0.10 and the selected fold. The reference file uses fold 4. |
| 8 and 9 | CAECP-linear regularization and CAECP-nonlinear network architecture grids on NPM. |
| 10 | CPM mean and precision factor MSE across modeling set sizes. |
| 11 and 12 | Training time as input or output dimension varies. A rerun records the current host and thread count. |

The reference plots are redrawn from [the stored inputs](reference/README.md). The reference comparison uses the values embedded in the scripts that generated Figures 5 and 6. The archive audit records which of those values can be traced to the fold outputs currently available. This lets readers inspect or redraw the paper values while comparing separate reruns.

## Method sources

- The empirical copula baselines follow the approach of Messoudi, Destercke, and Rousseau. [Copula-based conformal prediction for multi-target regression](https://doi.org/10.1016/j.patcog.2021.108101).
- The MVCS adapter uses the authors' external implementation. [Minimum Volume Conformal Sets for Multivariate Regression](https://arxiv.org/abs/2503.19068).
- The two-dimensional M-R2C2R comparison uses the residual-grid adaptation from MultiCP. [Reliable uncertainty quantification for 2D/3D anatomical landmark localization using multi-output conformal prediction](https://doi.org/10.1016/j.media.2026.103953).
