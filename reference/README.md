# Reference result provenance

These files provide the inputs for the reference rendering of Section 4.3. EC is stored as a fraction. PRV uses the reported standardized-output scale. In the original evaluation, the test-fold PRV is the median of its sample volumes. The summary columns `prv_mean` and `prv_std` describe these medians across folds. The archived MVCS evaluator uses the lower median for even-sized folds.

| File | Source in the original MultiCP workspace |
| --- | --- |
| `paper_comparison.csv` | The four arrays from each of `辅助图绘制/Numbercase1/Numbercase1_plot_table_results.py` and `辅助图绘制/Numbercase2/Numbercase2_plot_table_results.py`, which generated the graphics used in Figures 5 and 6. |
| `archive_comparison.csv` | Fold archives in `results/_Numbercase1_*` and `results/_NumberCase2_*`. For SEC, NEC, SGE, and NLE the last fold stores the accumulated metric sequence. M-R2C2R uses the mean of the coverage indicators and the median of the sample areas within each fold. |
| `regions_npm.json` | The first eight sample regions from the eight NPM files for alpha 0.10 and zero-based fold 4. The original Figure 7 reads the old linear-result filename. The stored geometry retains that output's provenance. |
| `sensitivity_caecp-linear.csv` | `convex_sensitivity_analysis/results/_NumberCase_GridSearch_convex_0.05/grid_search_summary_NumberCase.csv`. Its 49 parameter pairs match Figure 8. |
| `sensitivity_caecp-nonlinear.csv` | `NN_sensitivity_analysis/results/_NumberCase_PCPN_KFold_0.05/sensitivity_analysis_results.csv`. Its 16 network architectures match Figure 9. |
| `convergence.csv` | The arrays in `data/Numbercase1/Plot_convergence_convex.py` and `Plot_convergence_nn.py` for Figure 10. |
| `scalability.csv` | The logs embedded in `Different_input_output_exper/Plot_scalability_experiments.py` and `Plot_scalability_experiments_nn.py` for Figures 11 and 12. |

## Comparison with the saved folds

The 64 paper comparison combinations include 28 that match at display precision, 9 with differences, and 27 with missing fold archives. The precision check uses 0.005 percentage points for EC and 0.005 PRV units, with a small allowance for floating-point rounding.

- For CPM, the archived M-R2C2R folds cover alpha 0.10. The other seven methods have archived folds at all four levels.
- For NPM, archived main comparisons cover alpha 0.10. For example, the saved MVCS folds give a PRV of about 2.80 compared with the 2.95 recorded in Figure 6's source.
- The Figure 8 and 9 numerical grids come from the NPM summary files. The original linear sensitivity entry point currently selects a different dataset in the private workspace.
- For Figure 4, the code draws the data ellipses again using paired response coordinates. For Figures 5–12, the numerical or geometric inputs are taken from the source files above.
