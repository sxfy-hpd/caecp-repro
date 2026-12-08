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

