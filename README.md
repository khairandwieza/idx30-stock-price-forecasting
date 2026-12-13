# IDX30 Stock Price Forecasting

**Original thesis title**

Prediksi Harga Saham Indonesia IDX30 Menggunakan Algoritma LSTM-Attention dengan Variabel Makroekonomi Eksternal FSI, EPU, dan GPR

**Author**

Khairan Dwieza Ansari, Faculty of Informatics, Telkom University

This undergraduate research study forecasts the closing prices of 25 Indonesian equities. It compares three models at three trading-session horizons, measures the incremental predictive value of five external indicators, and uses SHAP to examine how fitted models use those indicators.

## Design

- **Universe and sample.** The IDX30 list effective from November 2024 through January 2025 defines the candidate universe. Historical coverage and data quality checks leave 25 fixed constituents. Daily OHLCV is from Yahoo Finance. The [data guide](data/README.md) documents the original sources, filenames, and archive layout.
- **Target and horizons.** Predict the observed, unadjusted closing price 1, 5, or 10 trading sessions after the last input session. Each model predicts directly at its assigned horizon, using a separately selected historical lookback.
- **Scenarios.** A uses Open, High, Low, Close, and Volume. B adds OFR FSI, U.S. daily EPU, and the daily GPR aggregate, acts, and threats series.
- **Models.** XGBoost, conventional LSTM, and LSTM with temporal Attention. One fitted model is shared across stocks for each algorithm, scenario, and horizon. The main XGBoost results use early stopping during validation and explicit regularization (ES-Reg). Original and ES-only appear in the sensitivity results.
- **Chronology.** The January 2015–December 2022 training period contains five expanding-window validation folds. January 2023–December 2024 is the test period. Normalization is fitted by stock on the relevant training data. The quality audit preserves observed closes for targets, and the input-window audits check the fold boundaries and forecast origins.
- **Optimization.** Optuna TPE uses 20 completed trials per main study, minimizing the mean validation RMSE on the normalized scale. The chosen neural epoch count and XGBoost boosting rounds come from the validation procedure. The archive separates the selected configurations from the additional XGBoost candidates.

## Results

The full test sets have 11,900, 11,800, and 11,675 stock–session pairs per configuration at 1, 5, and 10 sessions, respectively. The lowest full-test RMSE at each horizon was:

| Horizon | Configuration | RMSE (IDR) |
|---|---|---:|
| 1 session | LSTM-Attention, B | 171.32 |
| 5 sessions | LSTM, A | 340.80 |
| 10 sessions | LSTM, B | 493.46 |

For direct comparisons across horizons, the shared forecast origins contain 467 sessions for each of 25 stocks, totaling 11,675 pairs per configuration. A negative change in RMSE favors Scenario B.

| Model | 1 session | 5 sessions | 10 sessions |
|---|---:|---:|---:|
| XGBoost ES-Reg | +1.45% | −0.26% | +0.95% |
| LSTM | +43.50% | +8.01% | −2.52% |
| LSTM-Attention | −12.63% | −4.95% | −1.96% |

The pooled RMSE and the count of improving stocks can move in different directions. For LSTM-Attention at one session, pooled RMSE falls even though only five stocks improve. The archived [stock-level RMSE and SSE](results/tables/comparison/stock_rmse_and_sse.csv) shows how changes in stock-level squared errors contribute to the pooled result. See also [annual and individual-stock metrics](results/tables/), [validation and hyperparameters](results/tables/optimization/), and [XGBoost and generalization diagnostics](results/tables/diagnostics/).

### Paired inference

For each model and horizon, the difference in squared forecast error (A minus B) is averaged across stocks for each common forecast origin. A two-sided DM-type statistic uses a Newey–West estimate of the long-run variance with Bartlett weights. The main bandwidths are 5, 5, and 9 for the three horizons. Holm adjustment covers the nine comparisons at the 5% level. In the main specification, B has lower loss for LSTM-Attention at one and five sessions, and higher loss for XGBoost at one session and LSTM at one and five sessions. At ten sessions each adjusted p-value exceeds 0.05. [Main tests](results/tables/statistics/main_dm_hac_holm.csv) · [Supporting bandwidth sensitivity](results/tables/statistics/bandwidth_sensitivity.csv)

### SHAP

The archive contains results from 50 test windows per configuration, with one window per stock and target year. XGBoost uses TreeExplainer, and the neural models use KernelExplainer. Signed lag-level attributions are summed by feature within a window, then absolute feature attributions are averaged across the sample. The external-feature shares for LSTM-Attention in Scenario B are 7.94%, 6.90%, and 4.38% of total absolute attribution at the three horizons, respectively. These summaries describe fitted-model behavior. Predictive value is assessed by the A/B evaluation. [Saved feature attributions](results/tables/shap/attribution_summary.csv) · [OHLCV and external shares](results/tables/shap/ohlcv_external_shares.csv)

## Reproduction guide

| Notebook | Role |
|---|---|
| [01 Data collection](notebooks/01_data_collection.ipynb) | Download the unadjusted price snapshot, freeze the external files, and assemble the first panel. |
| [02 Data quality](notebooks/02_data_quality.ipynb) | Audit trading sessions and OHLCV, apply the reviewed quarantine, and freeze the final candidate panel. |
| [03 Exploratory analysis](notebooks/03_exploratory_data_analysis.ipynb) | Describe the final panel, price and indicator trends, and contemporaneous correlations. |
| [04 One-session models](notebooks/04_one_session_models.ipynb) | Windowing, five-fold Optuna search, final fitting, prediction, and SHAP for the one-session experiment. |
| [05 Multi-horizon models](notebooks/05_multi_horizon_models.ipynb) | Use the frozen one-session archive and implement the five- and ten-session experiments. |
| [06 Original XGBoost diagnostics](notebooks/06_xgboost_original_diagnostics.ipynb) | Archive-based diagnostics and source for the fixed-round XGBoost validation curves. |
| [07 XGBoost early stopping and regularization](notebooks/07_xgboost_early_stopping_regularization.ipynb) | Implement ES-only and ES-Reg and save candidate metrics, predictions, and SHAP. |
| [08 Final evaluation](notebooks/08_final_evaluation.ipynb) | Consolidate the 18 main configurations, audit window counts, evaluate full and common samples, and summarize stock-level errors, annual results, and SHAP. |
| [09 Prediction audit and scenario comparison](notebooks/09_prediction_audit_and_scenarios.ipynb) | Verify hashes, replay predictions, check future-input perturbations, and produce the A/B and stock-level evidence. |
| [10 Statistical testing](notebooks/10_statistical_testing.ipynb) | Implement the paired DM-type HAC/Holm tests and bandwidth sensitivity. Assemble sequence and SHAP evidence. |

Use the saved notebook outputs and [results](results/) to inspect findings without executing notebooks. The [figure manifest](results/figure-provenance.csv) links each report image to its generator or original illustration. The [report table index](results/report-tables.csv) and [table manifest](results/table-provenance.csv) link Chapter IV tables to preserved CSVs and archival paths. Figure cells are identified by their stable notebook cell IDs.

### Local setup

Use Python 3.13.4 on a platform with compatible TensorFlow and XGBoost wheels. The original environment was macOS and the archival notebooks use POSIX file locking.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In VS Code, select the virtual environment as the Jupyter kernel. For a standalone browser interface, install JupyterLab with `python -m pip install jupyterlab`, then launch `jupyter lab` from the repository root. JupyterLab is a viewer dependency, separate from the research versions.

The notebooks use the ignored `local/` directory by default. Set `IDX30_ARTIFACT_ROOT` to use a dedicated archive copy in another location. The paths, checksums and exact artifact dependencies are in the [data guide](data/README.md).

- **Inspect and render.** Use the delivered tables and figures. The scripts under `src/` render the report plots from archived summaries. For example, `python src/plot_metrics.py` writes into `local/rendered_figures/`. The signed SHAP figure uses the locally held signed attributions.
- **Replay the original evaluation.** Provision the frozen files and saved experiment artifacts first. Notebook 03 runs against the frozen panel. Notebooks 08 and 09 use the saved models or predictions. Notebook 10 documents and can reproduce the statistical analysis from the audited predictions.
- **Rebuild.** The order for a separate replication is 01 → 02 → 04 → 05 → 06 → 07 → 08 → 09 → 10. Notebook 03 can run after notebook 04 freezes its input mirror. Training and attribution cells in 04–07 perform computations when outputs are absent. Use a disposable artifact copy for any replay that writes outputs, and retain the original archived predictions for thesis verification.

## Scope and limitations

The analysis concerns a fixed set of IDX30 constituents and a single chronological test period. External series were aligned using their observation dates and carried forward where specified. Historical publication times, time zones and point-in-time vintages were incompletely verified. The XGBoost candidate protocol was developed after inspecting the Original results, so its comparison on the same 2023–2024 period is a sensitivity analysis. The test and SHAP findings are specific to the tested models, samples and horizons.

Study code and derived outputs are provided for thesis review. Permission for reuse or redistribution of the study code should be obtained from the author. Third-party data and libraries retain their respective terms. See the [data guide](data/README.md).

## Key references

- Hochreiter and Schmidhuber (1997), [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735).
- Bahdanau, Cho, and Bengio (2015), [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473).
- Chen and Guestrin (2016), [XGBoost](https://doi.org/10.1145/2939672.2939785).
- Monin (2019), [The OFR Financial Stress Index](https://doi.org/10.3390/risks7010025). Baker, Bloom, and Davis (2016), [Measuring Economic Policy Uncertainty](https://doi.org/10.1093/qje/qjw024). Caldara and Iacoviello (2022), [Measuring Geopolitical Risk](https://doi.org/10.1257/aer.20191823).
- Lundberg and Lee (2017), [A Unified Approach to Interpreting Model Predictions](https://papers.nips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).
- Diebold and Mariano (1995), [Comparing Predictive Accuracy](https://doi.org/10.1080/07350015.1995.10524599). Newey and West (1987), [HAC Covariance Matrix](https://doi.org/10.2307/1913610). Holm (1979), [Sequential Multiple Testing](https://doi.org/10.2307/4615733).
- Qu, Timmermann, and Zhu (2024), [Comparing Forecasting Performance with Panel Data](https://doi.org/10.1016/j.ijforecast.2023.08.001).
