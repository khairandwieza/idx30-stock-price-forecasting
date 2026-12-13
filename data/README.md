# Data and archived inputs

## Source files

| Input | Provider and retrieval | Local filename and format |
|---|---|---|
| IDX30 constituent list | Indonesia Stock Exchange announcement Peng-00220/BEI.POP/10-2024, dated October 25, 2024. The archived tickers are in notebook 01. | The list is encoded in notebook 01. |
| Stock OHLCV | [Yahoo Finance](https://finance.yahoo.com/) through [yfinance](https://github.com/ranaroussi/yfinance), with `.JK` tickers and `auto_adjust=False`. Notebooks 01 and 02 document the download and repair flags. | The notebook writes and reads its authorized local price snapshot. |
| Financial stress | [OFR Financial Stress Index](https://www.financialresearch.gov/financial-stress-index/), daily index. | `fsi.csv` with `Date` and `OFR FSI`. |
| U.S. economic policy uncertainty | [Economic Policy Uncertainty](https://www.policyuncertainty.com/us_monthly.html), use the U.S. **daily** download. | `All_Daily_Policy_Data.csv` with `day`, `month`, `year`, and `daily_policy_index`. |
| Geopolitical risk | [Caldara and Iacoviello's daily recent GPR](https://www.matteoiacoviello.com/gpr.htm), with links to the Excel file and previous vintages. | `data_gpr_daily_recent.csv`, semicolon-delimited with `date` or `DAY`, and `GPRD`, `GPRD_ACT`, `GPRD_THREAT`. |

Place approved source files in the artifact root before using notebook 01. If converting a publisher workbook to CSV, export the daily observations and keep those headers. Converted or newly downloaded files may have revised values or different byte hashes. The [snapshot checksums](snapshot-checksums.csv) document the archived vintage.

Source datasets stay local. Yahoo-sourced OHLCV is subject to the provider's terms and the [yfinance data-use note](https://github.com/ranaroussi/yfinance#download-market-data-from-yahoo-finances-api). The [OFR legal notice](https://www.financialresearch.gov/legal-notices/) describes permissions and third-party materials. The EPU source provides downloads and citation information. It does not establish a redistribution grant for the particular snapshot used here. GPR's source identifies its material as CC BY and credits Caldara and Iacoviello. Its original snapshot also stays in the local archive to keep a single data-provisioning workflow.

## Using the original archive

Use authorized local copies and preserve the original folder layout. For stable names in this repository, place the prediction-audit export in `prediction_audit/` and the nine-pair statistical export in `statistical_testing/`. The author can recognize the originals from the folders containing `status_replay.csv` and `uji_DM_HAC_9_kombinasi.csv`, respectively. Copy or rename the folders in the new artifact root, leaving the original archive intact.

| Location under the artifact root | Content consumed by the notebooks |
|---|---|
| `Eksperimen_TA_Dokumentasi_final/run_close_raw_samedate_25_seed42/input_snapshot/` | Initial source files and raw unadjusted price pickle. |
| `Eksperimen_TA_Dokumentasi_repair/run_close_repair_xidx_25_seed42_v1/quality_gate/` | Approved candidate manifest and audit reports, quarantine panel, and historical download caches. |
| `Eksperimen_TA_Dokumentasi_repair/run_close_repair_xidx_25_seed42_v2_karantina/` | Frozen audit mirror, final one-session metrics and model artifacts. |
| `Eksperimen_TA_MULTI_HORIZON_MANDIRI_V1/` | Five- and ten-session models, manifests, and results. |
| `Eksperimen_TA_XGBOOST_DIAGNOSTIK_ORIGINAL_V1/` | Original configuration validation curves and fold metrics. |
| `Eksperimen_TA_XGBOOST_DIAGNOSTIK_ES_REG_V1/` | Original/ES-only/ES-Reg comparison metadata and the saved candidate artifacts used in the report. |
| `Eksperimen_TA_FINAL_KONSOLIDASI_1_5_10_V1/` | Archived evaluations, with the main results under `terbaru_es_reg/`. |
| `prediction_audit/` | Verification tables, row-level prediction evidence, and saved signed SHAP attributions. |
| `statistical_testing/` | Nine-pair test tables, bandwidth sensitivity and sequence evidence. |

The [model and prediction manifest](model-artifact-checksums.csv) names and identifies the 18 main checkpoints and their test prediction files by SHA-256. Use only trusted local pickles, joblib scalers and checkpoints. The repository's summary tables and chart copies are sufficient to review the results. Exact prediction replay requires the archived inputs, checkpoint and compatible libraries.

## Files kept outside Git

- Source downloads, frozen row-level panels, normalization artifacts, date-by-date predictions and losses, per-window SHAP and input examples. These include source data or values that can expose individual underlying observations.
- Report Figures 3.2, 3.5, 3.6, 4.1, 4.7 and 4.10. These show original trajectories, row-level observations, or the input matrix. The figure manifest records their checksums and the notebooks that produce them from authorized local data.
- Original trained models, Optuna SQLite databases and incomplete or preliminary runs. The repository includes the selected hyperparameters, final-fit lengths, archive hashes, completed-trial summaries, and the Original/ES-only/ES-Reg diagnostics cited in the thesis.
- The thesis itself, bibliography collection, local logs, notebook metadata unrelated to reproduction, personal files, editor settings and old development history.
