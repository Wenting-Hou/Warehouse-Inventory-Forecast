# Favorita Demand Forecasting and Inventory Simulation

DSBA/HCIP 6156 Applied Machine Learning, UNC Charlotte, Fall 2026.
Team: Tim Goncharov, Wenting Hou, Wenya Perry.

## Business question

When do better demand forecasts lead to better inventory decisions, and how does that depend on
how regularly a product sells?

## Research questions

1. **RQ1.** Which store-item series sell steadily and which sell rarely or in bursts? (demand segments)
2. **RQ2.** Which method forecasts weekly demand and its uncertainty best, by segment and horizon?
3. **RQ3.** Which ordering policy reaches a 95% fill rate with the least stock, including spoilage for fresh food?
4. **RQ4.** How do the forecasts hold up during the April 2016 Ecuador earthquake?

## Main results

- **Forecasting (RQ2).** LightGBM (median) has the lowest population-weighted WAPE (weighted absolute
  percentage error) at every horizon: 27.2% one week ahead and 22.7% four weeks ahead, against
  30.9% and 26.7% for a 4-week moving average (MA-4). It wins 15 of 16 segment and horizon cells.
  Its 95% quantile covers 93.6% to 96.4% of outcomes by segment.
- **Inventory (RQ3).** At the same 95% fill target, ordering from LightGBM's quantile forecasts needs
  22% to 34% less stock than MA-4 (1.16 vs 1.75 weeks of cover with 1-week delivery). For fresh food
  with 1-week delivery it also throws away less (28% vs 33% of units received).
- **Earthquake (RQ4).** All methods got worse in the earthquake weeks; LightGBM stayed best
  (WAPE 25.0% to 29.1% one week ahead, MA-4 26.7% to 32.9%).

## Report

The final report is `report/DSBA_6156_Final_Report.pdf`. Every number in it comes from the scripts and
output tables in this repository (see Pipeline below).

## Live app

https://timagonch-favorita-inventory-simulator.hf.space

Runs any of the 3,000 sampled store-item series through the simulator with each method, with plain-language
views for a store manager and for leadership. Code is in `app/` (see `app/README.md`).

## Repository layout

| Path | What it holds |
|---|---|
| `config/project.yaml` | Agreed settings: dates, splits, horizons, policy rules, shelf lives |
| `src/` | Shared code, including the inventory simulator `rq3_engine.py` |
| `scripts/` | The pipeline, run in the order below |
| `tests/` | `python -m pytest -q` |
| `outputs/` | Result tables and figures (small CSV and PNG files only) |
| `report/` | Final report (PDF), plus the scripts that built the first report and slide drafts |
| `app/` | The Hugging Face Space app (code only) |
| `data/` | Not in Git, see `data/README.md`, `data/FEATURES.md` and `data/FORECASTS.md` |

## Pipeline

Run from the repository root.

| Step | Script | Output |
|---|---|---|
| 1 | `scripts/01_build_panel.py` | Weekly store-item panel from the raw Kaggle files |
| 2 | `scripts/02_eda_summary.py` | EDA numbers and figures |
| 3 | `scripts/03_segments_benchmarks.py` | Demand segments and the 3,000-series sample (750 per segment) |
| 4 | `scripts/05_build_features.py` | Feature table, one row per series and forecast week |
| 5 | `scripts/model_refine/01_segments_benchmarks_revised.py` | MA-4, seasonal naive and Croston forecasts and scores |
| 6 | `scripts/model_refine/02_lightgbm_quantile.py` | LightGBM median and quantile forecasts |
| 7 | `scripts/model_refine/03_arima_ets.py` | ARIMA and ETS forecasts and scores |
| 8 | `scripts/06_rq3_final.py` | Final RQ3 run: 7 policies, lead times 1 to 4 weeks (`outputs/RQ3/final`) |
| 9 | `scripts/07_rq4_earthquake.py` | Earthquake comparison (`outputs/RQ4`) |
| 10 | `scripts/08_report_figures.py` | Report and slide figures (`outputs/report_figures`) |
| 11 | `scripts/09_shelf_life_sensitivity.py` | Shelf-life sensitivity for fresh food (`outputs/RQ3/shelf_life_sensitivity`) |

`scripts/04_run_real_series.py` and `scripts/visualisation_NOT_IN_USE/` are the earlier RQ3 version,
kept for the record (see `README_RQ3.md`). `Project_knowledge.md` is the September planning document,
also kept for the record; where it differs from this README or the report, the report is current.

## Data

Corporación Favorita Grocery Sales Forecasting (Kaggle):
https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting

Raw and processed data are never stored in Git. Download the Kaggle files into `data/raw` and rebuild
everything with the pipeline above (`data/README.md` has the steps). The team also keeps a copy of the
processed files on a private Drive folder.

## Setup

```
pip install -r requirements.txt
python -m pytest -q
```
