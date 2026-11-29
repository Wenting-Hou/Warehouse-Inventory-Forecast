# RQ3 — Forecast-Based Inventory Policy Optimization

## Overview

**Research Question 3:** Which forecasting approach achieves higher service levels with less inventory?

RQ3 compares forecast-driven replenishment policies under different demand segments, product families, supplier lead times, and shelf-life assumptions. The primary decision rule is to identify policies meeting a **95% unit fill-rate target** and, among those policies, select the one with the lowest average inventory. Lost units and spoiled units provide additional operational outcomes.

The simulation engine is implemented in `src/rq3_engine.py`, the batch runner in `scripts/04_run_real_series.py`, and the interactive dashboard in `rq3_dashboard.py`. The refined batch results and consolidated visualisations are the basis for the final RQ3 analysis. Dashboard-specific descriptions refer to the existing interface; dashboard parity with the refined batch workflow has not been verified.

## 1. Benchmark Data and Demand Segmentation

The project uses the **3,000 store–item series already selected** in `data/processed/chosen_series_3000.csv`: **750 series per demand segment** (Smooth, Erratic, Intermittent, and Lumpy). This is an existing benchmark selection, not a new sample to generate in the dashboard.

Product-family metadata is available in `data/processed/items.parquet`. The processed panel, calendar, and store information are stored under `data/processed/`. The dashboard's sidebar filters select a subset of the benchmark by demand segment, product family, store, and item.

A dashboard evaluation of 20, 100, or another number of series is a **subset of the selected benchmark**, not the benchmark's total size. Every comparison should report the number of successfully evaluated series. All three forecasting methods should be compared on the same series and held-out weeks.

The equal-sized segment sample is designed for comparisons across demand types; its unweighted aggregate is **not representative of the full population's segment distribution**. Segment-specific results should be reported, and population-level claims require appropriate weighting.

## 2. Forecasting Methods

Three forecasting benchmarks are evaluated:

- **Moving Average (4-week; MA-4):** Uses the four most recent eligible observations, with recursive predictions for multiweek horizons.
- **Seasonal Naive (52-week):** Uses the observation 52 eligible positions earlier in the current implementation. This may differ from the same *calendar week* in the prior year when observations are excluded.
- **Classic Croston (α = 0.10):** Estimates intermittent demand using smoothed positive demand sizes and intervals.

The refined RQ3 run uses the three internal engine benchmarks above; it does not consume revised RQ2 forecast exports or LightGBM predictions. Forecast accuracy metrics are not inventory-policy results.

## 3. Weekly Inventory Simulation

For each simulated week, the engine:

1. Receives deliveries scheduled for the beginning of the week.
2. Fulfills recorded weekly demand from available inventory using first-in, first-out (FIFO) allocation.
3. Records fulfilled demand and unmet demand (lost units; no backorders).
4. Removes stock that expires at the end of its shelf-life week.
5. Updates eligible forecasting history after observing the week's demand.
6. Forecasts each week through the arrival week and places a shelf-life-aware replenishment order at the end of the week.

An order placed at the end of week **t** with lead time **L** arrives at the beginning of week **t + L**, before that week's demand. Supplier lead-time scenarios are **1, 2, 3, and 4 weeks**.

Historical sales are used as a **proxy for demand**. Historical stockouts may have suppressed observed sales, so simulated lost units are not direct measurements of real-world lost sales.

## 4. Shelf-Life-Aware Forecast-Based Replenishment

The refined policy (`shelf_life_aware_v2`) distinguishes products with modeled expiration from those without it. Let `f_h` denote the forecast for week `t+h`, `L` the lead time, `z` the calibrated safety multiplier, and `sigma` the sample standard deviation of the most recent 13 eligible demand observations (zero when fewer than two observations are available).

### Nonperishable products — `lead_time_demand`

- Safety stock = `z * sigma * sqrt(L)`.
- Target stock = `ceil(sum(f_1, ..., f_L) + safety stock)`.
- Inventory position = ending on-hand stock + outstanding orders.
- Order quantity = `max(0, target stock - inventory position)`.

### Perishable products — `arrival_week_demand`

- Safety stock = `z * sigma`.
- Target stock = `ceil(f_L + safety stock)`.
- Project usable stock at the beginning of week `t+L` using current batches, scheduled receipts, forecast consumption and FIFO expiration before arrival.
- Order quantity = `max(0, target stock - projected usable stock)`.

For one-week shelf life, projected usable stock is zero. For longer shelf lives, the projection credits only inventory expected to remain usable at arrival. It does not use future actual demand or mutate the actual inventory state. This avoids ordering an entire lead-time demand quantity for products that may expire before it can be sold.

Targets are rounded upward using `ceil()`, a simplifying assumption for continuously measured units.

## 5. Product-Family Shelf Life and Spoilage

The simulator models shelf life by product family:

| Product family | Assumed shelf life |
| --- | ---: |
| BREAD/BAKERY, DELI, PREPARED FOODS | 1 week |
| SEAFOOD, MEATS, POULTRY | 1 week |
| DAIRY | 2 weeks |
| EGGS | 3 weeks |
| Other families | No modeled expiration |

Inventory is tracked by arrival batch. Older stock is used first, and any unsold units reaching the end of their shelf-life week are removed as **spoiled units**. The dashboard supports a **−1, 0, or +1 week** shelf-life sensitivity adjustment for modeled perishable families, with a minimum of one week.

These shelf lives are **modeling assumptions**, not observed item-specific expiration dates. A nonperishable family's zero simulated spoilage means expiration was not modeled; it does not establish that actual waste is zero.

## 6. Calibration and Held-Out Testing

The project retains the existing chronological training, validation, calibration, and test structure.

### Calibration

Each forecasting method is evaluated over the safety multiplier grid `[0, 0.5, 1, 1.5, 2, 3, 4]` on the calibration period. Candidates reaching **at least 95% unit fill rate** are considered feasible; among them, the candidate with the lowest average inventory is selected (ties favor the smaller multiplier). If none meets the target, the highest-fill-rate candidate (ties favor lower average inventory) is retained for evaluation and marked **not feasible**.

Calibration is used for parameter selection, **not** as unbiased out-of-sample evidence.

### Held-out test

The selected safety multiplier is frozen before testing. Forecasts are updated sequentially as eligible observations become available; future test demand cannot influence earlier orders. The same store–item series and test period must be used for each method.

The **held-out test results** are the basis for RQ3's main comparisons. A method should not be called the *best feasible policy* unless it meets the stated service target in the comparison being reported.

## 7. Initial Inventory Assumptions

Calibration and test are initialized independently from eligible observations preceding their respective periods. All models and calibration candidates share the same initial stock and scheduled receipts within a series and lead-time scenario. Initial stock is treated as fresh.

Let `mu` and `sigma` be the mean and sample standard deviation of up to 13 recent eligible observations. The fixed initialization safety multiplier is 1.0, independent of the calibrated multiplier.

- **Nonperishable:** initial on-hand stock = `ceil(mu * L + sigma * sqrt(L))`; empty initial pipeline.
- **Perishable:** initial on-hand stock = `ceil(mu + sigma)`; the same quantity is scheduled to arrive at the beginning of each simulation week indexed 1 through `L-1` (the first week is indexed 0). This bridges the period before new orders can arrive.

For `L=1`, both policies have an empty initial pipeline. Starting inventory is estimated rather than observed, and the two periods do not represent uninterrupted physical inventory carryover.

## 8. Excluded Weeks

Weeks marked `exclude_week=True` remain in the physical simulation timeline: deliveries, stock depletion, orders, and expiration can still occur. However, excluded observations do **not** update eligible forecast history and are excluded from scored performance metrics. Eligible zero-sales weeks remain in forecasting history and scoring.

Removing excluded observations from a simple history sequence can alter the calendar alignment of the 52-week Seasonal Naive method. This is a methodological limitation when interpreting seasonal comparisons.

## 9. Inventory Performance Metrics

| Metric | Definition | Preferred direction |
| --- | --- | --- |
| `fill_rate` | Fulfilled demand divided by total scored demand | Higher; target ≥ 95% |
| `average_stock` | Mean weekly midpoint inventory across scored observations | Lower, subject to service target |
| `lost_units` | Total simulated unmet demand during scored weeks | Lower |
| `spoiled_units` | Total expired unsold stock during scored weeks | Lower |

Weekly midpoint inventory is calculated using stock available after deliveries and ending stock after sales and spoilage. For multi-series summaries, **pooled unit fill rate** is total fulfilled units divided by total demand; average inventory is averaged over scored series-weeks; lost and spoiled units are summed. Fill rate is undefined when scored demand is zero; do not treat it as zero or as meeting the target. Also report the **share of individual series meeting 95%**, because a high pooled fill rate can conceal poor service on some items.

The metrics use different aggregation scales: average inventory is a mean, while lost and spoiled units are totals. Compare them with the evaluated series count and scored weeks visible.

## 10. Family, Segment, and Lead-Time Comparisons

The dashboard supports comparison by **forecasting method, demand segment, product family, and supplier lead time**. Sidebar selections determine the scope of the evaluated series; Tab 1 presents the corresponding policy trade-offs, and the family/segment analysis summarizes results at broader levels.

The primary comparison is **unit fill rate versus average inventory**, with lost units and spoilage as supporting measures. Family–segment groups with small evaluated counts should be interpreted cautiously. Changes in the winning model across quick samples are preliminary sampling variation, not definitive evidence that a method is universally superior.

For the final benchmark, evaluate the eligible selected series using the same test protocol for all three methods. Across 3,000 series, three methods, and four lead-time scenarios, there are **up to 36,000 series–method–lead-time test records**, assuming every evaluation succeeds.

## 11. Research Limitations

- **Observed sales versus true demand:** Recorded sales may understate demand during historical stockouts.
- **Shelf life:** Product-family expiration periods are assumed, not observed item-level dates.
- **Supplier lead times:** Lead times of 1–4 weeks are fixed scenarios rather than observed supplier variability.
- **Initial inventory:** Starting stock and scheduled initial deliveries for perishables are estimated assumptions.
- **Seasonal alignment:** Excluding weeks can shift the 52-observation seasonal lag away from the matching calendar week.
- **Calibration:** Selecting safety multipliers per series can overfit short calibration periods.
- **Sampling:** Equal segment representation in the 3,000-series benchmark is not population weighting.
- **Costs:** Monetary holding, shortage, and spoilage costs are not explicitly optimized.
- **Disruptions:** Standard fixed lead-time scenarios do not, by themselves, model supplier disruptions or other exceptional events.

## 12. Research Interpretation

Forecast accuracy alone does not determine inventory performance. A model with lower prediction error may not provide the best combination of service reliability, inventory efficiency, and spoilage outcomes once its forecasts are used in replenishment decisions.

**Primary decision criterion:** Among policies meeting the **95% unit fill-rate target** on held-out test data, identify the one with the **lowest average inventory** for the reported comparison scope. Report lost units, spoiled units, sample size, and the share of series meeting the target alongside the selected policy.


## 13. Refined Batch Experiment and Coverage

Run from the repository root (for a new experiment; do not overwrite the completed run):

```bash
python scripts/04_run_real_series.py --sample-size 3000 --lead-times 1 2 3 4 --shelf-adjustment 0
```

The default refined output directory is `outputs/RQ3/refined/n3000_L1-2-3-4_shelf+0/`. The existing completed run does not need to be repeated to generate figures.

| Measure | Refined run |
| --- | ---: |
| Selected series | 3,000 |
| Evaluated series | 2,928 |
| Excluded series | 72 |
| Expected series–lead-time scenarios | 12,000 |
| Completed scenarios | 11,712 |
| Recorded unsuccessful scenarios | 288 |
| Successful test model rows | 35,136 |
| Coverage | 97.6% |

The recorded reasons in `failures.csv` are `No scored test weeks` (200 scenarios, 50 series) and `No scored calibration weeks` (88 scenarios, 22 series). These are recorded first failure reasons; some series may lack eligible observations in both periods. All four lead times were excluded for each affected series. No other execution error was reported in the supplied diagnostic output. The original failure classification and CSV are retained without migration or rerun.

| Demand segment | Selected | Excluded | Evaluated |
| --- | ---: | ---: | ---: |
| Smooth | 750 | 2 | 748 |
| Erratic | 750 | 9 | 741 |
| Intermittent | 750 | 30 | 720 |
| Lumpy | 750 | 31 | 719 |
| Total | 3,000 | 72 | 2,928 |

Exclusions disproportionately affect intermittent and lumpy series (61 of 72 exclusions). Conclusions apply to completed cases and may be affected by selection bias. Do not replace excluded series to restore sample size. Compare baseline and refined policies on matched completed series–lead-time scenarios.

### Output files

- `sample.csv`: selected benchmark series.
- `test_results.csv` and `calibration_results.csv`: model-level metrics.
- `failures.csv`: recorded unsuccessful scenarios and reasons.
- `summary_*.csv`, `preferred_*.csv`, `series_winners.csv`, `win_rates.csv`: aggregate and individual comparisons.
- `calibration_test_comparison.csv`, `calibration_robustness_*.csv`, `safety_multiplier_distribution.csv`: supporting calibration diagnostics.

## 14. Consolidated Visualisations

Place `visualise_rq3.py` in `outputs/RQ3/refined/visualisations/` and run:

```bash
python outputs/RQ3/refined/visualisations/visualise_rq3.py
```

The script reads `test_results.csv` and, when available, `failures.csv` from the refined run directory. It loads and validates paired comparisons once, reports exclusions once, and computes summaries directly from the model-level test records. It does not rerun the simulation. Optional arguments `--results-dir` and `--out-dir` override the default input and figure directories.

Figures are saved under `outputs/RQ3/refined/visualisations/figures/`:

| Figure | Purpose |
| --- | --- |
| `01_overall_tradeoff.png` | Overall service–inventory trade-off by lead time |
| `02_segment_tradeoff.png` | Trade-off by demand segment |
| `03_perishable_tradeoff.png` | Perishable versus nonperishable comparison |
| `04_segment_preferred.png` | Preferred feasible model by segment and lead time |
| `05_family_segment_preferred.png` | Preferred feasible model by family, segment and lead time |
| `06_feasibility_win_rates.png` | Individual scenario feasible-model win shares by lead time |

Group-level preferred models use pooled fill rate and scored-week-weighted average on-hand stock. Individual wins use each scenario's own fill rate and average stock; ties split win credit equally. No feasible model and undefined service are separate outcomes. Group-level feasibility does not imply every series meets the target. Test-period winners are retrospective comparisons, not a model-selection rule validated for future deployment.

Figures 01, 02 and 04 are the primary research figures; the remaining figures provide supporting detail. Actual refined CSV validation and interpretation of the generated figures remain pending. No winning forecasting approach is asserted here without inspecting the refined results.
