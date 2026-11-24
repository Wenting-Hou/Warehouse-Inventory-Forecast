# RQ3 — Forecast-Based Inventory Policy Optimization

## Overview

**Research Question 3:** Which forecasting approach achieves higher service levels with less inventory?

RQ3 compares forecast-driven replenishment policies under different demand segments, product families, supplier lead times, and shelf-life assumptions. The primary decision rule is to identify policies meeting a **95% unit fill-rate target** and, among those policies, select the one with the lowest average inventory. Lost units and spoiled units provide additional operational outcomes.

The simulation engine is implemented in `src/rq3_engine.py`, with the interactive dashboard in `rq3_dashboard.py`.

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

`data/processed/benchmark_results.csv` contains aggregate forecasting benchmark metrics, **not** the simulator's weekly inventory traces or held-out inventory-policy results.

## 3. Weekly Inventory Simulation

For each simulated week, the engine:

1. Receives deliveries scheduled for the beginning of the week.
2. Fulfills recorded weekly demand from available inventory using first-in, first-out (FIFO) allocation.
3. Records fulfilled demand and unmet demand (lost units; no backorders).
4. Removes stock that expires at the end of its shelf-life week.
5. Updates eligible forecasting history after observing the week's demand.
6. Forecasts lead-time demand and places a replenishment order at the end of the week.

An order placed at the end of week **t** with lead time **L** arrives at the beginning of week **t + L**, before that week's demand. Supplier lead-time scenarios are **1, 2, 3, and 4 weeks**.

Historical sales are used as a **proxy for demand**. Historical stockouts may have suppressed observed sales, so simulated lost units are not direct measurements of real-world lost sales.

## 4. Forecast-Based Order-Up-To Policy

The replenishment target is:

**Target stock = Forecast demand during lead time + Safety stock**

The order quantity is based on the gap between target stock and the current inventory position, including outstanding orders. The safety-stock component uses recent eligible demand variability, a calibrated safety multiplier, and the lead-time assumption.

The simulator currently rounds order-up-to targets upward with `ceil()`. This is a simplifying assumption for items measured in continuous units, such as kilograms.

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

Each forecasting method is evaluated over candidate safety-stock multipliers on the calibration period. Candidates reaching **at least 95% unit fill rate** are considered feasible; among them, the candidate with the lowest average inventory is selected. If none meets the target, the highest-fill-rate candidate is retained for evaluation and marked **not feasible**.

Calibration is used for parameter selection, **not** as unbiased out-of-sample evidence.

### Held-out test

The selected safety multiplier is frozen before testing. Forecasts are updated sequentially as eligible observations become available; future test demand cannot influence earlier orders. The same store–item series and test period must be used for each method.

The **held-out test results** are the basis for RQ3's main comparisons. A method should not be called the *best feasible policy* unless it meets the stated service target in the comparison being reported.

## 7. Initial Inventory Assumptions

Actual starting warehouse inventory is unavailable and must be estimated. Calibration and test simulations are initialized independently, with an **empty delivery pipeline** and initially fresh stock; they do not represent uninterrupted physical inventory carryover.

- **Calibration:** Initial stock is estimated from eligible pre-calibration history using the forecasting method, lead time, and candidate safety-stock setting.
- **Held-out test:** A **common initial-stock rule** uses eligible demand history preceding the test period, lead time, and a fixed initialization safety factor. For the same store–item series and lead-time scenario, all forecasting methods start with the **same inventory quantity**.

This common test initialization reduces differences attributable solely to starting stock. The early weeks of the simulation can still be sensitive to the fresh-stock and empty-pipeline assumptions.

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

Weekly midpoint inventory is calculated using stock available after deliveries and ending stock after sales and spoilage. For multi-series summaries, **pooled unit fill rate** is total fulfilled units divided by total demand; average inventory is averaged over scored series-weeks; lost and spoiled units are summed. Also report the **share of individual series meeting 95%**, because a high pooled fill rate can conceal poor service on some items.

The metrics use different aggregation scales: average inventory is a mean, while lost and spoiled units are totals. Compare them with the evaluated series count and scored weeks visible.

## 10. Family, Segment, and Lead-Time Comparisons

The dashboard supports comparison by **forecasting method, demand segment, product family, and supplier lead time**. Sidebar selections determine the scope of the evaluated series; Tab 1 presents the corresponding policy trade-offs, and the family/segment analysis summarizes results at broader levels.

The primary comparison is **unit fill rate versus average inventory**, with lost units and spoilage as supporting measures. Family–segment groups with small evaluated counts should be interpreted cautiously. Changes in the winning model across quick samples are preliminary sampling variation, not definitive evidence that a method is universally superior.

For the final benchmark, evaluate the eligible selected series using the same test protocol for all three methods. Across 3,000 series, three methods, and four lead-time scenarios, there are **up to 36,000 series–method–lead-time test records**, assuming every evaluation succeeds.

## 11. Research Limitations

- **Observed sales versus true demand:** Recorded sales may understate demand during historical stockouts.
- **Shelf life:** Product-family expiration periods are assumed, not observed item-level dates.
- **Supplier lead times:** Lead times of 1–4 weeks are fixed scenarios rather than observed supplier variability.
- **Initial inventory:** Starting stock and an empty delivery pipeline are estimated assumptions.
- **Seasonal alignment:** Excluding weeks can shift the 52-observation seasonal lag away from the matching calendar week.
- **Calibration:** Selecting safety multipliers per series can overfit short calibration periods.
- **Sampling:** Equal segment representation in the 3,000-series benchmark is not population weighting.
- **Costs:** Monetary holding, shortage, and spoilage costs are not explicitly optimized.
- **Disruptions:** Standard fixed lead-time scenarios do not, by themselves, model supplier disruptions or other exceptional events.

## 12. Research Interpretation

Forecast accuracy alone does not determine inventory performance. A model with lower prediction error may not provide the best combination of service reliability, inventory efficiency, and spoilage outcomes once its forecasts are used in replenishment decisions.

**Primary decision criterion:** Among policies meeting the **95% unit fill-rate target** on held-out test data, identify the one with the **lowest average inventory** for the reported comparison scope. Report lost units, spoiled units, sample size, and the share of series meeting the target alongside the selected policy.
