# RQ3 — Weekly Inventory Simulation

## Overview

RQ3 evaluates how demand forecasting methods affect inventory availability, lost sales, and average stock under different replenishment lead times and safety-stock settings.

The simulator uses `src/rq3_engine.py` as its primary implementation.

## 1. Forecasting Benchmarks

Three forecasting benchmarks are supported:

- **MA-4:** Four-week moving average, with recursive predictions for multiweek horizons.
- **Seasonal Naive (52-week):** Uses demand from the corresponding week of the previous year.
- **Classic Croston (α = 0.10):** Estimates demand for intermittent series using smoothed positive demand sizes and intervals.

`benchmark_results.csv` contains aggregate validation metrics, not weekly forecasts.

## 2. Weekly Inventory Convention

The simulation follows this sequence:

1. Receive scheduled deliveries at the beginning of week t.
2. Fulfill demand during week t using available inventory.
3. Record fulfilled units and lost sales.
4. Observe current-week demand.
5. Update forecasting history using eligible observations.
6. Forecast future demand and place a replenishment order at the end of week t.

An order placed at the end of week t with lead time L arrives at the **beginning of week t+L**, before that week's demand.

Lead-time scenarios are **L = 1, 2, 3, and 4 weeks**.

For example:

- L = 1: order at end of week 0, delivery at start of week 1.
- L = 2: order at end of week 0, delivery at start of week 2.
- L = 4: order at end of week 0, delivery at start of week 4.

## 3. Dynamic Order-Up-To Policy

The inventory target is calculated as:

\[
S_t=\left\lceil \sum_{h=1}^{L}\hat D_{t+h}
+z\sigma_{13}\sqrt{L}\right\rceil
\]

Where:

- \(S_t\): target inventory position.
- \(L\): replenishment lead time.
- \(\hat D_{t+h}\): forecast demand for future week t+h.
- \(z\): safety-stock multiplier.
- \(\sigma_{13}\): sample standard deviation of the most recent 13 eligible demand observations.

The order quantity accounts for remaining on-hand inventory and outstanding orders.

The safety-stock method is an **experimental RQ3 inventory design**, not a forecasting result produced by Wenya.

## 4. Calibration

Safety-stock multipliers are calibrated separately for each forecasting model using the calibration period.

The target unit fill rate is **95%**.

For each model:

1. Simulate candidate safety-stock multipliers.
2. Identify candidates achieving at least 95% fill rate.
3. Select the feasible candidate with the lowest average inventory.
4. If no candidate reaches 95%, select the candidate with the highest achieved fill rate and report `meets_target=False`.

Calibration results are used to select parameters and should not be interpreted as unbiased out-of-sample performance.

## 5. Test Evaluation

The test period uses safety-stock multipliers selected during calibration.

These parameters remain frozen throughout testing.

Forecasts are updated sequentially using historical observed demand. Current-week actual demand becomes available only after that week's sales have occurred.

Future test demand is never used to make earlier inventory decisions.

## 6. Initial Inventory

Calibration and test simulations start independently with:

- An empty delivery pipeline.
- Initial inventory based on the forecasting method's expected demand over its lead time.
- Additional initial safety stock determined by that method's safety multiplier.

The calibration period uses pre-calibration history.

The test period uses demand history immediately preceding the test period, including eligible calibration observations.

Initial inventory is recalculated for each model and safety-stock setting rather than using a common fixed quantity.

This is an experimental initialization convention, not continuous physical inventory carryover between calibration and test.

## 7. Excluded Weeks

Weeks marked `exclude_week=True` remain part of the inventory timeline.

Their demand still affects stock depletion, fulfilled units, and lost sales.

However:

- They are excluded from reported inventory performance metrics.
- Their observed units are not appended to forecasting history.
- Excluded observations from the pre-period history are also filtered out.

This is intended to reduce downward bias from suspected supply-gap periods.

**Limitation:** Removing excluded observations from a simple history array can disrupt calendar alignment for the 52-week Seasonal Naive benchmark. A calendar-aware or censored-demand approach is required before final comparisons.

## 8. Quantities and Rounding

Item quantities may be decimal values, particularly for weighted grocery products.

The current simulator rounds order-up-to targets upward using `ceil()`, consistent with the project configuration.

This may be inappropriate for products measured continuously in kilograms. Unit-specific rounding policies are a possible future improvement.

## 9. Sampling and Reporting

The development sample contains approximately 3,000 item-store series, stratified equally across demand segments.

Results should be reported separately by segment.

Unweighted totals from this stratified sample must not be interpreted as population-representative results.
