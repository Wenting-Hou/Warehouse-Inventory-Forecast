# RQ3 integration 

Run from repo root: `python -m streamlit run rq3_dashboard.py`. Tests: `python -m pytest tests/test_rq3_engine.py -q` (requires pytest).

Requires the existing `data/processed/panel/` directory and `data/processed/chosen_series_3000.csv`.

## Methods and limitations
- Three benchmarks: MA-4, 52-week seasonal naive, classic Croston alpha=.10; benchmark_results.csv is aggregate validation metrics, not weekly forecasts.
- Weekly convention: receive deliveries at start of week, sell during week, observe demand, then forecast and order at end of week. A lead time of 1 means delivery at start of week t+2 for an order placed after week t.
- Dynamic order-up-to = ceil(next-week point forecast * (lead_time+1) + safety_multiplier * trailing-13-week sample SD * sqrt(lead_time+1)). This safety-stock method is an **experimental RQ3 design**, not a result from Wenya.
- Calibrate safety multiplier separately by model using calib weeks, target 95% fill; choose minimum average inventory among feasible candidates. If none meets 95%, report meets_target=False. This is calibration, not unbiased performance.
- Test safety parameters are frozen. Historical observed units are used for rolling forecast updates; test actuals are not used before their own week ends.
- Both periods restart with a common initial stock based on pre-period 13-week mean and an empty delivery pipeline. This avoids comparing different initial stocks but is not continuous physical inventory carryover.
- `exclude_week` weeks remain in stock flow and history but are omitted from reported inventory metrics. This matches the physical timeline; verify if forecast updates on excluded weeks should instead use a censored-demand strategy.
- Item quantities can be decimal (weighted goods); order quantities are currently rounded up, consistent with project config but potentially inappropriate for kg items.
- The 3,000 series are stratified equally by segment. Summaries must be reported per segment; unweighted sample totals are not representative of the full population.
- This app simulates **one selected series**; 3,000-series batch aggregation and supplier disruption experiments are later milestones.
