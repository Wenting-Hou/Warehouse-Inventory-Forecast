# Forecast files

Every forecasting method saves its forecasts in one shared format, one file per method, so the
scoring code and the simulator can read any method the same way. Code: `src/forecast_io.py`.
Files live in `data/processed/forecasts/<method>.parquet` by default (the final runs write to
`data/processed/forecasts_revised/`) and are shared through the team Drive folder, not Git.

## What exists now (final runs)

| Method name | Script | What it is |
|---|---|---|
| `ma4`, `snaive`, `croston` | `scripts/model_refine/01_segments_benchmarks_revised.py` | Benchmarks built from the feature table with the rules below |
| `lightgbm_point` | `scripts/model_refine/02_lightgbm_quantile.py` | LightGBM, squared-error objective. Kept for the record only |
| `lightgbm_quantile` | same | LightGBM, one model per quantile (0.5 to 0.99), quantiles sorted so they never cross |

Use the 0.5 quantile of `lightgbm_quantile` as LightGBM's point forecast. The squared-error model is
pulled up by rare spikes (6 to 18% too high on validation) and loses to the median on WAPE in every
segment and horizon.

The LightGBM forecasts are also saved as one file,
`outputs/RQ2/lightgbm_quantile/full/forecast_checkpoint.parquet` (same columns), which is what
`scripts/06_rq3_final.py` reads to run LightGBM through the simulator.

## Columns

| Column | Type | Meaning |
|---|---|---|
| store_nbr | int | Store |
| item_nbr | int | Item |
| origin_wk | date, a Monday | The order is placed at the end of this week (week t) |
| horizon | 1 to 4 | The forecast covers weeks t+1 to t+h, the same window as `y_h` in the feature table |
| method | text | Lowercase letters, digits and `_`, for example `ma4`, `croston`, `lightgbm_point`, `lightgbm_quantile` |
| quantile | blank, or 0.5, 0.75, 0.9, 0.95, 0.99 | Blank for a regular (point) forecast |
| prediction | number, 0 or more | Total units over the h weeks |
| fit_end_wk | date (optional) | Last week the model learned from. Lets the checker confirm no future data was used |

`fit_end_wk` is optional. For methods that update every week (MA-4, seasonal naive, Croston) it
equals `origin_wk`. For a model fitted once through val3 and then frozen, it is 2016-08-08 for every
calib and test row, and the fold's last training week for validation rows.

## Example

| store_nbr | item_nbr | origin_wk | horizon | method | quantile | prediction | fit_end_wk |
|---|---|---|---|---|---|---|---|
| 44 | 1047679 | 2016-08-15 | 2 | lightgbm_point | | 46.1 | 2016-08-08 |
| 44 | 1047679 | 2016-08-15 | 2 | lightgbm_quantile | 0.95 | 61.0 | 2016-08-08 |
| 44 | 1047679 | 2016-08-15 | 2 | ma4 | | 44.0 | 2016-08-15 |

## Which rows each method must provide

`required_keys(features)` lists them for the series you loaded:

1. Scoring: every `training_targets(..., score=True)` row of val1, val2 and val3, at each horizon
   (earthquake weeks included in the file; scoring drops them).
2. Simulator: every origin week from 2016-08-08 to 2017-07-31 for every series, even weeks whose
   target is excluded, because the simulator orders every week.

For the 3,000 sample at horizons 1 to 4 that is 1,000,170 rows per point method (each quantile
needs the same rows again).

## Saving, loading and checking

```python
import sys; sys.path.append("src")
from forecast_io import write_forecasts, read_forecasts, check_forecasts, required_keys
write_forecasts(fc, "ma4", required=required_keys(features), note="benchmarks, no quake weeks")
fc = read_forecasts(["ma4", "lightgbm_quantile"])
```

`write_forecasts` checks the table first and will not save a file with errors. Saving again under
the same method name replaces the old file (no old copies are kept), so `<method>.parquet` is always
the latest run, and it prints which earlier run it replaced. Pass `overwrite=False` if you want it to
stop instead. To compare two versions side by side, give them different method names (for example
`lightgbm_l1` and `lightgbm_tweedie`), and remove the one you drop. Each file stores a run record (time, rows, horizons, quantiles, `fit_end_wk`
range, git commit, note), readable with `read_run_info("ma4")`.

To check saved files from the repo root: `python src/forecast_io.py check ma4 lightgbm_quantile`

The checker reports errors for: missing columns, horizons outside 1 to 4, other quantile values,
missing or negative predictions, origin weeks that are not Mondays, duplicate rows, crossing
quantiles (a higher quantile below a lower one), `fit_end_wk` after `origin_wk`, and required rows
without a forecast. A file without `fit_end_wk` passes with a warning.

Memory: loading all 57,594 series with every column needs several GB. Pass `sample_csv` to
`load_features` (for example the 3,000 sample) when building forecasts on a laptop.

## Making the benchmarks match the ML models

Every method, benchmark or ML, must use the same data: the same 3,000 series, the same panel (from
the Drive Data folder), the same actuals (`y_1` to `y_4` from the feature table), the same graded
rows (`score=True`), and the same rule for skipped weeks (they stay out of forecast history). The
simplest way to get all five is to build the benchmarks from the feature table and save them
through `write_forecasts`.

```python
import sys; sys.path.append("src")
import pandas as pd
from load_features import load_features, training_targets
from forecast_io import write_forecasts, required_keys

feat = load_features(sample_csv="data/processed/chosen_series_3000.csv",
                     columns=["roll4_mean", "ly_1", "ly_2", "ly_3", "ly_4", "units_t", "exclude_t"])
need = required_keys(feat)                                   # rows every method must forecast
rows = need.merge(feat.rename(columns={"wk": "origin_wk"}), on=["store_nbr", "item_nbr", "origin_wk"])

# MA-4: mean of the last 4 weeks ending at t, skipped weeks left out, times h weeks
ma4 = rows.assign(method="ma4", quantile=None, fit_end_wk=rows.origin_wk,
                  prediction=(rows.roll4_mean * rows.horizon).fillna(0).clip(lower=0))
write_forecasts(ma4[["store_nbr", "item_nbr", "origin_wk", "horizon", "method", "quantile",
                     "prediction", "fit_end_wk"]], "ma4", required=need)
```

Seasonal naive: `ly_h` is the same h weeks last year. Last year's skipped weeks are inside `ly_h`
as zeros, so when `ly_excluded_h` is above 0, fall back to the MA-4 value for that row and say so in
the report:

```python
sn = rows.assign(method="snaive", quantile=None, fit_end_wk=rows.origin_wk)
ly = sn.apply(lambda r: r[f"ly_{r.horizon}"], axis=1)
skipped = sn.apply(lambda r: r[f"ly_excluded_{r.horizon}"], axis=1)
sn["prediction"] = ly.where((skipped == 0) & ly.notna(), sn.roll4_mean * sn.horizon).fillna(0).clip(lower=0)
```

(Add `"ly_excluded_1", "ly_excluded_2", "ly_excluded_3", "ly_excluded_4"` to the `columns` list
above.)

Croston: compute it per series from `units_t`, leaving out weeks where `exclude_t` is true, and
update only at weeks with a sale (alpha 0.1, as in scripts/03_segments_benchmarks.py). The forecast
for horizon h at origin t is h times the per-week Croston value after week t.

Scoring every method the same way:

```python
for h in (1, 2, 3, 4):
    for block in ("val1", "val2", "val3"):
        actual = training_targets(feat, h, [block], score=True)    # earthquake weeks dropped
        # join each method's forecasts on store_nbr, item_nbr, wk = origin_wk, horizon = h
        # WAPE = sum(|actual - forecast|) / sum(actual), per segment
```

## How the simulator uses the forecasts

`scripts/06_rq3_final.py` runs five policies through `simulate()` in `src/rq3_engine.py`:

- MA-4, seasonal naive, Croston and LightGBM median order up to forecast plus a cushion
  `z * sigma_e`, where `sigma_e` is the RMSE of that method's own past errors (for the L-week total,
  or for the arrival week alone for perishables). LightGBM's weekly forecasts are the differences of
  its cumulative medians (`h=k` minus `h=k-1`).
- LightGBM quantile orders up to its quantile of the L-week total directly, with no extra cushion.
  For perishables it uses quantile(L weeks) minus median(L-1 weeks) as the arrival-week level.
- The setting (z, or the quantile) is chosen per segment, perishable flag, lead time and method as
  the lowest one that reaches 95% pooled fill in the calibration period, then frozen for test.

`simulate()` takes the forecasts through three optional arguments (`forecast_fn`, `target_fn`,
`safety_sigma`); without them it behaves exactly as before.

