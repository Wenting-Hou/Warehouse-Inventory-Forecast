# Data

Raw and processed data are not stored in Git. Get the processed files from the team Drive folder
(DSBA 6156 Team Project (Favorita) > Data) and put them in `data/processed/`, or rebuild them:

1. Download the Kaggle competition files (Corporación Favorita Grocery Sales Forecasting) and put
   `train`, `items`, `stores`, `transactions`, `oil` and `holidays_events` in `data/raw/`, as `.csv` or as the
   original `.csv.7z` archives.
2. `pip install -r requirements.txt`
3. `python scripts/01_build_panel.py` (about 1.5 minutes and 3 GB of memory; writes `data/processed/`)
4. Optional: `python scripts/02_eda_summary.py` (writes `outputs/eda_summary.json` and two figures)

Every rule and date the build uses is in `config/project.yaml`. `data/processed/build_report.json` records
the row counts and the result of each check (units preserved, unique keys, no missing weeks, and so on).

## What is in the panel

One row per eligible item-store series per week, weeks running Monday to Sunday and labeled by the Monday,
from 2014-04-07 to 2017-08-07 (175 weeks). 57,594 series, 1,914 items, 41 stores, 10,004,748 rows.
Load it with `src/load_data.py`:

```python
import sys; sys.path.append("src")
from load_data import load_panel, training_rows
df = load_panel()                     # panel plus item, store, calendar and store-week columns
train = training_rows(df, ["train"])  # drops excluded weeks
```

| Column | Meaning |
|---|---|
| store_nbr, item_nbr, wk | Series key and week (Monday) |
| units | Demand: sum of positive daily sales that week. 0 when the item had no sales row |
| units_capped | Same as units, except weeks at 10x+ the typical week are capped at 10x, never in December or earthquake weeks. Training only |
| is_extreme | units is at least 10x typical_week (flag only, including December and earthquake weeks) |
| typical_week | Median of the series' selling weeks before calibration (2016-08-15) |
| returns | Units returned that week (negative sales rows), kept separately and not netted out of units |
| sold_days | Days in the week with a sales row (0 to 7) |
| promo_days | Days on promotion among the days with a sales row. See the promotion note below |
| weeks_since_sale | Consecutive weeks with no sales up to and including this week (0 when the item sold) |
| item_coverage | Share of the stores carrying this item that sold it this week |
| supply_gap | No sales this week while under 25% of the stores carrying the item sold it (item carried by 10+ stores) |
| exclude_week | supply_gap, or weeks_since_sale of 8 or more. Leave these out of training targets, scoring and simulator metrics |
| split | train, val1, val2, val3, calib or test (dates in config/project.yaml) |
| earthquake_week | Weeks of 2016-04-11 to 2016-05-30, left out of model selection |

## Side tables

- `items.parquet`: item_nbr, family, class, perishable
- `stores.parquet`: store_nbr, city, state, type, cluster
- `calendar_weekly.parquet`: wk, split, earthquake_week, december_week, week_of_year, payday_days (15th or last day
  of the month), oil_mean (daily price carried forward over weekends), national_holiday_days, national_event_days
- `store_weekly.parquet`: store_nbr, wk, transactions, transaction_days, local_holiday_days (city or province holidays)

Same-week transactions and oil are known only after the week ends, so use them lagged as features.
Holidays moved to another date (`transferred` = True) are counted on the date they were observed.

## Things to keep in mind

- Sales are not true demand: when a shelf was empty, sales show 0. `exclude_week` removes the clearest cases
  but not all of them, so simulated fill rates are optimistic.
- The promotion flag only exists on days with a sale. A week with no sales never shows a promotion, and 45% of
  promotion weeks include unsold days whose promotion status is unknown. Promotions will look more tied to
  sales than they are, most for intermittent items.
- Meats, poultry and some deli items are sold by weight, so their units are kilograms with decimals.
- Raw units are the truth for scoring and the simulator. Use `units_capped` only as a training option.
