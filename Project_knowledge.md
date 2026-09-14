# Warehouse Demand Forecasting and Inventory Replenishment

Course: DSBA/HCIP 6156 U91 — Applied Machine Learning
Semester: Fall 2026
Last updated: September 14, 2026
Status: Implementation plan; modeling and simulation have not yet been completed.

## 1. Purpose and business question

Audience: a warehouse inventory planner deciding how much to order.

Main question:
When does improved demand forecasting produce better replenishment
performance, and how does this depend on demand intermittency?

Operational objective:
Achieve a desired customer service level while limiting inventory.

Research questions:
- RQ1: Which products exhibit regular versus intermittent demand?
- RQ2: Which methods forecast demand and uncertainty best by segment?
- RQ3: Which methods support better inventory decisions?

Dependency:
Validated demand data -> demand segments -> validated forecasts and
uncertainty estimates -> inventory policies -> operational recommendations.

Novelty:
Evaluate whether forecasting-model rankings agree with inventory-policy
rankings, and whether disagreement is concentrated in particular demand
segments. Replicate the comparison on a separate retail dataset.

Do not claim:
- Actual company cost savings.
- Observed stockouts or supplier delays.
- Causal effects of prices or calendar events.
- That recorded sales or orders necessarily equal unconstrained demand.

## 2. Requirements and deadlines

| Deliverable | Due | Requirement |
|---|---|---|
| Proposal | September 16, 2026 | One page |
| Progress report | October 21, 2026 | Maximum three pages |
| Final report | December 2, 2026 | Maximum four pages |
| Presentation | December 2, 2026 | Maximum 15 minutes |

Reports: PDF, Times New Roman, 12 point, single spacing.
Submit data or source links, reports, slides, and code through Canvas.

Grading priorities:
- Originality of the question and analysis.
- Integration of multiple analytical techniques.
- Meaningful use of multiple datasets.
- Business insight and clear presentation.

Every team member must understand the methods and assumptions.

## 3. Verified facts and unresolved assumptions

### Primary dataset

Source:
https://www.kaggle.com/datasets/felixzhao/productdemandforecasting

File: Historical Product Demand.csv

Previously downloaded and inspected:
- 1,048,575 rows.
- Five original columns.
- 2,160 product codes.
- Four warehouses.
- 33 product categories.
- 11,239 missing dates.
- 122,423 rows flagged by pandas duplicated().
- 10,469 quantities containing an opening parenthesis.
- Parsed dates span January 8, 2011 to January 9, 2017.
- Boundary years are sparse; primary analysis will focus on 2012–2016.

These are ingestion findings, not model results.

Five columns:
Product_Code, Warehouse, Product_Category, Date, Order_Demand.

Important:
Repeated rows are not necessarily erroneous duplicates. There is no order
identifier to distinguish repeated orders from repeated records.

The meaning of parenthesized quantities has not been established.

The original data has few variables. Feature engineering adds historical
predictors but does not add independent source information.

### M5 replication dataset

Sources:
https://github.com/Mcompetitions/M5-methods
https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

Documentation checked; raw data download and profiling remain pending.

Use:
- Historical item-store sales.
- Calendar data.
- Weekly selling prices.

Purpose:
- Replicate the method-to-inventory comparison.
- Test whether calendar and price information adds predictive and
  operational value.

Do not join warehouse product codes to M5 product codes.
Do not combine their raw error magnitudes into one cross-dataset average.

M5 sales may be constrained by availability; treat this as a limitation.

## 4. Project organization and reproducibility

Suggested directories:
- data/raw/warehouse/
- data/raw/m5/
- data/interim/
- data/processed/
- config/
- scripts/
- outputs/tables/
- outputs/figures/
- outputs/models/
- outputs/reports/

Keep raw files unchanged.

Store in config:
- Random seed: 19.
- Dataset versions and file hashes.
- Analysis dates and week definition.
- Cleaning rules.
- Sample identifiers.
- Training, validation, calibration, and test boundaries.
- Feature lists.
- Model search spaces.
- Inventory assumptions.
- Sensitivity scenarios.

Pin dependency versions after establishing a working environment.
Do not invent version numbers before installation.

Use pandas, NumPy, scikit-learn, a chosen gradient-boosting library,
and standard plotting tools. Add other libraries only when needed.

## 5. Step 1 — Acquire and audit the datasets

Script: 01_ingest_and_audit.py

Actions:
1. Download each source through its documented access route.
2. Record source URL, access date, version, license, file size, and checksum.
3. Load files without overwriting raw data.
4. Confirm expected columns and data types.
5. Count rows, unique identifiers, missing values, and repeated records.
6. Produce date coverage and records-per-year summaries.
7. Inspect representative problematic records.

Outputs:
- data_manifest.csv
- data_quality_summary.csv
- data_dictionary.md
- problematic_records_sample.csv

Gate:
Do not aggregate demand until date parsing and quantity interpretation
have been reviewed.

## 6. Step 2 — Establish cleaning rules

Script: 02_clean_data.py

### Dates

- Parse explicitly and flag failures.
- Exclude undated records from time-series modeling.
- Report exclusion rates overall and by warehouse/category.
- Retain excluded records separately.

### Quantities

- Trim whitespace and inspect all nonnumeric formats.
- Seek documentation for parenthesized values.
- Do not silently convert them to positive demand.
- If their meaning remains unresolved, exclude ambiguous values in the
  primary analysis and report the limitation.
- Run a separately labeled alternative interpretation as sensitivity.
- Confirm the resulting modeling target is nonnegative.

### Repeated records

- Retain identical rows in the primary analysis unless duplication is
  demonstrated.
- Run exact-row deduplication as a predefined sensitivity analysis.
- Report how much total demand changes under that alternative.

### Extreme observations

- Inspect large orders by product and date.
- Do not remove genuine bulk orders merely because they are extreme.
- Correct demonstrable errors; retain a change log.
- Any clipping rule must be selected using pre-test data and disclosed.

Outputs:
- cleaned_warehouse_data
- exclusions_log.csv
- cleaning_decisions.md

Gate:
Every row removal or quantity transformation must have a documented reason.

## 7. Step 3 — Construct weekly panels and integrate M5

Script: 03_build_weekly_panels.py

Define a week consistently, for example Monday through Sunday.
Exclude incomplete boundary weeks.

Warehouse unit of analysis:
One product × warehouse × complete week.

Aggregate valid order quantities by this key.
Check that aggregation preserves total included quantities.

Missing weeks:
- A missing transaction record is not automatically proof of zero demand.
- Define enrollment using historical coverage available at the cutoff.
- Primary assumption: after enrollment, a week with no record represents
  zero recorded demand.
- Do not use the final observed transaction to retrospectively decide
  when a product stopped being active.
- Evaluate a stricter coverage rule as sensitivity.
- State that discontinuation and missing recording may remain unresolved.

M5 joins:
1. Reshape daily sales to item × store × day.
2. Join calendar using the day identifier.
3. Join prices using item_id, store_id, and wm_yr_wk.
4. Confirm the right-hand keys are unique before each join.
5. Confirm row counts and sales totals are unchanged by joins.
6. Report unmatched keys and missing prices.
7. Aggregate joined data to the same weekly convention.

Future prices:
Use only fully observed historical prices. Carrying forward the last
known price is permitted if explicitly defined; future realized prices
must not enter forecasts.

Output:
- warehouse_weekly_panel
- m5_weekly_panel
- join_audit.csv

## 8. Step 4 — Fix time boundaries and sample series

Script: 04_define_splits_and_sample.py

For each dataset separately:
1. Reserve the final 26 complete weeks as the test demand period.
2. Reserve the preceding 26 complete weeks for calibration.
3. Use three earlier expanding-window validation folds, each with a
   13-week validation period where data coverage permits.
4. Record exact dates in a split manifest.

Use the same calendar boundaries for all series within a dataset.

Target initial sample:
- Approximately 300 warehouse product-location series.
- Approximately 100 M5 item-store series.

Sample using development-period information only:
- Historical coverage.
- Warehouse/store representation.
- Demand intermittency.
- Demand volume.

Suggested eligibility default:
At least 104 weeks of observable history before calibration.

Record exclusions and the retained share of products and demand.
Do not select series because they perform well in the test period.
Keep cold-start forecasting outside the initial scope.

Outputs:
- split_manifest.csv
- sample_manifest.csv
- coverage_report.csv

## 9. Step 5 — Build demand segments

Script: 05_segment_demand.py

Compute from development data:
- Mean weekly demand.
- Fraction of zero-demand weeks.
- Average interval between positive-demand weeks.
- Squared coefficient of variation of positive demand sizes.
- Optional seasonality diagnostics where history is adequate.

If there are too few positive observations to estimate variability,
assign an explicit insufficient-information category.

Core segmentation:
Use a small, interpretable rule based on intermittency and variability.
Document thresholds and freeze them before calibration and testing.

Avoid using future data to redefine segments.

Clustering is optional:
Use standardized, suitably transformed features, check cluster stability,
and keep it only if it yields a clearer or more useful segmentation.

Operational test:
Compare one forecasting method for all products against a method chosen
separately for each segment using validation results.

Outputs:
- series_segments.csv
- segment_profiles.csv
- segment_definition.md

## 10. Step 6 — Engineer leakage-safe features and targets

Script: 06_build_features.py

Forecast timing:
At the end of week t, all demand through week t is observed.
Forecast weeks t+1 onward.

Candidate predictors:
- Most recently observed weekly demand.
- Lags of 1, 2, 3, 4, 8, 13, 26, and 52 weeks.
- Rolling means over 4, 8, 13, and 26 weeks.
- Rolling standard deviations over the same windows.
- Rolling zero-demand fractions.
- Time since last positive-demand week.
- Week-of-year or cyclical calendar encoding.
- Product category and location.
- M5 calendar events and lagged prices.

Feature availability must be defined by the forecast origin, not merely
by whether a column exists in the downloaded dataset.

Categorical identifiers:
Use explicit categorical handling or an encoder fitted on training data.
Do not treat arbitrary numeric product codes as ordered measurements.

Targets:
- Weekly demand for point-forecast evaluation.
- Cumulative future demand for H = 2, 3, and 4 weeks.

For each H:
Y(t,H) = demand(t+1) + ... + demand(t+H)

Why:
A weekly review policy with lead time L requires protection over L+1 weeks.

Eligibility:
A training target at origin s is usable at origin t only if s+H <= t.

Do not:
- Randomly split panel rows across time.
- Fit preprocessing on the entire panel.
- Compute rolling features using future observations.
- Sum marginal weekly quantiles to estimate a cumulative-demand quantile.

Outputs:
- feature_registry.csv
- feature_tables
- target_alignment_checks.csv

## 11. Step 7 — Train point-forecast benchmarks and ML

Script: 07_train_point_models.py

Core benchmarks:
1. Moving average.
2. Seasonal naive with a 52-week cycle where history permits.
3. Croston's method for intermittent demand.

Document the precise Croston variant and initialization.
Do not label a bias-corrected variant as ordinary Croston.

Primary ML:
Gradient-boosted regression with squared-error loss for a conditional
mean forecast.

Train separate models by cumulative horizon, pooling series within each
dataset. Do not pool the warehouse and M5 data into one model.

Use a small search budget:
- Tree complexity.
- Learning rate.
- Minimum leaf size.
- Number of boosting iterations.

Select hyperparameters using rolling validation only.
Allocate comparable search budgets to feature-ablation variants.

Clip negative demand forecasts to zero consistently and report the rule.
Keep random forest and neural networks outside the core scope.

Outputs:
- validation_point_metrics.csv
- chosen_model_settings.json
- forecast_table

Forecast table keys:
dataset, series_id, forecast_origin, horizon, model, prediction, actual.

## 12. Step 8 — Train quantile models and calibrate policies

Script: 08_train_quantiles_and_calibrate.py

Train gradient-boosted quantile models directly for cumulative demand.

Suggested initial quantiles:
0.50, 0.75, 0.90, 0.95, 0.99.

Evaluate:
- Pinball loss.
- Empirical one-sided coverage.
- Coverage by segment and horizon.
- Quantile crossing.
- Interval width when presenting two-sided intervals.

A 0.95 quantile is not a guarantee of a 95% unit fill rate.

Calibration protocol:
1. Freeze model hyperparameters after development validation.
2. Produce chronological forecasts throughout the calibration period.
3. Use only outcomes that have become observable.
4. Estimate horizon-specific forecast-error buffers for point models.
5. Prefer segment-level buffers where individual histories are sparse.
6. Use calibration simulations to select policy settings.

For point forecasts:
Order-up-to target = predicted cumulative demand + calibrated error buffer.

For quantile forecasts:
Order-up-to target = selected cumulative-demand quantile.

Select the lowest-inventory configuration meeting a stated calibration
fill-rate target, for example 95%.

If no configuration achieves the target, report infeasibility.
Do not silently extrapolate beyond the tested settings.

Do not automatically sum two sources of protection:
A calibrated upper quantile already represents a stocking target;
adding another safety buffer requires separate justification.

Outputs:
- quantile_metrics.csv
- calibration_coverage.csv
- policy_settings.csv

## 13. Step 9 — Implement the inventory simulator

Script: 09_simulate_inventory.py

Core assumptions:
- Weekly review.
- Supplier lead time L = 1, 2, or 3 weeks.
- Unlimited replenishment capacity.
- No minimum order quantity.
- No perishability or returns-to-stock process.
- Lost sales in the primary scenario.
- Recorded demand is used as an exogenous demand proxy.

Document that the last assumption is a simplification, particularly for M5.

Timing convention:
An order placed after demand in week t arrives at the start of week
t+L+1. It is unavailable for the next L full demand weeks.

This convention makes the protection horizon L+1 weeks.
Keep this definition identical in targets, simulator code, and reporting.

Weekly sequence:
1. Receive orders scheduled to arrive.
2. Observe and fulfill demand from available stock.
3. Record fulfilled and unfulfilled units.
4. Update historical information available at the end of the week.
5. Forecast cumulative demand over L+1 weeks.
6. Calculate inventory position.
7. Place an order for the nonnegative target shortfall.

Lost-sales inventory position:
on_hand + outstanding_orders

Order quantity:
max(0, ceil(order_up_to_target - inventory_position))

Unfilled demand is lost and is not carried forward.

Initialization:
- Give all competing policies identical initial inventory and pipeline.
- Use a pre-test warm-up period under the frozen policies.
- Report test metrics only after warm-up.
- Include an alternate initialization sensitivity.

Policies:
A. Simple benchmark forecast plus calibrated buffer.
B. ML mean forecast plus calibrated buffer.
C. Quantile-based order-up-to policy.
D. Segment-selected policy, if development validation supports it.

All policies must see the same demand path and available information.

Simulator checks:
- Inventory cannot become negative.
- Orders arrive at the specified time.
- Inventory balance holds each week.
- Zero demand does not generate unexplained shortages.
- High opening stock permits full immediate fulfillment.
- Lost demand is never accidentally added to future demand.
- Outstanding orders are included in ordering decisions.

A few deterministic toy examples should verify these behaviors before
running the full sample.

Outputs:
- inventory_weekly_ledger
- inventory_policy_summary.csv

## 14. Step 10 — Evaluate forecasts and operational performance

Script: 10_evaluate_results.py

Point forecasts:
- MAE.
- WAPE where total realized demand is positive.
- Forecast bias.
- Results by segment and warehouse/store.

Do not use MAPE as the main metric when actual demand contains zeros.
Do not present raw MAE across unrelated products as scale-comparable.

Quantile forecasts:
- Pinball loss.
- Empirical coverage.
- Coverage errors by segment and horizon.

Inventory metrics:
- Immediate unit fill rate = fulfilled units / requested units.
- Mean end-of-week on-hand inventory.
- Total lost units.
- Frequency of weeks with a shortage.
- Optional replenishment frequency.

Zero-total-demand series:
Mark fill rate as undefined, rather than silently reporting 100%.

Business comparison:
- Compare inventory and service jointly.
- Report test performance of settings selected on calibration data.
- Show service–inventory trade-off curves for a predefined policy grid.
- Never select the winning policy using test results.

Primary comparison:
Paired policy differences within the same product-location series.

Uncertainty:
- For cross-product uncertainty, resample products as clusters, retaining
  their locations and full time paths.
- For time robustness, compare predefined contiguous test subperiods.
- If using a moving-block bootstrap, resample contiguous blocks of paired
  weekly results and preserve the panel across shared dates.
- Do not bootstrap individual product-week rows independently.
- State whether intervals describe conditional performance differences
  or include model-refitting uncertainty.

With only 26 test weeks, avoid strong significance claims.

Outputs:
- forecast_metrics.csv
- inventory_metrics.csv
- paired_policy_differences.csv
- uncertainty_summary.csv

## 15. Step 11 — Run M5 replication and ablation

Script: 11_m5_replication_and_ablation.py

Feature sets:
A. Demand history plus product/store identifiers.
B. A plus calendar information.
C. B plus historical price information.

Hold constant:
- Series sample.
- Time boundaries.
- Model family.
- Search budget.
- Inventory assumptions.
- Evaluation metrics.

Questions:
- Do extra features improve point forecasts?
- Do they improve quantile calibration?
- Do they reduce inventory at comparable service?
- Do gains differ between regular and intermittent demand?

Fit and evaluate M5 models separately from warehouse models.
Do not transfer a warehouse model to M5 and call that the same experiment.

Distinguish:
- Replication: the same methodological comparison in a new domain.
- Transfer learning: training on one domain and deploying on another.
Only replication is in the core scope.

Outputs:
- m5_ablation_results.csv
- cross_dataset_findings.md

## 16. Step 12 — Run predefined robustness checks

Script: 12_robustness.py

Freeze the scenario list before inspecting final test results.

| Scenario | Change |
|---|---|
| Baseline | Primary cleaning, coverage, and inventory assumptions |
| Duplicate sensitivity | Remove exact repeated raw rows |
| Quantity sensitivity | Alternative documented treatment of ambiguous quantities |
| Coverage sensitivity | Stricter historical eligibility rule |
| Initialization sensitivity | Alternate common initial stock |
| Fulfillment sensitivity | Backorders instead of lost sales, if feasible |

Lead times 1, 2, and 3 are core experimental scenarios, not post-hoc choices.

If backorders are implemented:
- Include backlog in inventory position.
- Distinguish immediate fill rate from eventual fulfillment.
- Verify backlog clearing and inventory conservation separately.

For cleaning sensitivities:
Rebuild affected panels, segments, features, and forecasts.
Do not change only the final metric table.

Keep model-selection rules and search budgets constant.
Report unfavorable and inconclusive results as well as favorable ones.

## 17. Step 13 — Explain findings through product cases

Script: 13_case_studies_and_figures.py

Choose cases using a stated rule:
- One representative regular-demand product.
- One representative intermittent-demand product.
- Optionally one forecast/inventory ranking disagreement.

Show for each:
- Demand history and segment.
- Point and quantile forecasts.
- Replenishment decisions.
- Inventory path and shortage weeks.
- Practical recommendation and limitation.

Do not present a deliberately selected disagreement case as representative
of all products. Report its prevalence in the full evaluated sample.

Core figures:
1. Demand segment profiles.
2. Forecast performance by segment.
3. Quantile coverage by segment.
4. Service–inventory trade-off.
5. Product case-study timeline.
6. Compact robustness or ablation summary.

Select only the most informative figures for the four-page final report.

## 18. Execution order and completion gates

| Order | Task | Must pass before proceeding |
|---|---|---|
| 1 | Ingestion | Files and schema verified |
| 2 | Cleaning | Quantity and exclusion rules documented |
| 3 | Weekly panels | Aggregation and joins preserve totals |
| 4 | Splits and sampling | Dates and sample frozen |
| 5 | Segmentation | Uses development data only |
| 6 | Features | Forecast-origin availability verified |
| 7 | Point models | Rolling baselines completed |
| 8 | Quantiles/calibration | Coverage and policy settings reviewed |
| 9 | Simulation | Deterministic balance/timing checks pass |
| 10 | Evaluation | Identical demand paths and fair comparisons |
| 11 | M5 experiments | Controlled ablation completed |
| 12 | Robustness | All predefined alternatives reported |
| 13 | Synthesis | Claims match evidence |

## 19. Timeline and division of work

By September 16:
Finalize proposal, team membership, sources, and scope.

September 17–30:
Complete data audit, cleaning decisions, joins, and weekly panels.

October 1–14:
Complete splits, segmentation, features, and baseline forecasting.
Develop simulator with toy examples in parallel.

By October 21:
Submit progress report with data-quality evidence, baseline results,
preliminary segmentation, and remaining risks.

October 22–November 8:
Complete quantile models, calibration, and inventory comparisons.

November 9–20:
Complete M5 replication, ablation, and robustness analysis.

November 21–December 1:
Prepare final report, figures, reproducibility checks, and rehearsal.

December 2:
Submit final deliverables and present.

Suggested two-person allocation:
- Member A: data pipeline, features, forecasting.
- Member B: simulation, policy calibration, business evaluation.
- Both: cleaning decisions, leakage review, interpretation, presentation.

For three members:
Separate data/M5 integration from forecasting and simulation.

## 20. Scope controls and open decisions

Core:
- Approximately 300 warehouse series and 100 M5 series.
- Simple benchmarks, Croston, gradient boosting, quantile boosting.
- Three lead-time scenarios.
- Lost-sales simulation.
- Segment analysis and M5 feature ablation.

Stretch:
- Two-stage occurrence/size forecasting.
- Backorder simulation.
- Learned clustering.
- Variable lead times.
- More extensive model-refitting uncertainty analysis.

Cut stretch items before weakening validation.

Open decisions:
- Confirm parenthesized quantity interpretation.
- Confirm M5 download and permitted use.
- Freeze exact complete-week boundaries.
- Finalize series eligibility and segment thresholds.
- Select gradient-boosting implementation.
- Freeze search budget and retraining schedule.
- Verify enough observations exist for calibration by segment.
- Confirm whether 95% calibration fill rate is feasible.
- Freeze robustness scenarios before final testing.

## 21. References

Warehouse dataset:
https://www.kaggle.com/datasets/felixzhao/productdemandforecasting

M5 data and guide:
https://github.com/Mcompetitions/M5-methods

Intermittent demand and Croston:
https://otexts.com/fpp3/counts.html

Time-series cross-validation:
https://otexts.com/fpp3/tscv.html

Quantile gradient boosting and coverage evaluation:
https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html

