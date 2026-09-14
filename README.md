# Warehouse Inventory Analytics

Graduate applied machine learning project for DSBA/HCIP 6156 U91,
Fall 2026.

## Business question

When do better demand forecasts lead to better inventory decisions,
and how does this depend on demand intermittency?

## Research questions

1. Which products exhibit regular versus intermittent demand?
2. Which methods forecast demand and uncertainty best by segment?
3. Which replenishment policies achieve better service with less inventory?

## Methods

- Demand segmentation using intermittency and variability.
- Moving-average, seasonal-naive, and Croston benchmarks.
- Gradient-boosted point and quantile forecasting.
- Rolling validation and separate policy calibration.
- Weekly replenishment simulation.
- M5 replication and calendar/price feature ablation.

## Data

- Warehouse demand:
  https://www.kaggle.com/datasets/felixzhao/productdemandforecasting
- M5:
  https://github.com/Mcompetitions/M5-methods

Raw datasets are excluded from Git.
See data/README.md for acquisition and validation instructions.

## Status

Planning stage. Initial warehouse data inspection is complete.
Models, simulation results, and savings estimates are not yet available.

## Execution guide

See knowledge.md for step-by-step procedures, validation gates,
assumptions, and team responsibilities.

Shared settings belong in config/project.yaml.
Exact date boundaries must be established after weekly data validation.

## Limitations

Stock levels, supplier lead times, and costs are unobserved.
Inventory outcomes are simulated, not measured company savings.
Recorded orders and sales may differ from unconstrained demand.
