# Inventory simulator app

Live: https://timagonch-favorita-inventory-simulator.hf.space (Hugging Face Space, Gradio).

Every run is a live simulation: the app replays the chosen store-item series through the
test period (Feb to Aug 2017) with the chosen method, lead time and fill target, using the same
rules as `scripts/06_rq3_final.py`. On 300 checked series it matches the batch results exactly.

## Files

| File | What it does |
|---|---|
| `app.py` | Gradio interface: Store manager, Leadership, Analyst and How it works tabs |
| `business.py` | Plain-language views for store managers and leadership |
| `sim_core.py` | Runs one series through the simulator, with the tuned settings |
| `rq3_engine.py` | Copy of `src/rq3_engine.py` (the Space needs all files in one folder) |
| `requirements.txt` | Packages the Space installs |
| `README_space.md` | The Space's own README (its config header) |

## Data files (not in Git)

The app reads these from its own folder. They are on the Space and in the team Drive; they are
derived from the Kaggle data, so they stay out of Git (`.gitignore` covers `app/*.parquet`,
`app/*.csv`, `app/*.png`).

- `weekly_sales.parquet`, `series.csv`: weekly units for the 3,000 sampled series, with segment and family
- `forecasts.parquet`: LightGBM, ARIMA and ETS cumulative 1 to 4 week forecasts (origins from Nov 2015)
- `settings_by_target.csv`: tuned settings for 90%, 95% and 98% fill targets
- `chain_results.parquet`, `family_segment_counts.csv`, `test_by_segment.csv`,
  `test_population_weighted.csv`: results behind the Leadership tab
- `fig0` to `fig6` PNG files: copies of `outputs/report_figures`

## Deploying

Upload all code and data files flat (no subfolders) to the Space, with `README_space.md` renamed to
`README.md`. Hardware is ZeroGPU; `app.py` includes a placeholder `@spaces.GPU` function because
ZeroGPU requires one.
