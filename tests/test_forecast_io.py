"""Tests for src/forecast_io.py. Run from the repo root: python -m pytest tests/test_forecast_io.py -q"""
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from forecast_io import (check_forecasts, read_forecasts, read_run_info,  # noqa: E402
                         write_forecasts, QUANTILES)

ORIGINS = pd.date_range("2016-08-08", periods=3, freq="7D")


def make(method="ma4", quantiles=(None,), fit_end="origin"):
    rows = []
    for o in ORIGINS:
        for h in (1, 2):
            for i, q in enumerate(quantiles):
                rows.append({"store_nbr": 1, "item_nbr": 100, "origin_wk": o, "horizon": h, "method": method,
                             "quantile": q, "prediction": 10.0 * h + i,
                             "fit_end_wk": o if fit_end == "origin" else pd.Timestamp(fit_end)})
    return pd.DataFrame(rows)


def test_valid_point_and_quantile_files_pass():
    assert check_forecasts(make())["errors"] == []
    assert check_forecasts(make("lightgbm_q", quantiles=QUANTILES, fit_end="2016-08-08"))["errors"] == []


@pytest.mark.parametrize("change, expected", [
    (lambda d: pd.concat([d, d.head(1)]), "share the same"),
    (lambda d: d.assign(prediction=-1.0), "negative"),
    (lambda d: d.assign(prediction=float("nan")), "missing prediction"),
    (lambda d: d.assign(horizon=5), "horizon"),
    (lambda d: d.assign(quantile=0.8), "quantile other"),
    (lambda d: d.assign(origin_wk=d.origin_wk + pd.Timedelta(days=1)), "Mondays"),
    (lambda d: d.assign(fit_end_wk=d.origin_wk + pd.Timedelta(weeks=1)), "fit_end_wk"),
    (lambda d: d.assign(method="LightGBM"), "method names"),
    (lambda d: d.drop(columns="prediction"), "missing columns"),
])
def test_checker_catches_problems(change, expected):
    errors = check_forecasts(change(make()))["errors"]
    assert any(expected in e for e in errors), errors


def test_quantile_crossing_is_caught():
    d = make("lightgbm_q", quantiles=QUANTILES)
    d.loc[d["quantile"] == 0.95, "prediction"] = 0.0
    assert any("crossing" in e for e in check_forecasts(d)["errors"])


def test_missing_fit_end_is_a_warning_not_an_error():
    rep = check_forecasts(make().drop(columns="fit_end_wk"))
    assert rep["errors"] == [] and any("fit_end_wk" in w for w in rep["warnings"])


def test_required_rows_must_be_present():
    d = make()
    required = d[["store_nbr", "item_nbr", "origin_wk", "horizon"]].drop_duplicates()
    assert check_forecasts(d, required=required)["errors"] == []
    short = d[d.origin_wk != ORIGINS[-1]]
    assert any("required rows" in e for e in check_forecasts(short, required=required)["errors"])


def test_write_replaces_by_default_and_keeps_run_info(tmp_path, capsys):
    d = make()
    path = write_forecasts(d, "ma4", forecast_dir=str(tmp_path), note="first run")
    assert os.path.exists(path)
    with pytest.raises(FileExistsError):
        write_forecasts(d, "ma4", forecast_dir=str(tmp_path), overwrite=False)
    write_forecasts(d.assign(prediction=d.prediction + 1), "ma4", forecast_dir=str(tmp_path),
                    note="second run")
    assert "replaced" in capsys.readouterr().out
    assert sorted(os.listdir(tmp_path)) == ["ma4.parquet"]               # no old copies kept
    back = read_forecasts(["ma4"], forecast_dir=str(tmp_path))
    assert len(back) == len(d) and back.prediction.min() == d.prediction.min() + 1
    info = read_run_info("ma4", forecast_dir=str(tmp_path))
    assert info["note"] == "second run" and info["rows"] == len(d) and info["horizons"] == [1, 2]


def test_write_refuses_bad_files(tmp_path):
    with pytest.raises(ValueError):
        write_forecasts(make().assign(prediction=-1.0), "ma4", forecast_dir=str(tmp_path))
    with pytest.raises(ValueError):
        write_forecasts(make(), "lightgbm", forecast_dir=str(tmp_path))     # method column says ma4
    assert not os.listdir(tmp_path)
