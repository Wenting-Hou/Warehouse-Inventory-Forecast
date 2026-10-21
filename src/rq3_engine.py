"""RQ3 reproducible weekly inventory simulation.

Orders are placed at the end of week t, after demand is observed.

Orders with lead time L arrive at the beginning of week t + L.

Forecasts use demand observed through week t.
"""
import math
import numpy as np
import pandas as pd

MODELS = ('Moving Average (4-week)', 'Seasonal Naive (52-week)', 'Croston (alpha=0.1)')


def forecast_next(history, model):
    h = np.asarray(history, dtype=float)
    if len(h) == 0:
        return 0.0
    if model == MODELS[0]:
        return float(h[-4:].mean())
    if model == MODELS[1]:
        # At end of t, forecasting t+1: 52-week lag is h[-52].
        return float(h[-52] if len(h) >= 52 else h[-1])
    if model == MODELS[2]:
        # Classic Croston alpha=.10: update size and interarrival on positive observations.
        alpha = 0.1
        positives = np.flatnonzero(h > 0)
        if len(positives) == 0:
            return 0.0
        z = float(h[positives[0]])
        p = float(positives[0] + 1)
        last = int(positives[0])
        for ix in positives[1:]:
            z = alpha * float(h[ix]) + (1-alpha) * z
            p = alpha * float(ix-last) + (1-alpha) * p
            last = int(ix)
        return z/p if p > 0 else 0.0
    raise ValueError(f'Unknown model: {model}')


def forecast_horizon(history, model, horizon):
    """Forecast each future week using information available now.

    Returns one forecast per week in the replenishment horizon.
    No future actual demand is used.
    """
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")

    h = np.asarray(history, dtype=float)

    if len(h) == 0:
        return np.zeros(horizon, dtype=float)

    if model == MODELS[0]:
        # Recursive MA-4: use earlier predictions for later weeks.
        extended = list(h)
        forecasts = []

        for _ in range(horizon):
            prediction = float(np.mean(extended[-4:]))
            forecasts.append(prediction)
            extended.append(prediction)

        return np.asarray(forecasts, dtype=float)

    if model == MODELS[1]:
        # Seasonal Naive: each future week uses its own
        # corresponding observation from 52 weeks earlier.
        extended = list(h)
        forecasts = []

        for _ in range(horizon):
            prediction = float(
                extended[-52] if len(extended) >= 52
                else extended[-1]
            )
            forecasts.append(prediction)
            extended.append(prediction)

        return np.asarray(forecasts, dtype=float)

    if model == MODELS[2]:
        # Croston estimates a constant average demand rate.
        prediction = forecast_next(h, model)
        return np.full(horizon, prediction, dtype=float)

    raise ValueError(f"Unknown model: {model}")


def simulate(weeks, model, lead_time=1, initial_stock=0,
             safety_weeks=0.0, history=(), initial_pipeline=None):
    """Simulate weekly inventory with end-of-week ordering.

    An order placed at the end of week t with lead time L
    arrives at the beginning of week t + L.
    """
    if not isinstance(lead_time, (int, np.integer)) or lead_time < 1:
        raise ValueError("lead_time must be a positive integer")

    if (
        not np.isfinite(initial_stock)
        or not np.isfinite(safety_weeks)
        or initial_stock < 0
        or safety_weeks < 0
    ):
        raise ValueError(
            "Initial stock and safety multiplier must be finite "
            "and nonnegative"
        )

    if initial_pipeline is not None:
        raise ValueError(
            "initial_pipeline not implemented; start with empty pipeline"
        )

    hist = list(map(float, history))

    if any(not np.isfinite(x) or x < 0 for x in hist):
        raise ValueError(
            "Historical demand must be finite and nonnegative"
        )

    stock = float(initial_stock)
    pipeline = {}
    rows = []

    for i, r in enumerate(weeks.itertuples(index=False)):
        wk = r.wk
        d = float(r.units)
        exclude = bool(r.exclude_week)

        if not np.isfinite(d) or d < 0:
            raise ValueError(
                "units must be finite and nonnegative"
            )

        # Receive orders arriving at the start of this week
        received = pipeline.pop(i, 0.0)
        stock += received

        # Fulfill current-week demand
        fulfilled = min(stock, d)
        lost = d - fulfilled
        stock -= fulfilled

        # Update history after observing current-week demand
        hist.append(d)

        # Forecast future demand
       
        # Forecast every week in the replenishment horizon
        future_forecasts = forecast_horizon(
            hist,
            model,
            horizon=lead_time
        )

        # Forecast for next week, retained for dashboard plotting
        prediction = float(future_forecasts[0])

        # Expected total demand during supplier lead time
        lead_time_demand = float(future_forecasts.sum())

        # Safety stock based on recent observed demand variability
        recent = np.asarray(hist[-13:], dtype=float)

        sigma = (
            float(recent.std(ddof=1))
            if len(recent) > 1 else 0.0
        )

        safety_stock = (
            safety_weeks * sigma * math.sqrt(lead_time)
        )

        # Order-up-to target
        target = math.ceil(
            lead_time_demand + safety_stock
        )


        # Account for outstanding orders
        on_order = sum(pipeline.values())

        # Calculate replenishment quantity
        order = max(0.0, target - stock - on_order)

        # Schedule delivery
        if order > 0:
            arrival_week = i + lead_time

            pipeline[arrival_week] = (
                pipeline.get(arrival_week, 0.0) + order
            )

        # Record weekly results
        rows.append({
            "wk": wk,
            "demand": d,
            "forecast_next": prediction,
            "target_stock": target,
            "received": received,
            "fulfilled": fulfilled,
            "lost_units": lost,
            "ending_stock": stock,
            "on_order": on_order,
            "order_qty": order,
            "exclude_week": exclude,
            "lead_time_demand": lead_time_demand,
            "safety_stock": safety_stock,
        })

    return pd.DataFrame(rows)


def score(results):
    v = results.loc[~results.exclude_week]
    demand = v.demand.sum()
    return dict(fill_rate=float(v.fulfilled.sum()/demand) if demand else float('nan'),
                average_stock=float(v.ending_stock.mean()),
                lost_units=float(v.lost_units.sum()),
                total_ordered=float(v.order_qty.sum()),
                scored_weeks=len(v))


def evaluate_calibration(series, lead_time=1, safety_grid=(0, 0.5, 1, 1.5, 2, 3, 4), target_fill=0.95):
    """Tune each model on calib; test remains untouched.

    Initial inventory is identical across methods, based on pre-calibration
    average demand and a common protection period. All orders start empty.
    """
    series = series.sort_values('wk').copy()
    before = series.loc[series.split.isin(['train','val1','val2','val3'])]
    calib = series.loc[series.split.eq('calib'), ['wk','units','exclude_week']]
    if calib.empty or before.empty:
        raise ValueError('Need prior history and calibration weeks')
    hist = before.units.to_numpy(dtype=float)
    init = math.ceil(float(np.mean(hist[-13:])) * (lead_time))
    summaries, traces = [], {}
    for model in MODELS:
        candidates = []
        for z in safety_grid:
            out = simulate(calib, model, lead_time, init, z, hist)
            met = score(out)
            candidates.append((float(z), out, met))
        feasible = [c for c in candidates if np.isfinite(c[2]['fill_rate']) and c[2]['fill_rate'] >= target_fill]
        # Prefer lowest average inventory among feasible; otherwise highest fill rate.
        chosen = (min(feasible, key=lambda c: (c[2]['average_stock'], c[0])) if feasible
                  else max(candidates, key=lambda c: (np.nan_to_num(c[2]['fill_rate'], nan=-1), -c[2]['average_stock'])))
        z, out, met = chosen
        summaries.append(dict(model=model, safety_multiplier=z, initial_stock=init,
                              meets_target=bool(met['fill_rate'] >= target_fill), **met))
        traces[model] = out
    return pd.DataFrame(summaries), traces


def evaluate_test(series, calibrated, lead_time=1):
    """Test with frozen safety parameters, no test-period tuning.

    History through calib is permitted for online forecasts; inventory starts
    at a common pre-test baseline (no carry-over from calibration).
    """
    series = series.sort_values('wk').copy()
    before = series.loc[~series.split.eq('test') & (series.wk < series.loc[series.split.eq('test'),'wk'].min())]
    test = series.loc[series.split.eq('test'), ['wk','units','exclude_week']]
    if test.empty or before.empty:
        raise ValueError('Need prior history and test weeks')
    hist = before.units.to_numpy(dtype=float)

    # Freeze the initial stock chosen during calibration
    init = int(calibrated["initial_stock"].iloc[0])

    rows, traces = [], {}
    for r in calibrated.itertuples(index=False):
        out = simulate(test, r.model, lead_time, init, r.safety_multiplier, hist)
        rows.append(dict(model=r.model, safety_multiplier=r.safety_multiplier,
                         initial_stock=init, **score(out)))
        traces[r.model] = out
    return pd.DataFrame(rows), traces
