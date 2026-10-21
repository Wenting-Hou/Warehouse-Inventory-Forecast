"""Chunk 1: weekly lost-sales inventory skeleton.

Orders placed at END of week t arrive at START of week t + lead_time.
This is consistent with the current RQ3 dashboard convention.
"""
import math
import numpy as np
import pandas as pd


def spoilage_stub(stock, *, week, item_nbr=None):
    """Chunk 2 placeholder: return spoilage quantity; currently always zero."""
    return 0.0


def lead_time_scenarios_stub():
    """Chunk 2 placeholder: lead-time sensitivity experiment configuration."""
    return (1, 2, 3)


def simulate_ma4(weeks, *, lead_time=1, initial_stock=0, history=(), safety_weeks=0.0):
    """One row/week; uses observed sales as demand proxy, lost sales not backordered.

    Forecast is computed after observing current week; order-up-to protection
    horizon is lead_time under this specific receipt convention.
    """
    if not isinstance(lead_time, (int, np.integer)) or lead_time < 1:
        raise ValueError('lead_time must be a positive integer')
    if not np.isfinite(initial_stock) or initial_stock < 0:
        raise ValueError('initial_stock must be finite and nonnegative')
    if not np.isfinite(safety_weeks) or safety_weeks < 0:
        raise ValueError('safety_weeks must be finite and nonnegative')
    hist = [float(x) for x in history]
    if not np.isfinite(hist).all() or any(x < 0 for x in hist):
        raise ValueError('history must be finite and nonnegative')
    stock, pipeline, records = float(initial_stock), {}, []
    for t, row in enumerate(weeks.itertuples(index=False)):
        demand = float(row.units)
        if not np.isfinite(demand) or demand < 0:
            raise ValueError('demand must be finite and nonnegative')
        start_stock = stock
        received = pipeline.pop(t, 0.0)
        available = start_stock + received
        fulfilled = min(available, demand)
        lost = demand - fulfilled
        spoilage = spoilage_stub(available - fulfilled, week=t)
        if spoilage < 0 or spoilage > available - fulfilled:
            raise ValueError('invalid spoilage quantity')
        stock = available - fulfilled - spoilage
        hist.append(demand)
        forecast = float(np.mean(hist[-4:]))
        recent = np.asarray(hist[-13:], dtype=float)
        sigma = float(recent.std(ddof=1)) if len(recent) > 1 else 0.0
        protection = lead_time
        target = math.ceil(forecast * protection + safety_weeks * sigma * math.sqrt(protection))
        on_order = sum(pipeline.values())
        order_qty = max(0.0, target - stock - on_order)
        arrival_week = t + lead_time
        if order_qty > 0:
            pipeline[arrival_week] = pipeline.get(arrival_week, 0.0) + order_qty
        records.append(dict(wk=row.wk, starting_stock=start_stock, received=received,
                            demand=demand, fulfilled=fulfilled, lost_units=lost,
                            spoilage=spoilage, ending_stock=stock, forecast_next=forecast,
                            target_stock=target, on_order=on_order, order_qty=order_qty,
                            order_arrival_week=arrival_week if order_qty > 0 else np.nan,
                            exclude_week=bool(getattr(row, 'exclude_week', False))))
    return pd.DataFrame(records)


def score(trace):
    valid = trace.loc[~trace.exclude_week]
    total_demand = valid.demand.sum()
    return dict(fill_rate=float(valid.fulfilled.sum() / total_demand) if total_demand else float('nan'),
                average_stock=float(valid.ending_stock.mean()),
                lost_units=float(valid.lost_units.sum()),
                scored_weeks=len(valid))
