"""RQ3 reproducible weekly inventory simulation.

Orders are placed at the end of week t, after demand is observed.

Orders with lead time L arrive at the beginning of week t + L.

Forecasts use demand observed through week t.
"""
import math
import numpy as np
import pandas as pd

MODELS = (
    'Moving Average (4-week)',
    'Seasonal Naive (52-week)',
    'Croston (alpha=0.1)'
)


# Assumptions agreed for Chunk 2, October 27.
SHELF_LIFE_WEEKS = {
    "BREAD/BAKERY": 1,
    "DELI": 1,
    "PREPARED FOODS": 1,
    "SEAFOOD": 1,
    "MEATS": 1,
    "POULTRY": 1,
    "DAIRY": 2,
    "EGGS": 3,
}

LEAD_TIME_SCENARIOS = (1, 2, 3, 4)



def shelf_life_for_family(family, adjustment=0):
    """Return assumed shelf life in weeks.

    None means no spoilage. Family names must be valid
    when provided.
    """
    if adjustment not in (-1, 0, 1):
        raise ValueError(
            "adjustment must be -1, 0 or 1"
        )

    if family is None:
        return None  # Backward compatibility

    family = str(family).strip().upper()

    valid_families = {
        "AUTOMOTIVE", "BABY CARE", "BEAUTY",
        "BEVERAGES", "BOOKS", "BREAD/BAKERY",
        "CELEBRATION", "CLEANING", "DAIRY",
        "DELI", "EGGS", "FROZEN FOODS",
        "GROCERY I", "GROCERY II", "HARDWARE",
        "HOME AND KITCHEN I", "HOME AND KITCHEN II",
        "HOME APPLIANCES", "HOME CARE",
        "LADIESWEAR", "LAWN AND GARDEN",
        "LINGERIE", "LIQUOR,WINE,BEER",
        "MAGAZINES", "MEATS", "PERSONAL CARE",
        "PET SUPPLIES", "PLAYERS AND ELECTRONICS",
        "POULTRY", "PREPARED FOODS",
        "PRODUCE", "SCHOOL AND OFFICE SUPPLIES",
        "SEAFOOD"
    }

    if family not in valid_families:
        raise ValueError(
            f"Unknown product family: {family}"
        )

    base = SHELF_LIFE_WEEKS.get(family)

    if base is None:
        return None

    return max(1, base + adjustment)


def lead_time_scenarios_stub():
    return LEAD_TIME_SCENARIOS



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

def projected_usable_stock(
    batches,
    pipeline,
    forecasts,
    current_week,
    lead_time,
    shelf_life,
):
    """Project usable stock at the start of the arrival week.

    Uses only current inventory, scheduled receipts and
    forecasts available at the current decision time.

    Does not modify the actual inventory or pipeline.
    """
    if shelf_life == 1:
        return 0.0

    projected_batches = [
        batch.copy() for batch in batches
    ]

    arrival_week = current_week + lead_time

    # Simulate weeks before the new order arrives.
    for future_week in range(
        current_week + 1,
        arrival_week,
    ):
        received = pipeline.get(future_week, 0.0)

        if received > 0:
            projected_batches.append({
                "arrival_week": future_week,
                "quantity": float(received),
            })

        # Consume projected inventory using FIFO.
        forecast_index = future_week - current_week - 1

        remaining_demand = float(
            forecasts[forecast_index]
        )

        for batch in projected_batches:
            sold = min(
                batch["quantity"],
                remaining_demand,
            )

            batch["quantity"] -= sold
            remaining_demand -= sold

            if remaining_demand <= 0:
                break

        # Remove inventory that expires before
        # the new order arrives.
        projected_batches = [
            batch
            for batch in projected_batches
            if batch["quantity"] > 1e-10
            and (
                future_week
                - batch["arrival_week"]
                + 1
            ) < shelf_life
        ]

    # Only inventory still usable in the arrival week.
    usable_stock = sum(
        batch["quantity"]
        for batch in projected_batches
        if arrival_week - batch["arrival_week"]
        < shelf_life
    )

    return float(usable_stock)

def simulate(
    weeks,
    model,
    lead_time=1,
    initial_stock=0,
    safety_weeks=0.0,
    history=(),
    initial_pipeline=None,
    family=None,
    shelf_life_adjustment=0,
    forecast_fn=None,
    target_fn=None,
    safety_sigma=None,
):
    """Weekly lost-sales simulation with FIFO and optional spoilage.

    Optional hooks (defaults keep the original behaviour):
    - forecast_fn(wk) returns the weekly forecasts for weeks
      t+1..t+L made at the end of week wk, replacing the
      internal benchmark forecast (used for LightGBM).
    - target_fn(wk) returns the order-up-to target directly,
      replacing forecast plus safety stock (quantile policy).
    - safety_sigma is a fixed error scale from the method's own
      past forecast errors. It replaces the demand standard
      deviation: safety = safety_weeks * safety_sigma. For
      nonperishables it is the RMSE of the L-week total
      forecast, for perishables of the arrival-week forecast,
      so no sqrt(L) is applied.

    Orders placed after week t arrive at start of week t+L.
    Initial stock is treated as a fresh batch at period start.
    """

    if (
        not isinstance(lead_time, (int, np.integer))
        or isinstance(lead_time, (bool, np.bool_))
        or lead_time not in LEAD_TIME_SCENARIOS
    ):
        raise ValueError("lead_time must be an integer from 1 to 4")
    if (
        not np.isfinite(initial_stock)
        or initial_stock < 0
        or not np.isfinite(safety_weeks)
        or safety_weeks < 0
    ):
        raise ValueError("Invalid initial stock or safety multiplier")

    hist = [float(x) for x in history]

    if any(not np.isfinite(x) or x < 0 for x in hist):
        raise ValueError("Invalid historical demand")

    shelf_life = shelf_life_for_family(
        family,
        shelf_life_adjustment,
    )

    # Each batch records receipt week and remaining quantity.
    # Initial stock is assumed fresh, with receipt week 0.
    batches = (
        [{"arrival_week": 0, "quantity": float(initial_stock)}]
        if initial_stock > 0 else []
    )

    # Initial pipeline contains deliveries scheduled
    # before the simulation period begins.
    pipeline = {}

    if initial_pipeline is not None:
        for arrival, quantity in initial_pipeline.items():
            if (
                not isinstance(arrival, (int, np.integer))
                or isinstance(arrival, (bool, np.bool_))
                or not 1 <= arrival < lead_time
            ):
                raise ValueError(
                    "Initial pipeline arrival must be "
                    "between week 1 and lead_time - 1"
                )

            quantity = float(quantity)

            if not np.isfinite(quantity) or quantity < 0:
                raise ValueError(
                    "Invalid initial pipeline quantity"
                )

            if quantity > 0:
                pipeline[int(arrival)] = quantity

    rows = []

    for t, row in enumerate(weeks.itertuples(index=False)):
        
        demand = float(row.units)

        # Flagged weeks are excluded from forecasting history
        # and primary scoring, but not physical inventory flow.
        raw_exclude = getattr(
            row, "exclude_week", False
        )

        exclude = (
            False
            if pd.isna(raw_exclude)
            else bool(raw_exclude)
        )

        # Genuine zero-sales weeks remain valid demand
        # observations unless explicitly excluded.


        if not np.isfinite(demand) or demand < 0:
            raise ValueError("Demand must be finite and nonnegative")

        starting_stock = sum(b["quantity"] for b in batches)

        # 1. Receive scheduled deliveries.
        received = pipeline.pop(t, 0.0)

        if received > 0:
            batches.append({
                "arrival_week": t,
                "quantity": float(received),
            })

        # Inventory available immediately after deliveries.
        available = sum(b["quantity"] for b in batches)

        # 2. Fulfill demand using FIFO.
        remaining_demand = demand
        fulfilled = 0.0

        for batch in batches:
            sold = min(batch["quantity"], remaining_demand)
            batch["quantity"] -= sold
            remaining_demand -= sold
            fulfilled += sold

            if remaining_demand <= 0:
                break

        lost = max(0.0, demand - fulfilled)

        # 3. Expire batches at the end of their last usable week.
        spoiled = 0.0
        surviving = []

        for batch in batches:
            if shelf_life is not None:
                age = t - batch["arrival_week"] + 1
                expired = age >= shelf_life
            else:
                expired = False

            if expired:
                spoiled += batch["quantity"]
            elif batch["quantity"] > 1e-10:
                surviving.append(batch)

        batches = surviving
        ending_stock = sum(b["quantity"] for b in batches)

        # 4. Update forecast history only for eligible weeks.
        if not exclude:
            hist.append(demand)

        # 5. Forecast demand over the replenishment horizon.
        if forecast_fn is not None:
            forecasts = np.asarray(
                forecast_fn(row.wk), dtype=float
            )
            if forecasts.shape != (lead_time,):
                raise ValueError(
                    "forecast_fn must return lead_time values"
                )
        else:
            forecasts = forecast_horizon(
                hist,
                model,
                horizon=lead_time,
            )

        prediction = float(forecasts[0])
        lead_time_demand = float(forecasts.sum())
        arrival_week_demand = float(forecasts[-1])

        recent = np.asarray(hist[-13:], dtype=float)

        sigma = (
            float(recent.std(ddof=1))
            if len(recent) > 1 else 0.0
        )

        error_based = safety_sigma is not None

        if error_based:
            sigma = float(safety_sigma)

        on_order = sum(pipeline.values())

        # 6. Apply shelf-life-aware replenishment policy.
        if shelf_life is None:

            # Nonperishable: retain original policy.
            replenishment_policy = "lead_time_demand"

            safety_stock = (
                safety_weeks * sigma
                if error_based
                else safety_weeks
                * sigma
                * math.sqrt(lead_time)
            )

            target = math.ceil(
                lead_time_demand + safety_stock
            )

            projected_stock = ending_stock + on_order

        else:

            # Perishable: replenish for the arrival week.
            replenishment_policy = "arrival_week_demand"

            safety_stock = safety_weeks * sigma

            target = math.ceil(
                arrival_week_demand + safety_stock
            )

            projected_stock = projected_usable_stock(
                batches=batches,
                pipeline=pipeline,
                forecasts=forecasts,
                current_week=t,
                lead_time=lead_time,
                shelf_life=shelf_life,
            )

        if target_fn is not None:
            # Quantile policy: the forecast quantile is the
            # order-up-to level, so no separate safety stock.
            safety_stock = 0.0
            target = math.ceil(max(0.0, float(target_fn(row.wk))))

        order = max(
            0.0,
            target - projected_stock,
        )


        arrival_week = np.nan

        if order > 0:
            arrival_week = t + lead_time
            pipeline[arrival_week] = (
                pipeline.get(arrival_week, 0.0) + order
            )

        # Approximate weekly average shelf inventory.
        # Beginning stock is measured after deliveries.
        # Ending stock is measured after sales and spoilage.
        average_week_stock = (
            available + ending_stock
        ) / 2.0

        rows.append({
            "wk": row.wk,
            "starting_stock": starting_stock,
            "received": received,
            "available_stock": available,
            "demand": demand,
            "fulfilled": fulfilled,
            "lost_units": lost,
            "spoiled_units": spoiled,
            "ending_stock": ending_stock,
            "average_week_stock": average_week_stock,
            "forecast_next": prediction,
            "lead_time_demand": lead_time_demand,
            "arrival_week_demand": arrival_week_demand,
            "projected_usable_stock": (
                projected_stock
                if shelf_life is not None
                else np.nan
            ),
            "replenishment_policy": replenishment_policy,
            "shelf_life_weeks": shelf_life,
            "safety_stock": safety_stock,
            "target_stock": target,
            "on_order": on_order,
            "order_qty": order,
            "order_arrival_week": arrival_week,
            "exclude_week": exclude,
        })

    return pd.DataFrame(rows)


def score(results):
    valid = results.loc[
        ~results["exclude_week"].astype(bool)
    ]

    total_demand = valid["demand"].sum()

    return {
        "fill_rate": (
            float(valid["fulfilled"].sum() / total_demand)
            if total_demand > 0 else float("nan")
        ),
        "average_stock": float(
            valid["average_week_stock"].mean()
        ),
        "lost_units": float(valid["lost_units"].sum()),
        "spoiled_units": float(valid["spoiled_units"].sum()),
        "total_ordered": float(valid["order_qty"].sum()),
        "scored_weeks": len(valid),
    }



def initial_stock_for_run(history, model, lead_time, safety_weeks):
    """Calculate method-specific initial stock without future demand."""

    hist = np.asarray(history, dtype=float)

    if len(hist) == 0:
        raise ValueError("Initial stock requires prior demand history")

    expected_demand = forecast_horizon(
        hist,
        model,
        horizon=lead_time
    ).sum()

    recent = hist[-13:]

    sigma = (
        float(recent.std(ddof=1))
        if len(recent) > 1 else 0.0
    )

    safety_stock = (
        safety_weeks * sigma * math.sqrt(lead_time)
    )

    return math.ceil(expected_demand + safety_stock)

# Use same initial stock for all models, so different policies are more comparable.
def common_initial_stock(
    history,
    lead_time,
    lookback=13,
    initial_safety_multiplier=1.0,
):
    """Calculate a common initial stock for all forecast models.

    Uses only eligible demand observations before the
    simulation period.

    The initial stock is independent of forecast model
    and calibrated safety multiplier.
    """
    if not isinstance(lead_time, (int, np.integer)) or lead_time < 1:
        raise ValueError("lead_time must be a positive integer")

    if lookback < 1:
        raise ValueError("lookback must be positive")

    hist = np.asarray(history, dtype=float)

    if hist.size == 0:
        raise ValueError("Need pre-test demand history")

    if not np.all(np.isfinite(hist)) or np.any(hist < 0):
        raise ValueError("History must be finite and nonnegative")

    recent = hist[-lookback:]

    mean_demand = float(recent.mean())

    sigma = (
        float(recent.std(ddof=1))
        if len(recent) > 1
        else 0.0
    )

    expected_demand = mean_demand * lead_time

    safety_stock = (
        initial_safety_multiplier
        * sigma
        * math.sqrt(lead_time)
    )

    return max(
        0,
        math.ceil(expected_demand + safety_stock)
    )

def common_initial_inventory(
    history,
    lead_time,
    family=None,
    shelf_life_adjustment=0,
    lookback=13,
    initial_safety_multiplier=1.0,
):
    """Return common initial on-hand stock and pipeline.

    Nonperishables retain the original initialization.

    Perishables start with one week of stock and
    scheduled weekly deliveries until newly placed
    orders can arrive.
    """
    shelf_life = shelf_life_for_family(
        family,
        shelf_life_adjustment,
    )

    if shelf_life is None:

        initial_stock = common_initial_stock(
            history=history,
            lead_time=lead_time,
            lookback=lookback,
            initial_safety_multiplier=(
                initial_safety_multiplier
            ),
        )

        return initial_stock, {}

    weekly_stock = common_initial_stock(
        history=history,
        lead_time=1,
        lookback=lookback,
        initial_safety_multiplier=(
            initial_safety_multiplier
        ),
    )

    initial_pipeline = {
        week: float(weekly_stock)
        for week in range(1, lead_time)
    }

    return weekly_stock, initial_pipeline

def evaluate_calibration(
    series,
    lead_time=1,
    safety_grid=(0, 0.5, 1, 1.5, 2, 3, 4),
    target_fill=0.95,
    family=None,
    shelf_life_adjustment=0,
):
    """Calibrate safety stock using pre-calibration history.

    Each candidate is simulated with the selected family's
    spoilage assumptions.

    The selected safety multiplier minimizes average stock
    among candidates reaching the target fill rate.
    """

    series = series.sort_values("wk").copy()

    before = series.loc[
        series.split.isin([
            "train", "val1", "val2", "val3"
        ])
    ]

    calib = series.loc[
        series.split.eq("calib"),
        ["wk", "units", "exclude_week"]
    ]

    if calib.empty or before.empty:
        raise ValueError(
            "Need prior history and calibration weeks"
        )

    # Excluded weeks do not enter forecast history.
    hist = before.loc[
        ~before.exclude_week.fillna(False).astype(bool),
        "units"
    ].to_numpy(dtype=float)

    
    # Same initial inventory for every model and safety
    # multiplier within this calibration experiment.
    init, initial_pipeline = common_initial_inventory(
        history=hist,
        lead_time=lead_time,
        family=family,
        shelf_life_adjustment=shelf_life_adjustment,
        lookback=13,
        initial_safety_multiplier=1.0,
    )

    summaries = []
    traces = []

    for model in MODELS:
        candidates = []

        for z in safety_grid:
            # Reuse the shared initial inventory.
            # Only replenishment decisions differ.


            # Spoilage is included during calibration.
            out = simulate(
                calib,
                model,
                lead_time=lead_time,
                initial_stock=init,
                initial_pipeline=initial_pipeline,
                safety_weeks=z,
                history=hist,
                family=family,
                shelf_life_adjustment=shelf_life_adjustment,
            )

            metrics = score(out)

            candidates.append(
                (float(z), init, out, metrics)
            )

        feasible = [
            candidate
            for candidate in candidates
            if np.isfinite(candidate[3]["fill_rate"])
            and candidate[3]["fill_rate"] >= target_fill
        ]

        if feasible:
            chosen = min(
                feasible,
                key=lambda candidate: (
                    candidate[3]["average_stock"],
                    candidate[0]
                )
            )
        else:
            chosen = max(
                candidates,
                key=lambda candidate: (
                    np.nan_to_num(
                        candidate[3]["fill_rate"],
                        nan=-1
                    ),
                    -candidate[3]["average_stock"]
                )
            )

        z, init, out, metrics = chosen

        summaries.append({
            "model": model,
            "family": family,
            "safety_multiplier": z,
            "initial_stock": init,
            "initial_pipeline_units": float(
                sum(initial_pipeline.values())
            ),
            "meets_target": bool(
                np.isfinite(metrics["fill_rate"])
                and metrics["fill_rate"] >= target_fill
            ),
            **metrics
        })

        traces.append((model, out))

    return pd.DataFrame(summaries), dict(traces)



def evaluate_test(
    series,
    calibrated,
    lead_time=1,
    family=None,
    shelf_life_adjustment=0,
    initial_lookback=13,
    initial_safety_multiplier=1.0,
):
    """Evaluate models using common initial inventory.

    - All models start with the same stock.
    - Initial stock uses pre-test demand only.
    - Each model retains its calibrated safety multiplier.
    - Family-specific spoilage remains enabled.
    - Test data is not used to initialize stock.
    """

    series = series.sort_values("wk").copy()

    test = series.loc[
        series.split.eq("test"),
        ["wk", "units", "exclude_week"]
    ]

    if test.empty:
        raise ValueError("Need test weeks")

    test_start = test["wk"].min()

    before = series.loc[
        series.wk < test_start
    ]

    if before.empty:
        raise ValueError(
            "Need demand history before test"
        )

    # Excluded weeks are not used for initialization
    # or forecasting history.
    hist = before.loc[
        ~before.exclude_week.fillna(False).astype(bool),
        "units"
    ].to_numpy(dtype=float)

    if len(hist) == 0:
        raise ValueError(
            "No eligible pre-test demand observations"
        )

    # Calculate common initial inventory once.
    # Independent of model and calibrated safety multiplier.
    shared_initial_stock, initial_pipeline = (
        common_initial_inventory(
            history=hist,
            lead_time=lead_time,
            family=family,
            shelf_life_adjustment=shelf_life_adjustment,
            lookback=initial_lookback,
            initial_safety_multiplier=(
                initial_safety_multiplier
            ),
        )
    )

    rows = []
    traces = {}

    for r in calibrated.itertuples(index=False):

    # Safety multiplier is frozen from calibration.
        out = simulate(
            test,
            r.model,
            lead_time=lead_time,
            initial_stock=shared_initial_stock,
            initial_pipeline=initial_pipeline,
            safety_weeks=r.safety_multiplier,
            history=hist,
            family=family,
            shelf_life_adjustment=shelf_life_adjustment,
        )

        metrics = score(out)

        rows.append({
            "model": r.model,
            "family": family,
            "lead_time": lead_time,
            "safety_multiplier": r.safety_multiplier,
            "initial_stock": shared_initial_stock,
            "initial_pipeline_units": float(
                sum(initial_pipeline.values())
            ),
            "meets_target": bool(
                np.isfinite(metrics["fill_rate"])
                and metrics["fill_rate"] >= 0.95
            ),
            **metrics,
        })

        traces[r.model] = out

    return pd.DataFrame(rows), traces
