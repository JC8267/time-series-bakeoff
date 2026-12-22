"""Frozen US HFO calendar challengers, scored against the December point models."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from run_bakeoff import gregorian_easter, labor_day, memorial_day, thanksgiving_date
from run_interval_study import saved_windows
from study_data import REFRESH, load_history, study_parser, write_study_manifest

OUT = Path("outputs_calendar_backtest_20261217")
DAY = pd.Timedelta(days=1)
MODELS = ["baseline", "moving", "fixed", "calendar"]


@lru_cache
def calendar_rules(year, lag):
    swaps, effects = {}, {}
    for event in (gregorian_easter, memorial_day, labor_day, thanksgiving_date):
        projected = (event(year - 1) + lag * DAY).to_period("W-WED").start_time
        target = event(year).to_period("W-WED").start_time
        if projected != target:
            for i in range(7):
                a, b = projected + i * DAY, target + i * DAY
                swaps[a], swaps[b] = b - lag * DAY, a - lag * DAY
    for month, day in [(1, 1), (7, 4), (12, 25)]:
        source = pd.Timestamp(year - 1, month, day)
        projected, target = source + lag * DAY, pd.Timestamp(year, month, day)
        if projected != target:
            effects[projected], effects[target] = (source, -1), (source, 1)
    return swaps, effects


def calendar_forecast(history, horizon, days):
    """Use only a daily series through the origin, then aggregate complete weeks."""
    lag = 364 if days == 1 else 365
    dates = pd.date_range(history.index[-1] + DAY, periods=horizon * days)
    baseline = history.to_numpy(dtype=float)[-lag:][np.arange(len(dates)) % lag]
    moving = baseline.copy()
    fixed = baseline.copy()
    for year in range(dates[0].year, dates[-1].year + 2):  # January 1 can project into December.
        swaps, effects = calendar_rules(year, lag)
        for target, source in swaps.items():
            if target in dates and source in history.index:
                moving[dates.get_loc(target)] = history.at[source]
        for target, (source, sign) in effects.items():
            if target not in dates:
                continue
            before, after = source - 14 * DAY, source + 14 * DAY
            if before in history.index and after in history.index:
                lift = history.at[source] - (history.at[before] + history.at[after]) / 2
                i = dates.get_loc(target)
                fixed[i] = max(0, baseline[i] + sign * lift)
    values = np.column_stack([baseline, moving, fixed, moving + (fixed - baseline)])
    return pd.DataFrame(values.reshape(horizon, days, 4).sum(axis=1),
                        index=dates[days - 1::days], columns=MODELS)


def roll(sales, h, days, refresh_dir=REFRESH):
    """Forecast every window that finishes by the last sales date and check the saved ones."""
    label, grid, origins = saved_windows(sales, h, days, refresh_dir)
    grid = grid.set_index(["cutoff", "ds"])
    frozen = grid.index.unique("cutoff")
    actual = sales.rolling(days).sum()
    rows = []
    for cutoff in origins[origins >= sales.index[364]]:
        pred = calendar_forecast(sales.loc[:cutoff], h, days)
        pred["actual"] = actual.loc[pred.index]
        pred["cutoff"] = cutoff
        pred["frozen"] = cutoff in frozen
        rows.append(pred)
    result = pd.concat(rows).rename_axis("ds").reset_index()
    check = result[result.frozen].set_index(["cutoff", "ds"])
    assert check.index.equals(grid.index)
    np.testing.assert_allclose(check[["baseline", "actual"]], grid[["forecast", "actual"]], atol=.01, rtol=0)
    return result.assign(horizon=label)


def scores(frame):
    error = frame[MODELS].sub(frame.actual, axis=0)
    return pd.DataFrame(dict(wape=error.abs().sum() / frame.actual.sum(),
                             bias=error.sum() / frame.actual.sum(), observations=len(frame)))


def main(argv=None):
    args = study_parser(__doc__, OUT).parse_args(argv)
    sales, out = load_history(args.refresh_dir, args.history_csv, args.end), args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    folds, unique = [], []
    for days, horizons in [(1, [28, 91, 180, 365]), (7, [4, 12, 26, 52])]:
        for h in horizons:
            grid = roll(sales, h, days, args.refresh_dir)
            for cutoff, group in grid.groupby("cutoff"):
                folds.append(scores(group).assign(horizon=group.horizon.iloc[0], cutoff=cutoff,
                                                  frozen=group.frozen.iloc[0], end=group.ds.max()))
        # Non-overlapping four-week blocks include the final partial block.
        actual = sales.rolling(days).sum()
        first = "2019-01-03" if days == 7 else "2019-01-01"
        for start in pd.date_range(first, sales.index[-1], freq="28D"):
            h = min(28, (sales.index[-1] - start).days + 1) // days
            if h:
                pred = calendar_forecast(sales.loc[:start - DAY], h, days)
                unique.append(pred.assign(actual=actual.loc[pred.index], days=days))

    points = pd.concat(unique).rename_axis("ds").reset_index()
    points.to_csv(out / "predictions.csv", index=False)
    # Exclude 2020-22 and a January buffer for the fixed-date reference neighbors.
    clean = (points.ds < "2020-01-01") | (points.ds >= "2023-02-01")
    periods = {"all": points.ds.notna(), "clean": clean, "exposed_buffer": ~clean,
               "clean_pre2026": clean & (points.ds < "2026-01-01")}
    periods.update({str(y): points.ds.dt.year == y for y in points.ds.dt.year.unique()})
    summary = [scores(group).assign(days=days, period=period) for period, mask in periods.items()
               for days, group in points[mask].groupby("days")]
    pd.concat(summary).to_csv(out / "summary.csv", index_label="model")
    folds = pd.concat(folds).rename_axis("model").reset_index()
    folds.to_csv(out / "folds.csv", index=False)
    clean_folds = (folds.end < "2020-01-01") | (folds.cutoff >= "2023-01-31")
    for name, subset in [("all", folds), ("frozen", folds[folds.frozen]), ("clean", folds[clean_folds])]:
        subset.groupby(["horizon", "model"]).agg(origins=("cutoff", "size"), wape=("wape", "mean"),
                                                bias=("bias", "mean")).to_csv(out / f"{name}_horizons.csv")
    write_study_manifest(out, "run_calendar_backtest.py", args, sales.index[-1], folds.horizon.unique(), MODELS)


if __name__ == "__main__":
    main()
