"""Compare daily adaptive intervals on matched seasonal and calendar paths."""

from pathlib import Path

import numpy as np
import pandas as pd

from run_calendar_backtest import DAY, calendar_forecast, roll
from run_interval_study import OUT as HISTORY, REFRESH, bands, error_scale, summarize

OUT = Path("outputs_calendar_intervals_20261217")


def intervals(sales, grid, horizon):
    grid = grid.sort_values(["cutoff", "ds"])
    origins = pd.DatetimeIndex(grid.cutoff.unique())
    ends = origins + horizon * DAY
    actual = grid.actual.to_numpy().reshape(-1, horizon)
    paths = {m: grid[m].to_numpy().reshape(-1, horizon) for m in ("baseline", "calendar")}
    for i, cutoff in enumerate([*origins, sales.index[-1]]):
        prior = np.flatnonzero(ends <= cutoff)[-8:]
        if len(prior) < 4:
            continue
        recent = calendar_forecast(sales.loc[:cutoff - 84 * DAY], 84, 1)
        observed = sales.loc[recent.index].to_numpy()
        live = i == len(origins)
        if live:
            future = calendar_forecast(sales, horizon, 1)
        for model, method in [("baseline", "adaptive"), ("calendar", "calendar_adaptive"),
                              ("calendar", "calendar_recent8")]:
            f, a = paths[model][prior], actual[prior]
            point = future[model].to_numpy() if live else paths[model][i]
            scale = 1. if method == "calendar_recent8" else error_scale(recent[model].to_numpy(), observed, f, a)
            for total in ([False, True] if horizon in (180, 365) else [False]):
                p = point
                if total:
                    p, f, a = point.sum(keepdims=True), f.sum(1, keepdims=True), a.sum(1, keepdims=True)
                bounds = bands(p, f, a, 28, scale)
                result = pd.DataFrame(bounds.T, columns=["p025", "p10", "p90", "p975"])
                result["ds"] = pd.date_range(end=cutoff + horizon * DAY, periods=len(p))
                if not live:
                    result["actual"] = actual[i].sum() if total else actual[i]
                yield result.assign(cutoff=cutoff, horizon=f"{horizon}d", target="total" if total else "step",
                                    method=method, windows=len(prior), scale=scale, forecast=p)


def run(sales):
    OUT.mkdir(exist_ok=True)
    grids = {h: roll(sales, h, 1) for h in (28, 91, 180, 365)}
    for study in ("matched", "extended"):
        rows = pd.concat([frame for h, grid in grids.items()
                          for frame in intervals(sales, grid[grid.frozen] if study == "matched" else grid, h)],
                         ignore_index=True)
        bounds = rows[["p025", "p10", "forecast", "p90", "p975"]].to_numpy()
        assert np.isfinite(bounds).all() and (np.diff(bounds, axis=1) >= 0).all()
        scored = rows[rows.actual.notna()].copy()
        summary = summarize(scored)
        if study == "matched":
            original = summary.loc[pd.IndexSlice[:, :, "adaptive"], :]
            saved = pd.read_csv(HISTORY / "summary.csv", index_col=[0, 1, 2])
            np.testing.assert_allclose(original, saved.loc[original.index], atol=1e-10, rtol=0)
            summarize(scored[scored.cutoff.dt.year == 2026].copy()).to_csv(OUT / "origins_2026.csv")
            rows[rows.actual.isna()].drop(columns="actual").to_csv(OUT / "candidate_intervals.csv", index=False)
        summary.to_csv(OUT / f"{study}.csv")
        scored.to_csv(OUT / f"{study}_rows.csv", index=False)


if __name__ == "__main__":
    old, new = [pd.read_csv(path, index_col="transaction_date", parse_dates=True).sales
                for path in (HISTORY / "history.csv", REFRESH / "daily_sales.csv")]
    np.testing.assert_allclose(old.loc["2022"], new.loc["2022-01"], atol=.01, rtol=0)
    sales = pd.concat([old.loc[:"2021"], new])
    assert sales.index.equals(pd.date_range("2018-01-01", "2026-12-14")) and (sales > 0).all()
    run(sales)
