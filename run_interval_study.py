"""Compare calibration histories on the frozen December forecast grids."""

from pathlib import Path

import numpy as np
import pandas as pd

from run_interval_coverage_backtest import QUANTILE_LEVELS

REFRESH = Path("outputs_refresh_20261215")
OUT = Path("outputs_interval_study_20261215")


def historical_paths(sales, origins, horizon, days):
    lag = 364 if days == 1 else 365
    step = np.arange(horizon * days)
    start = sales.index.get_indexer(origins)[:, None] + 1
    targets = start + step
    sources = start - lag + step % lag
    exposed = (sales.index.year >= 2020) & (sales.index.year <= 2021)
    clean = ~(exposed[targets] | exposed[sources]).any(axis=1)

    def aggregate(indices):
        return sales.to_numpy()[indices].reshape(len(origins), horizon, days).sum(axis=2)

    return aggregate(sources), aggregate(targets), clean


def adaptive_scale(sales, cutoff, days, forecasts, actual):
    """Blend the historical error rate and the last 12 weeks' rate equally."""
    start = pd.DatetimeIndex([cutoff - pd.Timedelta(days=84)])
    recent_f, recent_a, _ = historical_paths(sales, start, 84 // days, days)
    return error_scale(recent_f, recent_a, forecasts, actual)


def error_scale(recent_f, recent_a, forecasts, actual):
    recent = np.abs(recent_a - recent_f).sum() / recent_f.sum()
    historical = np.abs(actual - forecasts).sum() / forecasts.sum()
    return .5 + .5 * recent / historical if historical else 1.


def bands(point, forecasts, actual, block, scale=1.):
    """Scale absolute errors by the forecast mean in each lead block."""
    parts = []
    for start in range(0, len(point), block):
        section = slice(start, start + block)
        base = forecasts[:, section]
        errors = np.abs(actual[:, section] - base) / base.mean(axis=1, keepdims=True)
        q80, q95 = np.quantile(errors, [0.80, 0.95])
        offsets = np.array([-q95, -q80, q80, q95])[:, None] * point[section].mean()
        parts.append(np.maximum(0, point[section] + offsets * scale))
    return np.hstack(parts)


def calibration_windows(ends, cutoff, frozen, post, clean):
    eligible = ends <= cutoff
    recent = np.flatnonzero(eligible & frozen)[-8:]
    if len(recent) < 4:
        return {}
    return dict(baseline=recent, symmetric=recent, recent8=recent, post2021=eligible & post,
                clean=eligible & clean, full=eligible)


def evaluate(sales, horizon, days):
    weekly = days == 7
    label = f"{horizon}w" if weekly else f"{horizon}d"
    folder = f"outputs_weekly_multifold_{label}_daily_reagg_pool" if weekly else f"outputs_multifold_{label}_validation"
    grid = pd.read_csv(REFRESH / folder / "multifold_grid_predictions.csv", parse_dates=["cutoff", "ds"])
    model = "daily_reagg_seasonal_naive_lag_365" if weekly else "seasonal_naive_lag_364"
    grid = grid[grid.model_name == model].sort_values(["cutoff", "ds"])
    original = pd.DatetimeIndex(grid.cutoff.unique())
    origins = pd.date_range(end=original[-1], periods=len(sales) // 28 + 1, freq="28D")
    origins = origins[origins >= sales.index[364 if weekly else 363]]
    forecasts, actual, clean = historical_paths(sales, origins, horizon, days)
    frozen = origins.isin(original)
    for values, column in [(forecasts, "forecast"), (actual, "actual")]:
        np.testing.assert_allclose(values[frozen].ravel(), grid[column], atol=.01, rtol=0)

    prefix = "weekly_" if weekly else ""
    live = pd.read_csv(REFRESH / f"outputs_{prefix}production_forecast" / f"{prefix}production_forecast.csv",
                       parse_dates=["training_cutoff", "ds"])
    live = live[live.model_name.str.startswith(f"final_{label}_")].sort_values("ds")
    assert len(live) == horizon
    ends = origins + pd.Timedelta(days=horizon * days)
    post = origins >= pd.Timestamp("2022-01-01") + pd.Timedelta(days=364 if weekly else 363)
    for cutoff in [*original, live.training_cutoff.iloc[0]]:
        current = cutoff > original[-1]
        point = live.forecast.to_numpy() if current else forecasts[origins.get_loc(cutoff)]
        histories = calibration_windows(ends, cutoff, frozen, post, clean)
        if not histories:
            continue
        histories["adaptive"] = histories["recent8"]
        for name, mask in histories.items():
            scale = adaptive_scale(sales, cutoff, days, forecasts[mask], actual[mask]) if name == "adaptive" else 1.
            for total in ([False, True] if label in ("180d", "365d") else [False]):
                if total and name == "symmetric":
                    continue  # One relative block already measures the whole path.
                p, f, a = point, forecasts[mask], actual[mask]
                if total:
                    p, f, a = p.sum(keepdims=True), f.sum(1, keepdims=True), a.sum(1, keepdims=True)
                if name == "baseline":
                    errors = (a - f) / f if total else a - f
                    offsets = np.quantile(errors, QUANTILE_LEVELS)[:, None]
                    bounds = np.maximum(0, p + offsets * (p if total else 1))
                elif name == "symmetric":
                    q80, q95 = np.quantile(np.abs(a - f), [.80, .95])
                    bounds = np.maximum(0, p + np.array([-q95, -q80, q80, q95])[:, None])
                else:
                    bounds = bands(p, f, a, 28 // days, scale)
                result = pd.DataFrame(bounds.T, columns=["p025", "p10", "p90", "p975"])
                if current:
                    result["ds"] = live.ds.to_numpy()[-len(p):]
                else:
                    y = actual[origins.get_loc(cutoff)]
                    result["actual"] = y.sum() if total else y
                yield result.assign(horizon=label, target="total" if total else "step", method=name,
                                    cutoff=cutoff, windows=len(f), forecast=p, scale=scale)


def summarize(rows):
    keys = ["target", "horizon", "method"]
    grouped = rows.groupby(keys)
    summary = grouped.cutoff.nunique().to_frame("origins")
    summary["windows"] = grouped.windows.mean()
    for level, lo, hi in [(80, "p10", "p90"), (95, "p025", "p975")]:
        rows["width"] = rows[hi] - rows[lo]
        rows["hit"] = rows.actual.between(rows[lo], rows[hi])
        miss = (rows[lo] - rows.actual).clip(lower=0) + (rows.actual - rows[hi]).clip(lower=0)
        rows["score"] = rows.width + 2 / (1 - level / 100) * miss
        summary[f"coverage_{level}"] = grouped.hit.mean()
        for metric in ["width", "score"]:
            summary[f"{metric}_{level}"] = grouped[metric].sum() / grouped.actual.sum()
    return summary


if __name__ == "__main__":
    old, new = [pd.read_csv(path, index_col="transaction_date", parse_dates=True).sales
                for path in (OUT / "history.csv", REFRESH / "daily_sales.csv")]
    np.testing.assert_allclose(old.loc["2022"], new.loc["2022-01"], atol=.01, rtol=0)
    sales = pd.concat([old.loc[:"2021"], new])
    assert sales.index.equals(pd.date_range("2018-01-01", "2026-12-14")) and (sales > 0).all()
    runs = [frame for days, horizons in [(1, [28, 91, 180, 365]), (7, [4, 12, 26, 52])]
            for h in horizons for frame in evaluate(sales, h, days)]
    results = pd.concat(runs, ignore_index=True)
    results[results.ds.notna()].drop(columns="actual").to_csv(OUT / "candidate_intervals.csv", index=False)
    scored = results[results.actual.notna()].copy()
    summarize(scored).to_csv(OUT / "summary.csv")
    summarize(scored[scored.cutoff.dt.year == 2026].copy()).to_csv(OUT / "origins_2026.csv")
