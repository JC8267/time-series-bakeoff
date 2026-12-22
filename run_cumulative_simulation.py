"""Compare calendar-aware terminal sales bands using complete historical paths."""

from pathlib import Path

import numpy as np
import pandas as pd

from run_calendar_backtest import DAY, calendar_forecast, roll
from run_calendar_intervals import OUT as CALENDAR
from run_interval_study import error_scale, matches_snapshot, summarize
from study_data import load_history, study_parser, write_study_manifest

OUT = Path("outputs_cumulative_simulation_20261217")
DRAWS = 10_000


def block_totals(paths, block, rng):
    """Sample moving blocks with replacement, never crossing a path boundary."""
    prefix = np.pad(paths.cumsum(axis=1), ((0, 0), (1, 0)))
    full, tail = divmod(paths.shape[1], block)
    pool = (prefix[:, block:] - prefix[:, :-block]).ravel()
    totals = rng.choice(pool, size=(DRAWS, full)).sum(axis=1)
    if tail:
        totals += rng.choice((prefix[:, tail:] - prefix[:, :-tail]).ravel(), size=DRAWS)
    return totals


def simulate(point, forecasts, actual, scale):
    # Each day's contribution to its path's signed relative total error.
    totals = forecasts.sum(axis=1, keepdims=True)
    paths = (actual - forecasts) / totals
    total = point.sum()
    result = {}

    def add(name, errors):
        signed = np.quantile(errors, [.025, .10, .90, .975])
        q80, q95 = np.quantile(np.abs(errors), [.80, .95])
        centered = np.array([-q95, -q80, q80, q95])
        result[name + "_signed"] = np.maximum(0, total * (1 + scale * signed))
        key = "calendar_adaptive" if name == "path" else name + "_centered"
        result[key] = np.maximum(0, total * (1 + scale * centered))

    bias = paths.sum(axis=1)
    add("path", bias)
    # Remove the proportional level error before resampling short-term variation.
    residuals = paths - bias[:, None] * forecasts / totals
    rng = np.random.default_rng(20261217)
    levels = rng.choice(bias, size=DRAWS)
    noise = block_totals(residuals, 7, rng)
    # Moving blocks underweight the edges, so remove any induced mean shift.
    add("two_component", levels + (noise - noise.mean()))
    for block in (7, 28, 84):
        if block < len(point):
            add(f"block{block}", block_totals(paths, block, np.random.default_rng(20261217 + block)))
    return result


def backtest(sales, grid, h):
    grid = grid.sort_values(["cutoff", "ds"])
    origins = pd.DatetimeIndex(grid.cutoff.unique())
    forecasts = grid.calendar.to_numpy().reshape(-1, h)
    actual = grid.actual.to_numpy().reshape(-1, h)
    ends = origins + h * DAY
    for i, cutoff in enumerate([*origins, sales.index[-1]]):
        prior = np.flatnonzero(ends <= cutoff)[-8:]
        if len(prior) < 4:
            continue
        f, a = forecasts[prior], actual[prior]
        recent = calendar_forecast(sales.loc[:cutoff - 84 * DAY], 84, 1).calendar
        scale = error_scale(recent.to_numpy(), sales.loc[recent.index].to_numpy(), f, a)
        live = i == len(origins)
        point = calendar_forecast(sales, h, 1).calendar.to_numpy() if live else forecasts[i]
        for method, bounds in simulate(point, f, a, scale).items():
            yield dict(horizon=f"{h}d", target="total", method=method, cutoff=cutoff,
                       ds=cutoff + h * DAY, windows=len(prior), first_origin=origins[prior[0]],
                       last_end=ends[prior[-1]], scale=scale, forecast=point.sum(),
                       actual=np.nan if live else actual[i].sum(),
                       p025=bounds[0], p10=bounds[1], p90=bounds[2], p975=bounds[3])


def main(argv=None):
    parser = study_parser(__doc__, OUT)
    parser.add_argument("--calendar-intervals-dir", type=Path, default=CALENDAR,
                        help="Folder with the calendar interval summaries to reproduce.")
    args = parser.parse_args(argv)
    sales, out = load_history(args.refresh_dir, args.history_csv, args.end), args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    snapshot = matches_snapshot(sales, args.refresh_dir)
    grids = {h: roll(sales, h, 1, args.refresh_dir) for h in (28, 91, 180, 365)}
    for study in ("matched", "extended"):
        rows = pd.DataFrame(row for h, grid in grids.items()
                            for row in backtest(sales, grid[grid.frozen] if study == "matched" else grid, h))
        assert (rows.last_end <= rows.cutoff).all()
        bounds = rows[["p025", "p10", "p90", "p975"]].to_numpy()
        assert np.isfinite(bounds).all() and (np.diff(bounds, axis=1) >= 0).all()
        scored = rows[rows.actual.notna()].copy()
        summary = summarize(scored.copy())
        if snapshot:
            saved = pd.read_csv(args.calendar_intervals_dir / f"{study}.csv", index_col=[0, 1, 2])
            ref = saved.loc[pd.IndexSlice["total", :, "calendar_adaptive"], :]
            np.testing.assert_allclose(summary.loc[ref.index], ref, rtol=0, atol=1e-10)
        summary.to_csv(out / f"{study}.csv")
        scored.to_csv(out / f"{study}_rows.csv", index=False)
        if study == "matched":
            rows[rows.actual.isna()].drop(columns="actual").to_csv(out / "candidate_totals.csv", index=False)
            summarize(scored[scored.cutoff.dt.year == 2026].copy()).to_csv(out / "origins_2026.csv")
        else:
            # Keep lag sources and fixed-holiday neighbors outside the pandemic as well.
            clean = (scored.ds < "2020-01-01") | (scored.first_origin >= "2023-01-31")
            summarize(scored[clean].copy()).to_csv(out / "clean.csv")
    write_study_manifest(out, "run_cumulative_simulation.py", args, sales.index[-1],
                         scored.horizon.unique(), scored.method.unique())


if __name__ == "__main__":
    main()
