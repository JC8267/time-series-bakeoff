"""Expanding inner selection and rolling outer tests for sales-gap corrections."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from run_bias_backtest import OUT, DAY, calendar_forecast, roll, summarize
from run_interval_study import matches_snapshot
from study_data import load_history, study_parser, write_study_manifest

# First minimum prefers higher thresholds, then lower strength and faster decay.
SETTINGS = list(product((.10, .075, .05, .025), (.25, .5, .75, 1.), (28, 56, 84, 180, 365, np.inf)))
PARAMS = ["threshold", "strength", "half_life"]


def paths(point, gap):
    threshold, strength, half_life = np.array(SETTINGS).T
    start = np.where(abs(gap) >= threshold, strength * gap, 0.)
    decay = np.exp2(-np.arange(len(point)) / half_life[:, None])
    return point * (1 + start[:, None] * decay)


def select(errors, ends, cutoff):
    # Every candidate has the same WAPE denominator on the completed inner folds.
    completed = errors[ends <= cutoff]
    if len(completed) < 8:
        return None
    return int(completed.sum(axis=0).argmin())


def evaluate(sales, grid, h):
    origins = pd.DatetimeIndex(grid.cutoff.unique())
    ends = origins + h * DAY
    observed = grid.actual.to_numpy().reshape(-1, h)
    points = grid.calendar.to_numpy().reshape(-1, h)
    errors = np.empty((len(origins), len(SETTINGS)))
    tested = []
    choices = []
    rows = []
    for i, cutoff in enumerate([*origins, sales.index[-1]]):
        hist = sales.loc[:cutoff]
        reference = calendar_forecast(hist.iloc[:-84], 84, 1).calendar.sum()
        gap = hist.tail(84).sum() / reference - 1
        live = i == len(origins)
        point = calendar_forecast(hist, h, 1).calendar.to_numpy() if live else points[i]
        forecasts = paths(point, gap)
        choice = select(errors, ends, cutoff)
        if not live:
            actual = observed[i].sum()
            errors[i] = np.abs(forecasts.sum(axis=1) - actual)
        if choice is None:
            continue
        completed = ends <= cutoff
        choices.append(dict(cutoff=cutoff, live=live, inner=completed.sum(), last_end=ends[completed].max(),
                            gap=gap, adjustment=forecasts[choice].sum() / point.sum() - 1,
                            **dict(zip(PARAMS, SETTINGS[choice]))))
        if live:
            break
        tested.append(i)
        # Averaging the changes keeps the forecast exactly equal to calendar when no setting is active.
        average = point + (forecasts - point).mean(axis=0)
        for name, pred in [("calendar", point), ("magnitude", forecasts[SETTINGS.index((.05, .5, np.inf))]),
                           ("magnitude_decay", forecasts[SETTINGS.index((.05, .5, 84))]),
                           ("nested", forecasts[choice]), ("grid_average", average)]:
            rows.append(dict(horizon=h, cutoff=cutoff, model=name, forecast=pred.sum(), actual=actual,
                             required=actual / point.sum() - 1, adjustment=pred.sum() / point.sum() - 1,
                             daily_abs=np.abs(pred - observed[i]).sum()))
    ranking = pd.DataFrame(SETTINGS, columns=PARAMS)
    ranking["outer_fixed_wape"] = errors[tested].sum(axis=0) / observed[tested].sum()
    ranking["latest_inner_wape"] = errors.sum(axis=0) / observed.sum()
    return pd.DataFrame(rows), pd.DataFrame(choices).assign(horizon=h), ranking.assign(horizon=h)


def main(argv=None):
    parser = study_parser(__doc__, OUT)
    parser.add_argument("--bias-dir", type=Path, default=OUT,
                        help="Folder with the bias study folds.csv to reproduce.")
    args = parser.parse_args(argv)
    sales, out = load_history(args.refresh_dir, args.history_csv, args.end), args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    snapshot = matches_snapshot(sales, args.refresh_dir)
    grids = {h: roll(sales, h, 1, args.refresh_dir) for h in (28, 91, 180, 365)}
    for study in ("matched", "clean", "extended"):
        runs = []
        for h, grid in grids.items():
            eligible = grid.cutoff >= sales.index[447]
            if study == "matched":
                eligible &= grid.cutoff >= pd.Timestamp("2022-01-01") + 447 * DAY
            elif study == "clean":
                eligible &= (grid.cutoff + h * DAY < "2020-01-01") | (grid.cutoff >= "2023-05-01")
            runs.append(evaluate(sales, grid[eligible].sort_values(["cutoff", "ds"]), h))
        folds, choices, ranking = [pd.concat(parts, ignore_index=True) for parts in zip(*runs)]
        assert (choices.last_end <= choices.cutoff).all()
        if study == "matched":
            if snapshot:
                prior = pd.read_csv(args.bias_dir / "folds.csv", parse_dates=["cutoff"])
                keys, fixed = ["horizon", "cutoff", "model"], ["calendar", "magnitude", "magnitude_decay"]
                ref, check = [table[table.model.isin(fixed)].set_index(keys) for table in (prior, folds)]
                assert check.index.sort_values().equals(ref.index.sort_values())
                np.testing.assert_allclose(check.forecast, ref.loc[check.index].forecast, atol=.01, rtol=0)
            summarize(folds[folds.cutoff.dt.year >= 2025]).to_csv(out / "nested_recent.csv")
            yearly = {year: summarize(group) for year, group in folds.groupby(folds.cutoff.dt.year)}
            pd.concat(yearly, names=["year"]).to_csv(out / "nested_yearly.csv")
        summarize(folds).to_csv(out / f"nested_{study}.csv")
        for label, table in [("choices", choices), ("ranking", ranking), ("folds", folds)]:
            table.to_csv(out / f"nested_{study}_{label}.csv", index=False)
    write_study_manifest(out, "run_nested_bias.py", args, sales.index[-1], list(grids), folds.model.unique(),
                         name="nested_manifest.json")


if __name__ == "__main__":
    main()
