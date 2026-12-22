"""Rolling prediction of cumulative sales error relative to the calendar forecast."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from run_calendar_backtest import DAY, calendar_forecast, roll
from study_data import REFRESH, load_history, load_signals, study_parser, write_study_manifest

OUT = Path("outputs_bias_backtest_20261217")


def features(data, cutoff):
    history = data.loc[:cutoff]
    reference = calendar_forecast(history.sales.iloc[:-84], 84, 1).calendar
    result = {}
    for n in (28, 56, 84):
        current = history.tail(n).sum()
        previous = history.iloc[:-364].tail(n).sum()
        growth = current / previous - 1
        result[f"sales_{n}"] = current.sales / reference.tail(n).sum() - 1
        result[f"units_{n}"] = growth.units
        result[f"orders_{n}"] = growth.orders
        result[f"value_{n}"] = (current.sales / current.units) / (previous.sales / previous.units) - 1
        result[f"channel_{n}"] = growth.Store - growth.Online
    return result


def corrections(x, y, horizon):
    """Fit expanding ridge models with a zero correction at zero growth."""
    groups = {name: list(x.filter(regex=f"^{name}_")) for name in x.columns.str.split("_").str[0].unique()}
    groups["all_signals"] = list(x)
    rows = []
    for cutoff in x.index:
        train = y.index[y.index + horizon * DAY <= cutoff]
        if len(train) < 8:
            continue
        row = dict(cutoff=cutoff, windows=len(train), last_end=train[-1] + horizon * DAY,
                   calendar=0., half_sales84=.5 * x.at[cutoff, "sales_84"])
        for name, columns in groups.items():
            # Fractional growth inputs, fixed penalty equivalent to 10% RMS growth.
            model = Ridge(alpha=len(train) * .1 ** 2, fit_intercept=False)
            model.fit(x.loc[train, columns], y.loc[train])
            row[name] = model.predict(x.loc[[cutoff], columns])[0]
        rows.append(row)
    columns = ["cutoff", "windows", "last_end", "calendar", "half_sales84", *groups]
    return pd.DataFrame(rows, columns=columns).set_index("cutoff")


def conditional_rules(short, mid, long, horizon):
    """Apply standalone and combined rules to half the trailing 84-day sales gap."""
    half = .5 * long
    magnitude = half if abs(long) >= .05 else 0.
    weights = np.exp2(-np.arange(horizon) / 84)
    agrees = min(short, mid, long) > 0 or max(short, mid, long) < 0
    return dict(persistence=half if agrees else 0.,
                magnitude=magnitude, decay=half * weights,
                magnitude_decay=magnitude * weights)


def backtest(data, h, refresh_dir=REFRESH):
    grid = roll(data.sales, h, 1, refresh_dir)
    grid = grid[grid.cutoff >= data.index[447]]
    totals = grid.groupby("cutoff")[["actual", "calendar"]].sum()
    target = totals.actual / totals.calendar - 1
    dates = target.index.append(data.index[-1:])
    x = pd.DataFrame([features(data, date) for date in dates], index=dates)
    estimates = corrections(x, target, h)
    assert (estimates.last_end <= estimates.index).all()
    points = grid.groupby("cutoff").calendar.apply(np.array).to_dict()
    points[dates[-1]] = calendar_forecast(data.sales, h, 1).calendar.to_numpy()
    actual = grid.groupby("cutoff").actual.apply(np.array).to_dict()
    rows = []
    for cutoff, row in estimates.iterrows():
        adjustments = row.drop(["windows", "last_end"]).to_dict()
        signals = x.loc[cutoff]
        adjustments.update(conditional_rules(signals.sales_28, signals.sales_56, signals.sales_84, h))
        for model, adjustment in adjustments.items():
            prediction = points[cutoff] * (1 + adjustment)
            if np.ndim(adjustment):
                adjustment = np.average(adjustment, weights=points[cutoff])
            result = dict(horizon=h, cutoff=cutoff, end=cutoff + h * DAY, windows=row.windows,
                          last_end=row.last_end, model=model, adjustment=adjustment, forecast=prediction.sum())
            if cutoff in actual:
                observed = actual[cutoff]
                result.update(actual=observed.sum(), daily_abs=np.abs(prediction - observed).sum(),
                              required=target.at[cutoff])
            rows.append(result)
    return pd.DataFrame(rows)


def extended(sales, h, refresh_dir=REFRESH):
    """Score the fixed rules since 2018, without waiting for eight training windows."""
    rows = []
    for cutoff, grid in roll(sales, h, 1, refresh_dir).groupby("cutoff"):
        history = sales.loc[:cutoff]
        if len(history) < 448:  # The 84-day replay needs its own prior-year lags.
            continue
        reference = calendar_forecast(history.iloc[:-84], 84, 1).calendar
        gaps = [history.tail(n).sum() / reference.tail(n).sum() - 1 for n in (28, 56, 84)]
        rules = dict(calendar=0., half_sales84=.5 * gaps[-1], **conditional_rules(*gaps, h))
        actual, calendar = grid.actual.sum(), grid.calendar.sum()
        for model, adjustment in rules.items():
            prediction = grid.calendar * (1 + adjustment)
            if np.ndim(adjustment):
                adjustment = np.average(adjustment, weights=grid.calendar)
            rows.append(dict(horizon=h, cutoff=cutoff, end=grid.ds.max(), model=model, adjustment=adjustment,
                             forecast=prediction.sum(), actual=actual, required=actual / calendar - 1,
                             daily_abs=(prediction - grid.actual).abs().sum()))
    result = pd.DataFrame(rows)
    # Keep the forecasts and their prior-year feature windows outside the pandemic.
    return result.assign(clean=(result.end < "2020-01-01") | (result.cutoff >= "2023-05-01"))


def summarize(rows):
    rows = rows.copy()
    rows["error"] = rows.forecast - rows.actual
    rows["absolute"] = rows.error.abs()
    rows["active"] = rows.adjustment.ne(0)
    rows["win"] = rows.absolute < (rows.actual - rows.actual / (1 + rows.required)).abs() - .01
    groups = rows.groupby(["horizon", "model"])
    summary = groups.agg(origins=("cutoff", "size"), active=("active", "sum"), wins=("win", "sum"),
                         first=("cutoff", "min"), last=("cutoff", "max"))
    for name, column in [("total_wape", "absolute"), ("bias", "error"), ("daily_wape", "daily_abs")]:
        summary[name] = groups[column].sum() / groups.actual.sum()
    return summary


def main(argv=None):
    args = study_parser(__doc__, OUT).parse_args(argv)
    data, out = load_signals(args.refresh_dir, args.end), args.output_dir
    sales = load_history(args.refresh_dir, args.history_csv, args.end)
    out.mkdir(parents=True, exist_ok=True)
    horizons = (28, 91, 180, 365)
    results = pd.concat([backtest(data, h, args.refresh_dir) for h in horizons], ignore_index=True)
    assert results.forecast.gt(0).all()
    scored = results[results.actual.notna()]
    scored.to_csv(out / "folds.csv", index=False)
    results[results.actual.isna()].drop(columns=["actual", "daily_abs", "required"]).to_csv(
        out / "candidate_totals.csv", index=False)
    summarize(scored).to_csv(out / "summary.csv")
    summarize(scored[scored.cutoff.dt.year >= 2025]).to_csv(out / "origins_2025_2026.csv")
    yearly = {year: summarize(group) for year, group in scored.groupby(scored.cutoff.dt.year)}
    pd.concat(yearly, names=["issue_year"]).to_csv(out / "by_year.csv")
    summarize(scored[scored.cutoff.dt.year == 2026]).to_csv(out / "origins_2026.csv")

    longer = pd.concat([extended(sales, h, args.refresh_dir) for h in horizons], ignore_index=True)
    shared = scored.merge(longer, on=["horizon", "cutoff", "model"], validate="one_to_one")
    assert len(shared) == scored.model.isin(longer.model).sum()
    np.testing.assert_allclose(shared.forecast_x, shared.forecast_y, atol=.01, rtol=0)
    longer.to_csv(out / "extended_folds.csv", index=False)
    summarize(longer).to_csv(out / "extended.csv")
    summarize(longer[longer.clean]).to_csv(out / "extended_clean.csv")
    write_study_manifest(out, "run_bias_backtest.py", args, sales.index[-1], horizons, scored.model.unique(),
                         extra_inputs=(args.refresh_dir / "market_channel_sales.csv",))


if __name__ == "__main__":
    main()
