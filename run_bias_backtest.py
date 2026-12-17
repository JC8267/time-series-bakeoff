"""Rolling prediction of cumulative sales error relative to the calendar forecast."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from run_calendar_backtest import DAY, REFRESH, calendar_forecast, roll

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
    return pd.DataFrame(rows).set_index("cutoff")


def conditional_rules(short, mid, long, horizon):
    """Apply each rule separately to half the trailing 84-day sales gap."""
    half = .5 * long
    agrees = min(short, mid, long) > 0 or max(short, mid, long) < 0
    return dict(persistence=half if agrees else 0.,
                magnitude=half if abs(long) >= .05 else 0.,
                decay=half * np.exp2(-np.arange(horizon) / 84))


def backtest(data, h):
    grid = roll(data.sales, h, 1)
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
            if model == "decay":
                adjustment = np.average(adjustment, weights=points[cutoff])
            result = dict(horizon=h, cutoff=cutoff, end=cutoff + h * DAY, windows=row.windows,
                          last_end=row.last_end, model=model, adjustment=adjustment, forecast=prediction.sum())
            if cutoff in actual:
                observed = actual[cutoff]
                result.update(actual=observed.sum(), daily_abs=np.abs(prediction - observed).sum(),
                              required=target.at[cutoff])
            rows.append(result)
    return pd.DataFrame(rows)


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


if __name__ == "__main__":
    data = pd.read_csv(REFRESH / "daily_sales.csv", index_col=0, parse_dates=True)
    channels = pd.read_csv(REFRESH / "market_channel_sales.csv", parse_dates=["transaction_date"])
    by_day = channels.groupby(["transaction_date", "sales_channel"]).sales.sum().unstack()
    np.testing.assert_allclose(by_day.sum(axis=1), data.sales, rtol=0, atol=.01)
    data = data.join(by_day[["Store", "Online"]])
    assert data.index.equals(pd.date_range("2022-01-01", "2026-12-14")) and data.notna().all().all()
    OUT.mkdir(exist_ok=True)
    results = pd.concat([backtest(data, h) for h in (28, 91, 180, 365)], ignore_index=True)
    assert results.forecast.gt(0).all()
    scored = results[results.actual.notna()]
    scored.to_csv(OUT / "folds.csv", index=False)
    results[results.actual.isna()].drop(columns=["actual", "daily_abs", "required"]).to_csv(
        OUT / "candidate_totals.csv", index=False)
    summarize(scored).to_csv(OUT / "summary.csv")
    summarize(scored[scored.cutoff.dt.year >= 2025]).to_csv(OUT / "origins_2025_2026.csv")
    yearly = {year: summarize(group) for year, group in scored.groupby(scored.cutoff.dt.year)}
    pd.concat(yearly, names=["issue_year"]).to_csv(OUT / "by_year.csv")
    summarize(scored[scored.cutoff.dt.year == 2026]).to_csv(OUT / "origins_2026.csv")
