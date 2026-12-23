"""Extended holiday dates, a small recent-sales blend and model blends on the calendar forecast."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from run_bakeoff import gregorian_easter, labor_day, memorial_day, thanksgiving_date
from run_calendar_backtest import DAY, calendar_forecast, roll
from study_data import file_sha256, load_history, study_parser, write_study_manifest

OUT = Path("outputs_holiday_backtest_20261222")
COMPONENTS = Path("outputs_blend_components_20261214")
HORIZONS = (28, 91, 180, 365)
RECENT_HORIZONS = (28, 91, 180)
RECENT_DAYS = 56
WEIGHT = .25  # Shared by the recent-sales path and both models, and never tuned.
# Fixed dates the calendar rule leaves on last year's weekday, with the days to their normal neighbors.
EFFECTS = {(1, 2): 14, (6, 19): 7, (7, 3): 14, (7, 5): 14, (11, 11): 7,
           **{(12, day): 14 for day in (22, 23, 24, 26, 27, 28, 29, 30, 31)}}
MONDAYS = ((1, 3), (2, 3), (10, 2))  # Martin Luther King Jr. Day, Presidents' Day and Columbus Day.


def nth_monday(year, month, n):
    first = pd.Timestamp(year, month, 1)
    return first + ((7 - first.dayofweek) % 7 + 7 * (n - 1)) * DAY


def holiday_forecast(history, horizon, calendar=None):
    """Move more holiday effects to this year's date, using only sales through the origin."""
    if calendar is None:
        calendar = calendar_forecast(history, horizon, 1).calendar
    path = calendar.copy()
    years = range(path.index[0].year, path.index[-1].year + 2)  # January 2 can project into December.
    for year in years:
        for month, n in MONDAYS:
            projected, target = nth_monday(year - 1, month, n) + 364 * DAY, nth_monday(year, month, n)
            if projected == target:
                continue
            for day, other in ((projected, target), (target, projected)):
                if day in path.index and other - 364 * DAY in history.index:
                    path[day] = history[other - 364 * DAY]
    for year in years:
        for (month, day), gap in EFFECTS.items():
            source, target = pd.Timestamp(year - 1, month, day), pd.Timestamp(year, month, day)
            projected, neighbors = source + 364 * DAY, [source - gap * DAY, source + gap * DAY]
            if projected == target or not all(date in history.index for date in (source, *neighbors)):
                continue
            # Another holiday is not a normal day, such as Juneteenth two weeks before July 3.
            normal = pd.DatetimeIndex(neighbors)
            lift = history[source] - history[normal[~special_days(normal)]].mean()
            for date, sign in ((projected, -1), (target, 1)):
                if date in path.index:
                    path[date] += sign * lift
    return path.clip(lower=0)


def recent_forecast(history, dates):
    """Weekday averages of the last eight weeks without holidays, moved by last year's seasonal change."""
    def weekday_means(days):
        days = days[~special_days(days.index)]
        return days.groupby(days.index.dayofweek).mean()

    recent = history.tail(RECENT_DAYS)
    # Averaging by weekday first keeps the two years comparable when holidays remove different weekdays.
    last_year = weekday_means(history.loc[recent.index - 364 * DAY]).mean()
    season = history.rolling(28, center=True, min_periods=14).mean().reindex(dates - 364 * DAY).to_numpy()
    return pd.Series(weekday_means(recent).reindex(dates.dayofweek).to_numpy() * season / last_year, index=dates)


def special_days(dates):
    """Dates whose sales follow a holiday rather than their weekday."""
    fixed = {*EFFECTS, (1, 1), (7, 4), (12, 25)}
    moving = set()
    for year in dates.year.unique():
        moving |= {gregorian_easter(year), memorial_day(year), labor_day(year), thanksgiving_date(year), thanksgiving_date(year) + DAY}
        moving |= {nth_monday(year, month, n) for month, n in MONDAYS}
    return np.array([(date.month, date.day) in fixed or date in moving for date in dates])


def blend(path, other, protect=True):
    """Mix in 25% of another path. Holidays keep the holiday path when protected."""
    mixed = (1 - WEIGHT) * path + WEIGHT * other
    return mixed.where(~special_days(path.index), path) if protect else mixed


def load_components(folder, sales_csv=None):
    """Saved model forecasts as {model: {(horizon, cutoff): path}}."""
    result = {}
    for model in ("timesfm_2_5", "neuralprophet_trend"):
        file = Path(folder) / f"{model}.csv"
        if file.exists():
            manifest = file.with_name(f"{model}_manifest.json")
            if manifest.exists():
                record = json.loads(manifest.read_text(encoding="utf-8"))
                if record["output"]["sha256"] != file_sha256(file):
                    raise ValueError(f"{file} does not match its manifest.")
                if sales_csv is not None and record["fit_settings"]["sales_sha256"] != file_sha256(sales_csv):
                    raise ValueError(f"{file} was fitted on a different sales snapshot.")
            rows = pd.read_csv(file, parse_dates=["cutoff", "ds"])
            result[model.split("_")[0]] = {key: group.set_index("ds").forecast.sort_index()
                                           for key, group in rows.groupby(["horizon", "cutoff"])}
    return result


def candidate_paths(history, horizon, components, forecasts=None):
    """Every path scored here, issued from the last day of history."""
    if forecasts is None:
        forecasts = calendar_forecast(history, horizon, 1)
    holidays = holiday_forecast(history, horizon, forecasts.calendar)
    result = {"baseline": forecasts.baseline, "calendar": forecasts.calendar, "holidays": holidays}
    if horizon in RECENT_HORIZONS:
        recent = recent_forecast(history, holidays.index)
        result["holidays_recent25"] = blend(holidays, recent)
        result["holidays_recent25_unprotected"] = blend(holidays, recent, protect=False)
    for name, saved in components.items():
        model = saved.get((horizon, history.index[-1]))
        if model is None:
            continue
        if not model.index.equals(holidays.index) or not np.isfinite(model).all():
            raise ValueError(f"{name} does not cover the {horizon}-day window from {history.index[-1].date()}.")
        for base in ("baseline", "calendar"):
            result[f"{base}_{name}25"] = blend(result[base], model, protect=False)
        result[f"holidays_{name}25"] = blend(holidays, model)
        result[f"holidays_{name}25_unprotected"] = blend(holidays, model, protect=False)
        if "holidays_recent25" in result:
            result[f"holidays_recent25_{name}25"] = blend(result["holidays_recent25"], model)
    return result


def score_horizon(horizon, sales, components, refresh_dir):
    """Score origins clear of the pandemic, as run_bias_backtest.py does, once eight recent weeks have a prior year."""
    grid = roll(sales, horizon, 1, refresh_dir)
    grid = grid[(grid.cutoff >= sales.index[363 + RECENT_DAYS])
                & ((grid.cutoff + horizon * DAY < "2020-01-01") | (grid.cutoff >= "2023-05-01"))]
    rows = []
    for cutoff, window in grid.groupby("cutoff"):
        window = window.set_index("ds")
        special = special_days(window.index)
        for model, path in candidate_paths(sales.loc[:cutoff], horizon, components, window).items():
            error = (path - window.actual).abs()
            rows.append(dict(horizon=horizon, cutoff=cutoff, end=window.index[-1], model=model, forecast=path.sum(),
                             actual=window.actual.sum(), daily_abs=error.sum(), total_abs=abs(path.sum() - window.actual.sum()),
                             special_abs=error[special].sum(), special_actual=window.actual[special].sum()))
    return pd.DataFrame(rows)


def summarize(folds, sample):
    totals = folds.groupby(["horizon", "model"]).agg(origins=("cutoff", "size"), actual=("actual", "sum"),
                                                     daily=("daily_abs", "sum"), total=("total_abs", "sum"))
    return pd.DataFrame(dict(sample=sample, origins=totals.origins, daily_wape=totals.daily / totals.actual,
                             total_error=totals.total / totals.actual)).reset_index()


def shared_origins(folds):
    """Only compare models where every model for that horizon was scored."""
    present = folds.groupby(["horizon", "cutoff"]).model.transform("nunique")
    expected = folds.groupby("horizon").model.transform("nunique")
    return folds[present.eq(expected)]


def main(argv=None):
    parser = study_parser(__doc__, OUT)
    parser.add_argument("--components-dir", type=Path, default=COMPONENTS, help="Forecasts from run_blend_components.py.")
    args = parser.parse_args(argv)
    sales = load_history(args.refresh_dir, args.history_csv, args.end)
    components = load_components(args.components_dir, args.refresh_dir / "daily_sales.csv")
    with ProcessPoolExecutor(len(HORIZONS)) as pool:
        parts = pool.map(partial(score_horizon, sales=sales, components=components, refresh_dir=args.refresh_dir), HORIZONS)
        folds = pd.concat(parts, ignore_index=True)
    without_2024 = folds[(folds.end < "2024-01-01") | (folds.cutoff >= "2024-12-31")]
    # Model blends start in May 2023, so compare every path on the origins that have all of them.
    samples = {"clean": folds, "without_2024": without_2024, "issued_2025_2026": folds[folds.cutoff >= "2025-01-01"],
               "before_2024": folds[folds.end < "2024-01-01"], "model_origins_without_2024": shared_origins(without_2024)}
    summary = pd.concat([summarize(part, name) for name, part in samples.items()], ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.output_dir / "folds.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    write_study_manifest(args.output_dir, "run_holiday_backtest.py", args, sales.index[-1], HORIZONS, folds.model.unique(),
                         extra_inputs=tuple(sorted(args.components_dir.glob("*.csv"))))
    view = summary.pivot(index=["horizon", "model"], columns="sample", values="daily_wape").reindex(columns=list(samples))
    counts = summary.pivot(index=["horizon", "model"], columns="sample", values="origins").reindex(columns=list(samples))
    print((100 * view).round(2).astype(str).add(" (" + counts.astype("Int64").astype(str) + ")").to_string())


if __name__ == "__main__":
    main()
