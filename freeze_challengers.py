"""Freeze the challenger forecasts for one sales cutoff before their actuals arrive.

Writes every forecast to one file in the production layout, which
run_forecast_monitor.py scores, and a tracked registration holding the rules and
the file's hash. Neither file is ever overwritten. Each set of challengers has its
own file and registration, so adding a set leaves the earlier ones untouched.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from run_calendar_backtest import DAY, calendar_forecast, roll
from run_calendar_intervals import intervals
from run_holiday_backtest import COMPONENTS, candidate_paths, load_components
from run_interval_study import bands
from run_nested_bias import SETTINGS, paths
from run_production_forecast import seasonal_segment
from study_data import code_version, file_sha256, load_history, study_parser

HORIZONS = (28, 91, 180, 365)
AVERAGE_HORIZONS = (28, 91, 180)
WINDOWS = 8
COLUMNS = ["run_id", "unique_id", "ds", "forecast_origin", "grain", "horizon", "horizon_step", "model_name", "forecast",
           "p025", "p10", "p50", "p90", "p975", "interval_method", "seasonal_segment", "training_cutoff", "target"]
CALENDAR_RULE = ("Seasonal naive lag 364 with Easter, Memorial Day, Labor Day and Thanksgiving weeks aligned, and July 4, "
                 "Christmas and New Year's Day effects moved to their date. See run_calendar_backtest.py.")
REVIEW = {
    "primary_horizon": "28 days. Longer horizons are descriptive because their windows overlap across cutoffs.",
    "review_after": "Six non-overlapping 28-day windows from successive freezes.",
    "promote_if": "Pooled loss is lower, at least four of the six windows improve, and leaving out the best window does not reverse the result.",
    "until_then": "Production point forecasts stay unchanged. No rule or weight is tuned on these windows.",
}
HOLIDAY_BLENDS = ("calendar", "holidays", "holidays_recent25", "holidays_timesfm25", "holidays_recent25_timesfm25")
HOLIDAY_MODELS = {
    28: (*HOLIDAY_BLENDS, "holidays_neuralprophet25"),
    91: (*HOLIDAY_BLENDS, "holidays_neuralprophet25"),
    180: HOLIDAY_BLENDS,
    365: ("calendar", "holidays"),
}
SETS = {
    "calendar": dict(
        prefix="challengers",
        rules={
            "calendar": CALENDAR_RULE,
            "calendar_magnitude": "Calendar path times 1 + half the trailing 84-day sales gap, only when the gap is at least 5%.",
            "calendar_grid_average": "Mean of the 96 corrected calendar paths in run_nested_bias.py, with no selection.",
        },
        decision_rule={
            "comparison": "Each challenger against final_{h}d_seasonal_naive_production on the same dates.",
            "primary_metric": {"calendar": "daily WAPE", "calendar_magnitude": "absolute error of the total",
                               "calendar_grid_average": "absolute error of the total"},
            **REVIEW,
        },
        known_limits="The averaged correction was picked after its backtest was seen. The magnitude rule's backtest gain came mostly from 2024.",
    ),
    "holidays": dict(
        prefix="challengers_holidays",
        rules={
            "calendar": CALENDAR_RULE + " Included as the reference for the added rules.",
            "holidays": "Calendar path with Veterans Day, Juneteenth, December 22 to January 2, July 3 and July 5 effects moved to their "
                        "date, and the Mondays of Martin Luther King Jr. Day, Presidents' Day and Columbus Day aligned. See run_holiday_backtest.py.",
            "holidays_recent25": "75% holiday path and 25% weekday averages of the last 56 days without holidays, moved by last year's seasonal change.",
            "holidays_timesfm25": "75% holiday path and 25% TimesFM 2.5.",
            "holidays_recent25_timesfm25": "75% of holidays_recent25 and 25% TimesFM 2.5.",
            "holidays_neuralprophet25": "75% holiday path and 25% NeuralProphet trend.",
            "blends": "Holiday dates keep the holiday path in every blend.",
        },
        decision_rule={
            "comparison": "Each challenger against final_{h}d_seasonal_naive_production, and against challenger_{h}d_calendar, on the same dates.",
            "primary_metric": "daily WAPE",
            "primary_candidate": "challenger_28d_holidays_recent25_timesfm25. The others show which part of it helps and are not "
                                 "promoted on being the best of several.",
            **REVIEW,
        },
        known_limits="The dates, the 56-day window, the 25% weight and the holiday protection were chosen after seeing errors through "
                     "December 14, 2026. January 2 keeps the January 3 effect from last year as well as its own, so it may be too high. "
                     "Moving that effect too was slightly worse in the backtest. The NeuralProphet forecast is one draw: refitting a saved "
                     "forecast with the same recipe and a different random start moved it by up to 25% on a day.",
    ),
}


def sales_gap(sales: pd.Series) -> float:
    """Last 84 days of sales against the calendar forecast issued just before them."""
    return sales.tail(84).sum() / calendar_forecast(sales.iloc[:-84], 84, 1).calendar.sum() - 1


def challenger_paths(point: np.ndarray, gap: float, horizon: int) -> dict[str, np.ndarray]:
    result = {"calendar": point}
    corrected = paths(point, gap)
    if horizon == 28:
        result["calendar_magnitude"] = corrected[SETTINGS.index((.05, .5, np.inf))]
    if horizon in AVERAGE_HORIZONS:
        result["calendar_grid_average"] = corrected.mean(axis=0)
    return result


def total_band(point: np.ndarray, grid: pd.DataFrame, column: str, origin: pd.Timestamp) -> np.ndarray:
    """80% band for the total, using the same rule as production's centered mode."""
    done = grid[grid.cutoff + len(point) * DAY <= origin]
    sums = done.groupby("cutoff")[[column, "actual"]].sum().tail(WINDOWS)
    return bands(point.sum(keepdims=True), sums[[column]].to_numpy(), sums[["actual"]].to_numpy(), 28)[1:3, 0]


def holiday_paths(sales: pd.Series, forecasts: pd.DataFrame, components: dict) -> dict[str, np.ndarray]:
    horizon = len(forecasts)
    available = candidate_paths(sales, horizon, components, forecasts)
    missing = [name for name in HOLIDAY_MODELS[horizon] if name not in available]
    if missing:
        raise SystemExit(f"No {horizon}-day model forecast from {sales.index[-1].date()} for {', '.join(missing)}.")
    return {name: available[name].to_numpy() for name in HOLIDAY_MODELS[horizon]}


def build(sales: pd.Series, production: pd.DataFrame, refresh_dir: Path, run_id: str, components: dict | None = None) -> pd.DataFrame:
    """Production and challenger rows. Passing model components selects the holiday set."""
    origin, gap, frames = sales.index[-1], sales_gap(sales), []
    for h in HORIZONS:
        name = f"final_{h}d_seasonal_naive_production"
        final = production[production.model_name.eq(name)].sort_values("ds")
        dates = pd.date_range(origin + DAY, periods=h)
        forecasts = calendar_forecast(sales, h, 1)
        if not pd.DatetimeIndex(final.ds).equals(dates):
            raise ValueError(f"The production package has no complete {name} path from {dates[0].date()}.")
        np.testing.assert_allclose(final.forecast, forecasts.baseline, atol=.01, rtol=0)
        grid = roll(sales, h, 1, refresh_dir)
        grid = grid[grid.frozen]
        live = pd.concat(intervals(sales, grid, h))
        live = live[live.cutoff.eq(origin) & live.target.eq("step") & live.method.eq("calendar_adaptive")].sort_values("ds")
        shared = dict(horizon=h, seasonal_segment=seasonal_segment(pd.Series(dates)))
        steps = dict(shared, ds=dates, horizon_step=np.arange(1, h + 1), target="step")
        total = dict(horizon=h, ds=dates[-1:], horizon_step=h, seasonal_segment="total", target="total")

        def add(model, path, step_bands=None, step_method="none", column=None):
            step = pd.DataFrame(dict(steps, model_name=model, forecast=path, p50=path, interval_method=step_method))
            if step_bands is not None:
                step[["p025", "p10", "p90", "p975"]] = step_bands
            whole = pd.DataFrame(dict(total, model_name=model, forecast=path.sum(), p50=path.sum(), interval_method="none"))
            if column:
                whole[["p10", "p90"]] = total_band(path, grid, column, origin)
                whole["interval_method"] = f"centered_absolute_relative_recent_{WINDOWS}"
            frames.extend([step, whole])

        columns = ["p025", "p10", "p90", "p975"]
        add(name, final.forecast.to_numpy(), final[columns].to_numpy(), final.interval_method.iloc[0], "baseline")
        challengers = (challenger_paths(forecasts.calendar.to_numpy(), gap, h) if components is None
                       else holiday_paths(sales, forecasts, components))
        for model, path in challengers.items():
            banded = model == "calendar"
            add(f"challenger_{h}d_{model}", path, live[columns].to_numpy() if banded else None,
                "calendar_adaptive" if banded else "none", "calendar" if banded else None)
    rows = pd.concat(frames, ignore_index=True)
    rows = rows.assign(run_id=run_id, unique_id="total_sales", grain="daily", forecast_origin=origin, training_cutoff=origin)
    return rows.reindex(columns=COLUMNS)


def main() -> None:
    parser = study_parser(__doc__.splitlines()[0], "")
    parser.set_defaults(output_dir=None)
    parser.add_argument("--production-dir", type=Path, help="Production package for the same cutoff. Defaults to the refresh folder's package.")
    parser.add_argument("--registration-dir", type=Path, default=Path("registrations"))
    parser.add_argument("--set", choices=list(SETS), default="calendar", help="Which registered rules to freeze.")
    parser.add_argument("--components-dir", type=Path, default=COMPONENTS, help="Model forecasts used by the holiday set.")
    args = parser.parse_args()

    sales = load_history(args.refresh_dir, args.history_csv, args.end)
    origin = sales.index[-1]
    chosen = SETS[args.set]
    run_id = f"{chosen['prefix']}_{origin:%Y%m%d}"
    output_dir = args.output_dir or Path(f"outputs_{run_id}")
    forecast_csv, registration = output_dir / "challenger_forecasts.csv", args.registration_dir / f"{run_id}.json"
    for path in (forecast_csv, registration):
        if path.exists():
            raise SystemExit(f"{path} already exists. A frozen forecast is never rewritten.")

    production_dir = args.production_dir or args.refresh_dir / "outputs_production_forecast"
    package = json.loads((production_dir / "manifest.json").read_text(encoding="utf-8"))
    sales_hash = file_sha256(args.refresh_dir / "daily_sales.csv")
    if package["training_cutoff"] != str(origin.date()) or package["sales_sha256"] != sales_hash:
        raise SystemExit("The production package was built from a different cutoff or sales file.")
    production = pd.read_csv(production_dir / "production_forecast.csv", parse_dates=["ds"])
    holidays = args.set == "holidays"
    components = load_components(args.components_dir, args.refresh_dir / "daily_sales.csv") if holidays else None
    rows = build(sales, production, args.refresh_dir, run_id, components)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(forecast_csv, index=False)

    totals = rows[rows.target.eq("total")].set_index("model_name")
    now = datetime.now(timezone.utc)
    # The monitor sizes its bias alarm from the same validation grids production used.
    grids = {h: dict(source, grid=(args.refresh_dir / source["grid"].replace("\\", "/")).as_posix())
             for h, source in package["interval_sources"].items()}
    (output_dir / "manifest.json").write_text(json.dumps(dict(
        run_id=run_id, created_at=now.isoformat(), training_cutoff=str(origin.date()), sales_sha256=sales_hash, grain="daily",
        horizons=list(HORIZONS), models=sorted(totals.index), interval_sources=grids, registration=registration.as_posix()),
        indent=2), encoding="utf-8")
    record = {
        "run_id": run_id,
        "registered_at": now.isoformat(),
        "status": "frozen_before_scoring",
        "origin": str(origin.date()),
        "timing": f"Sales through {origin.date()} were available. {max(0, (now.date() - origin.date()).days - 1)} later days had passed "
                  "at registration, but their sales were not in the data.",
        "sales_sha256": sales_hash,
        "history_sha256": file_sha256(args.history_csv),
        "production_run_id": package["run_id"],
        "code": code_version(),
        "forecast_file": {"name": forecast_csv.name, "sha256": file_sha256(forecast_csv), "rows": len(rows)},
        "trailing_84_day_gap_pct": round(100 * sales_gap(sales), 2),
        "models": {name: {"horizon_days": int(row.horizon), "matures": str(row.ds.date()),
                          "total_vs_production_pct": round(100 * (row.forecast / totals.forecast[f"final_{row.horizon}d_seasonal_naive_production"] - 1), 2)}
                   for name, row in totals.iterrows()},
        "rules": chosen["rules"],
        "decision_rule": chosen["decision_rule"],
        "known_limits": chosen["known_limits"],
    }
    if holidays:
        record["component_sha256"] = {path.name: file_sha256(path) for path in sorted(args.components_dir.glob("*.csv"))}
    args.registration_dir.mkdir(parents=True, exist_ok=True)
    registration.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Froze {len(totals)} models from {origin.date()} in {forecast_csv}")
    print(f"Registration: {registration}")


if __name__ == "__main__":
    main()
