import json

import numpy as np
import pandas as pd
import pytest

import freeze_challengers as freeze
import run_forecast_monitor as monitor
from run_calendar_backtest import calendar_forecast
from run_production_forecast import aggregate_interval_row
from study_data import file_sha256

ORIGIN = pd.Timestamp("2024-06-30")


def test_corrections_follow_the_registered_rules():
    point = np.full(28, 100.)
    active = freeze.challenger_paths(point, -.06, 28)
    np.testing.assert_allclose(active["calendar_magnitude"], 97.)
    assert 97. < active["calendar_grid_average"][0] < 100.
    quiet = freeze.challenger_paths(point, .02, 28)
    np.testing.assert_allclose(quiet["calendar_magnitude"], point)
    np.testing.assert_allclose(quiet["calendar_grid_average"], point)
    assert list(freeze.challenger_paths(np.ones(91), -.06, 91)) == ["calendar", "calendar_grid_average"]
    assert list(freeze.challenger_paths(np.ones(365), -.06, 365)) == ["calendar"]


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A 28-day refresh folder with sales, validation grid and production package."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(freeze, "HORIZONS", (28,))
    dates = pd.date_range("2018-01-01", ORIGIN + pd.Timedelta(days=28), name="transaction_date")
    noise = np.random.default_rng(1).normal(0, 3, len(dates))
    sales = pd.Series(100. + 10 * dates.dayofweek + noise, index=dates, name="sales")
    known, refresh = sales.loc[:ORIGIN], tmp_path / "refresh"
    grid_dir, production = refresh / "outputs_multifold_28d_validation", refresh / "outputs_production_forecast"
    grid_dir.mkdir(parents=True)
    production.mkdir()
    known.loc[:"2022-01-31"].to_csv(tmp_path / "history.csv")
    known.loc["2022":].to_csv(refresh / "daily_sales.csv")
    grid = []
    for cutoff in pd.date_range(end=ORIGIN - pd.Timedelta(days=28), periods=12, freq="28D"):
        path = calendar_forecast(known.loc[:cutoff], 28, 1).baseline
        grid.append(pd.DataFrame(dict(cutoff=cutoff, ds=path.index, horizon_step=range(1, 29), forecast=path.to_numpy(),
                                      actual=known.loc[path.index].to_numpy(), model_name="seasonal_naive_lag_364")))
    pd.concat(grid).to_csv(grid_dir / "multifold_grid_predictions.csv", index=False)
    final = calendar_forecast(known, 28, 1).baseline
    pd.DataFrame(dict(ds=final.index, model_name="final_28d_seasonal_naive_production", forecast=final.to_numpy(),
                      p025=1., p10=2., p90=998., p975=999., interval_method="test")).to_csv(production / "production_forecast.csv", index=False)
    (production / "manifest.json").write_text(json.dumps(dict(
        run_id="prod", training_cutoff=str(ORIGIN.date()), sales_sha256=file_sha256(refresh / "daily_sales.csv"),
        interval_sources={"28": {"grid": "outputs_multifold_28d_validation\\multifold_grid_predictions.csv"}})))
    monkeypatch.setattr("sys.argv", ["freeze", "--refresh-dir", "refresh", "--history-csv", "history.csv"])
    return tmp_path, sales


def test_freeze_is_scored_by_the_monitor_and_never_rewritten(package, monkeypatch):
    folder, sales = package
    freeze.main()
    csv = folder / "outputs_challengers_20240630" / "challenger_forecasts.csv"
    registration = folder / "registrations" / "challengers_20240630.json"
    rows, record = pd.read_csv(csv), json.loads(registration.read_text())
    assert list(rows) == freeze.COLUMNS and rows.groupby(["model_name", "target"]).size().eq(1).sum() == 4
    assert record["forecast_file"]["sha256"] == file_sha256(csv)
    assert "forecast_sum" not in registration.read_text()

    # Production's own total band and the frozen one must follow the same rule.
    final = rows[rows.model_name.str.startswith("final_")]
    expected = aggregate_interval_row(folder / "refresh/outputs_multifold_28d_validation/multifold_grid_predictions.csv", 28, 28,
                                      final[final.target.eq("step")].forecast.to_numpy(), ORIGIN, 8, "centered", "x")
    total = final[final.target.eq("total")].iloc[0]
    np.testing.assert_allclose([total.p10, total.p90], [expected["p10"], expected["p90"]])
    assert np.isnan(total.p025)

    with pytest.raises(SystemExit, match="never rewritten"):
        freeze.main()

    sales.to_csv(folder / "later.csv")
    monkeypatch.setattr("sys.argv", ["monitor", "--forecast-csv", str(csv), "--sales-csv", "later.csv",
                                     "--log-csv", "monitor/log.csv", "--registration", str(registration)])
    monitor.main()
    review = json.loads((folder / "monitor/six_window_review.json").read_text())
    assert review["complete"] == 1 and review["eligible"] == []
    assert {r["decision"] for r in review["results"]} == {"pending"}
    log = pd.read_csv("monitor/log.csv")
    assert log.row_type.value_counts().to_dict() == {"model": 4, "total_model": 4, "adjudication": 3, "total_adjudication": 3}
    alarm = json.loads((folder / "monitor/alarm_state.json").read_text())["models"][0]
    assert alarm["backtest_mean_abs_bias_pct"] is not None

    csv.write_text(csv.read_text().replace("total_sales", "edited", 1))
    with pytest.raises(ValueError, match="does not match registration"):
        monitor.main()


def test_freeze_rejects_a_package_from_other_sales(package):
    folder, _ = package
    path = folder / "refresh/outputs_production_forecast/manifest.json"
    path.write_text(path.read_text().replace(json.loads(path.read_text())["sales_sha256"], "0" * 64))
    with pytest.raises(SystemExit, match="different cutoff or sales file"):
        freeze.main()


def test_holiday_set_is_separate_and_needs_every_model(package, monkeypatch):
    folder, sales = package
    freeze.main()
    first = (folder / "registrations/challengers_20240630.json").read_bytes()
    monkeypatch.setattr("sys.argv", ["freeze", "--refresh-dir", "refresh", "--history-csv", "history.csv",
                                     "--set", "holidays", "--components-dir", "models"])
    with pytest.raises(SystemExit, match="holidays_timesfm25, holidays_recent25_timesfm25, holidays_neuralprophet25"):
        freeze.main()
    assert not (folder / "outputs_challengers_holidays_20240630").exists()

    dates = pd.date_range(ORIGIN + pd.Timedelta(days=1), periods=28)
    (folder / "models").mkdir()
    for name, value in (("timesfm_2_5", 200.), ("neuralprophet_trend", 300.)):
        pd.DataFrame(dict(horizon=28, cutoff=ORIGIN, ds=dates, forecast=value, runtime_seconds=0.)).to_csv(
            folder / "models" / f"{name}.csv", index=False)
    freeze.main()
    rows = pd.read_csv(folder / "outputs_challengers_holidays_20240630/challenger_forecasts.csv", parse_dates=["ds"])
    steps = rows[rows.target.eq("step")].pivot(index="ds", columns="model_name", values="forecast")
    assert set(steps) == {"final_28d_seasonal_naive_production", *(f"challenger_28d_{name}" for name in freeze.HOLIDAY_MODELS[28])}
    ordinary, holiday = pd.Timestamp("2024-07-16"), pd.Timestamp("2024-07-04")
    base = steps["challenger_28d_holidays"]
    for name, value in (("timesfm25", 200.), ("neuralprophet25", 300.)):
        mixed = steps[f"challenger_28d_holidays_{name}"]
        assert mixed[ordinary] == pytest.approx(.75 * base[ordinary] + .25 * value) and mixed[holiday] == base[holiday]
    record = json.loads((folder / "registrations/challengers_holidays_20240630.json").read_text())
    assert set(record["component_sha256"]) == {"timesfm_2_5.csv", "neuralprophet_trend.csv"}
    assert (folder / "registrations/challengers_20240630.json").read_bytes() == first
