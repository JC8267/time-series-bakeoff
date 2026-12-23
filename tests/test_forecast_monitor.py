from __future__ import annotations

import hashlib
import json
import sys

import pandas as pd
import pytest

import run_forecast_monitor as monitor
from run_forecast_monitor import append_monitor_rows, cusum_series, grid_path_for_final, infer_grain, model_summary_rows, resolve_forecast_csv


CUTOFF = pd.Timestamp("2026-01-07")


def shared_rows(model_name, horizon, daily, total=None, band=None, grain="daily"):
    """Step rows and one total row for a model that forecasts `daily` every period."""
    freq = "W-WED" if grain == "weekly" else "D"
    dates = pd.date_range(CUTOFF, periods=horizon + 1, freq=freq)[1:]
    steps = pd.DataFrame({"ds": dates, "horizon_step": range(1, horizon + 1), "forecast": float(daily), "target": "step"})
    last = pd.DataFrame({"ds": dates[-1:], "horizon_step": horizon, "forecast": float(total or daily * horizon), "target": "total"})
    if band:
        steps = steps.assign(p025=daily - 2 * band, p10=daily - band, p90=daily + band, p975=daily + 2 * band)
        last = last.assign(p10=last["forecast"] - band * horizon, p90=last["forecast"] + band * horizon)
    out = pd.concat([steps, last], ignore_index=True).reindex(
        columns=["ds", "horizon_step", "forecast", "p025", "p10", "p90", "p975", "target"]
    )
    return out.assign(run_id="run-c", model_name=model_name, horizon=horizon, grain=grain, training_cutoff=CUTOFF)


def shared_file(path):
    rows = [shared_rows(f"final_{h}d_seasonal_naive_production", h, 98, band=5) for h in (28, 91)]
    rows += [shared_rows(f"challenger_{h}d_calendar", h, 99, band=0.5) for h in (28, 91)]
    rows += [
        shared_rows("challenger_28d_calendar_magnitude", 28, 103),
        shared_rows("challenger_28d_calendar_grid_average", 28, 100),
    ]
    pd.concat(rows).to_csv(path, index=False)
    return path


def sales_file(path, days_after_cutoff, drop=()):
    dates = pd.date_range("2025-12-01", CUTOFF + pd.Timedelta(days=days_after_cutoff))
    pd.DataFrame({"transaction_date": dates, "sales": 100.0}).loc[lambda x: ~x["transaction_date"].isin(pd.to_datetime(list(drop)))].to_csv(path, index=False)
    return path


def run_monitor(tmp_path, monkeypatch, forecast_csv, sales_csv, *extra):
    monkeypatch.chdir(tmp_path)
    log_csv = tmp_path / "monitor" / "log.csv"
    monkeypatch.setattr(
        sys, "argv", ["m", "--forecast-csv", str(forecast_csv), "--sales-csv", str(sales_csv), "--log-csv", str(log_csv), *map(str, extra)]
    )
    monitor.main()
    return pd.read_csv(log_csv), json.loads((log_csv.parent / "manifest.json").read_text(encoding="utf-8"))


def test_cusum_series_accumulates_one_sided_bias() -> None:
    bias = pd.Series([0.03, 0.03, -0.02], index=pd.date_range("2026-01-01", periods=3, freq="D"))

    out = cusum_series(bias, slack=0.01)

    assert out["positive_cusum"].tolist() == [0.019999999999999997, 0.039999999999999994, 0.009999999999999995]
    assert out["negative_cusum"].tolist() == [0.0, 0.0, 0.01]


def test_append_monitor_rows_is_idempotent(tmp_path) -> None:
    log_csv = tmp_path / "monitoring_log.csv"
    row = {
        "source_run_id": "run-1",
        "source_forecast_csv": "forecast.csv",
        "row_type": "model",
        "model_name": "final_28d_seasonal_naive_production",
        "comparison_model": "",
        "horizon": 28,
        "grain": "daily",
        "evaluation_window": "<= 28d",
        "rows": 3,
        "wape": 0.1,
        "bias_pct": 0.01,
        "coverage_80": 1.0,
        "coverage_95": 1.0,
        "wape_diff_vs_final": "",
        "bias_diff_vs_final": "",
        "verdict": "",
    }

    assert append_monitor_rows(log_csv, [row]) == 1
    assert append_monitor_rows(log_csv, [row]) == 0
    assert len(pd.read_csv(log_csv)) == 1

    assert append_monitor_rows(log_csv, [{**row, "rows": 4}]) == 1
    assert len(pd.read_csv(log_csv)) == 2


def test_append_monitor_rows_recognizes_legacy_key(tmp_path) -> None:
    log_csv = tmp_path / "monitor.csv"
    legacy = {
        "logged_at": "2026-07-01T00:00:00+00:00",
        "source_run_id": "run-1",
        "source_forecast_csv": "forecast.csv",
        "row_type": "model",
        "model_name": "final_28d_seasonal_naive_production",
        "comparison_model": "",
        "evaluation_window": "<= 28d",
        "rows": 3,
    }
    pd.DataFrame([legacy]).to_csv(log_csv, index=False)
    current = {
        **legacy,
        "horizon": 28,
        "grain": "daily",
    }

    assert append_monitor_rows(log_csv, [current]) == 0


def test_monitor_uses_explicit_custom_horizon_metadata(tmp_path) -> None:
    realized = pd.DataFrame(
        {
            "run_id": ["run-45", "run-45"],
            "model_name": ["final_custom_model", "final_custom_model"],
            "ds": pd.to_datetime(["2026-07-01", "2026-07-30"]),
            "training_cutoff": pd.to_datetime(["2026-06-30", "2026-06-30"]),
            "grain": ["daily", "daily"],
            "horizon": [45, 45],
            "horizon_step": [1, 30],
            "actual": [100.0, 110.0],
            "forecast": [98.0, 108.0],
            "p10": [90.0, 100.0],
            "p90": [110.0, 120.0],
            "p025": [85.0, 95.0],
            "p975": [115.0, 125.0],
        }
    )

    rows = model_summary_rows(realized, "run-45", tmp_path / "forecast.csv", "daily")

    assert infer_grain(realized) == "daily"
    assert len(rows) == 1
    assert rows[0]["horizon"] == 45
    assert rows[0]["grain"] == "daily"
    assert rows[0]["evaluation_window"] == "<= 45d"
    manifest = {"interval_sources": {"45": {"grid": "cached/45/grid.csv"}}}
    assert grid_path_for_final("final_custom_model", 45, "daily", manifest).as_posix() == "cached/45/grid.csv"


def test_monitor_resolves_packaged_challenger_diagnostics(tmp_path) -> None:
    production = tmp_path / "production_forecast.csv"
    diagnostic = tmp_path / "diagnostic_forecast.csv"
    production.touch()
    diagnostic.touch()
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "artifacts": {
                    "production_forecast": production.name,
                    "diagnostic_forecast": diagnostic.name,
                }
            }
        ),
        encoding="utf-8",
    )

    assert resolve_forecast_csv(production) == diagnostic


def test_append_monitor_rows_never_alters_logged_rows(tmp_path) -> None:
    log_csv = tmp_path / "log.csv"
    row = {"source_run_id": "r", "row_type": "model", "model_name": "final_28d_x", "rows": 1, "wape": 0.06369616873214543}
    append_monitor_rows(log_csv, [row])
    before = log_csv.read_bytes()

    assert append_monitor_rows(log_csv, [{**row, "rows": 2}]) == 1
    assert log_csv.read_bytes().startswith(before)


def test_shared_file_scores_steps_only_while_totals_are_pending(tmp_path, monkeypatch, capsys) -> None:
    forecast_csv = shared_file(tmp_path / "challenger_forecasts.csv")
    log, manifest = run_monitor(tmp_path, monkeypatch, forecast_csv, sales_file(tmp_path / "sales.csv", 27))

    assert set(log["row_type"]) == {"model", "adjudication"}
    assert set(log["rows"]) == {27}
    assert set(log["evaluation_window"]) == {"<= 28d"}
    assert manifest["realized_rows"] == 27 * 6
    assert manifest["matured_totals"] == 0
    assert {row["maturity_date"] for row in manifest["pending_totals"]} == {"2026-02-04", "2026-04-08"}
    out = capsys.readouterr().out
    assert "Realized rows: 162" in out
    assert "Pending totals: 6" in out
    assert "28d (4 models) matures 2026-02-04; first missing actual 2026-02-04" in out


def test_step_results_and_alarm_ignore_total_rows(tmp_path, monkeypatch) -> None:
    combined = shared_file(tmp_path / "challenger_forecasts.csv")
    steps = pd.read_csv(combined).loc[lambda x: x["target"].eq("step")].drop(columns="target")
    sales_csv = sales_file(tmp_path / "sales.csv", 40)
    results = []
    for name, frame_csv in (("with", combined), ("without", tmp_path / "steps.csv")):
        folder = tmp_path / name
        folder.mkdir()
        if name == "without":
            steps.to_csv(frame_csv, index=False)
        log, manifest = run_monitor(folder, monkeypatch, frame_csv, sales_csv)
        alarm = json.loads((folder / "monitor" / "alarm_state.json").read_text(encoding="utf-8"))["models"]
        log = log[~log["row_type"].str.startswith("total_")].drop(columns=["logged_at", "source_forecast_csv"])
        results.append((log.reset_index(drop=True), alarm, manifest["realized_rows"], manifest["horizons"]))

    pd.testing.assert_frame_equal(results[0][0], results[1][0])
    assert results[0][1:] == results[1][1:]
    assert "matured_totals" not in manifest


def test_matured_totals_are_scored_and_paired_once(tmp_path, monkeypatch) -> None:
    forecast_csv = shared_file(tmp_path / "challenger_forecasts.csv")
    sales_csv = sales_file(tmp_path / "sales.csv", 28)
    log, manifest = run_monitor(tmp_path, monkeypatch, forecast_csv, sales_csv)

    totals = log[log["row_type"].eq("total_model")].set_index("model_name")
    assert set(totals["evaluation_window"]) == {"total 28d"}
    assert set(totals["rows"]) == {1}
    assert totals["coverage_95"].isna().all()
    assert totals.loc["final_28d_seasonal_naive_production", ["wape", "bias_pct", "coverage_80"]].tolist() == pytest.approx([0.02, -0.02, 1])
    assert totals.loc["challenger_28d_calendar", "coverage_80"] == 0
    assert pd.isna(totals.loc["challenger_28d_calendar_magnitude", "coverage_80"])
    steps = log[log["row_type"].eq("model")].set_index("model_name")
    assert steps.loc["challenger_28d_calendar_magnitude", ["coverage_80", "coverage_95"]].isna().all()

    paired = log[log["row_type"].eq("total_adjudication")].set_index("model_name")
    assert set(paired["comparison_model"]) == {"final_28d_seasonal_naive_production"}
    assert paired["verdict"].to_dict() == {
        "challenger_28d_calendar": "challenger_better",
        "challenger_28d_calendar_grid_average": "challenger_better",
        "challenger_28d_calendar_magnitude": "final_better",
    }
    assert paired["wape_diff_vs_final"].to_dict() == pytest.approx(
        {"challenger_28d_calendar": -0.01, "challenger_28d_calendar_grid_average": -0.02, "challenger_28d_calendar_magnitude": 0.01}
    )
    assert manifest["matured_totals"] == 4
    assert len(manifest["pending_totals"]) == 2

    before = (tmp_path / "monitor" / "log.csv").read_bytes()
    _, manifest = run_monitor(tmp_path, monkeypatch, forecast_csv, sales_csv)
    assert manifest["rows_appended"] == 0
    assert (tmp_path / "monitor" / "log.csv").read_bytes() == before


def test_step_adjudication_pairs_each_challenger_within_its_horizon(tmp_path, monkeypatch) -> None:
    forecast_csv = shared_file(tmp_path / "challenger_forecasts.csv")
    log, _ = run_monitor(tmp_path, monkeypatch, forecast_csv, sales_file(tmp_path / "sales.csv", 40))

    paired = log[log["row_type"].eq("adjudication")]
    found = set(paired[["model_name", "comparison_model", "evaluation_window", "rows"]].itertuples(index=False, name=None))
    final = "final_{}d_seasonal_naive_production".format
    assert found == {
        ("challenger_28d_calendar", final(28), "<= 28d", 28),
        ("challenger_28d_calendar_magnitude", final(28), "<= 28d", 28),
        ("challenger_28d_calendar_grid_average", final(28), "<= 28d", 28),
        ("challenger_91d_calendar", final(91), "<= 28d", 28),
        ("challenger_91d_calendar", final(91), "<= 91d", 12),
    }


def test_adjudication_skips_a_window_held_by_one_model(tmp_path) -> None:
    rows = pd.concat([shared_rows("final_91d_a", 91, 98), shared_rows("final_28d_a", 28, 98), shared_rows("challenger_91d_b", 91, 99)])
    rows = rows[rows["target"].eq("step") & ~(rows["model_name"].eq("challenger_91d_b") & rows["horizon_step"].gt(28))]

    out = monitor.challenger_rows(rows.assign(actual=100.0), "run", tmp_path / "f.csv", "daily")

    assert [(row["evaluation_window"], row["rows"]) for row in out] == [("<= 28d", 28)]


@pytest.mark.parametrize("missing", ["2026-01-08", "2026-01-20"])
def test_total_with_an_interpolated_day_stays_pending(tmp_path, monkeypatch, missing) -> None:
    forecast_csv = shared_file(tmp_path / "challenger_forecasts.csv")
    sales_csv = sales_file(tmp_path / "sales.csv", 35, drop=[missing])
    log, manifest = run_monitor(tmp_path, monkeypatch, forecast_csv, sales_csv)

    assert not log["row_type"].str.startswith("total_").any()
    assert {row["first_missing_date"] for row in manifest["pending_totals"]} == {missing}
    assert set(log.loc[log.evaluation_window.eq("<= 28d"), "rows"]) == {27}


def test_week_with_missing_day_is_excluded_from_step_scores(tmp_path):
    path = tmp_path / "weekly.csv"
    shared_rows("final_4w_naive_production", 4, 700, grain="weekly").to_csv(path, index=False)
    sales = sales_file(tmp_path / "sales.csv", 28, drop=["2026-01-20"])
    steps, totals, _, _ = monitor.realized_forecasts(path, sales)
    assert steps.horizon_step.tolist() == [1, 3, 4]
    assert totals.actual.isna().all()


def test_weekly_totals_score_when_the_last_full_week_is_in(tmp_path, monkeypatch) -> None:
    forecast_csv = tmp_path / "challenger_forecasts.csv"
    pd.concat(
        [shared_rows("final_4w_naive_production", 4, 686, grain="weekly"), shared_rows("challenger_4w_calendar", 4, 693, grain="weekly")]
    ).to_csv(forecast_csv, index=False)

    log, manifest = run_monitor(tmp_path, monkeypatch, forecast_csv, sales_file(tmp_path / "sales.csv", 27))
    assert len(manifest["pending_totals"]) == 2

    log, manifest = run_monitor(tmp_path, monkeypatch, forecast_csv, sales_file(tmp_path / "sales.csv", 28))
    totals = log[log["row_type"].str.startswith("total_")]
    assert set(totals["evaluation_window"]) == {"total 4w"}
    assert totals.loc[totals["row_type"].eq("total_adjudication"), "wape_diff_vs_final"].tolist() == pytest.approx([-0.01])


def test_holiday_steps_compare_with_production_and_calendar(tmp_path, monkeypatch):
    path = tmp_path / "holiday.csv"
    pd.concat([shared_rows("final_28d_naive_production", 28, 98),
               shared_rows("challenger_28d_calendar", 28, 100),
               shared_rows("challenger_28d_holidays_recent25_timesfm25", 28, 99)]).to_csv(path, index=False)
    log, _ = run_monitor(tmp_path, monkeypatch, path, sales_file(tmp_path / "sales.csv", 28))
    holiday = log[log.model_name.str.endswith("holidays_recent25_timesfm25")].set_index("row_type")
    assert holiday.loc["adjudication", "verdict"] == "challenger_better"
    row = holiday.loc["calendar_adjudication"]
    assert row.comparison_model == "challenger_28d_calendar"
    assert row.verdict == "calendar_better"
    assert row.wape_diff_vs_calendar == pytest.approx(.01)
    assert pd.isna(row.wape_diff_vs_final)
    assert (log.row_type == "calendar_adjudication").sum() == 1


def test_total_row_must_span_its_horizon(tmp_path) -> None:
    forecast = shared_rows("final_28d_naive_production", 28, 98)
    forecast.loc[forecast["target"].eq("total"), "ds"] -= pd.Timedelta(days=1)
    forecast.to_csv(tmp_path / "f.csv", index=False)

    with pytest.raises(ValueError, match="spans 27 periods"):
        monitor.realized_forecasts(tmp_path / "f.csv", sales_file(tmp_path / "sales.csv", 35))


def test_unrealized_file_names_the_first_date_needed(tmp_path, monkeypatch) -> None:
    forecast_csv = shared_file(tmp_path / "challenger_forecasts.csv")
    with pytest.raises(ValueError, match="No forecast rows are realized.*first date needed is 2026-01-08"):
        run_monitor(tmp_path, monkeypatch, forecast_csv, sales_file(tmp_path / "sales.csv", 0))
    assert not (tmp_path / "monitor").exists()


def test_registration_hash_is_verified_before_scoring(tmp_path, monkeypatch) -> None:
    forecast_csv = shared_file(tmp_path / "challenger_forecasts.csv")
    sales_csv = sales_file(tmp_path / "sales.csv", 3)
    sha256 = hashlib.sha256(forecast_csv.read_bytes()).hexdigest()
    registration = tmp_path / "registration.json"
    registration.write_text(json.dumps({"forecast_file": {"name": forecast_csv.name, "sha256": sha256}, "run_id": "registered"}), encoding="utf-8")

    log, manifest = run_monitor(tmp_path, monkeypatch, forecast_csv, sales_csv, "--registration", registration)
    assert manifest["registration"] == {"path": str(registration), "forecast_sha256": sha256}
    assert set(log["source_run_id"]) == {"registered"}

    before = (tmp_path / "monitor" / "log.csv").read_bytes()
    with forecast_csv.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="does not match registration"):
        run_monitor(tmp_path, monkeypatch, forecast_csv, sales_csv, "--registration", registration)
    assert (tmp_path / "monitor" / "log.csv").read_bytes() == before
