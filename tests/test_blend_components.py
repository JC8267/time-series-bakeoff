from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import run_blend_components as blend

MODEL = "neuralprophet_trend"
LAST = pd.Timestamp("2023-09-30")


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Synthetic sales and a stub model that records the last training date and forecasts a constant."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(blend, "SALES", tmp_path / "daily_sales.csv")
    monkeypatch.setattr(blend, "HORIZONS", {MODEL: (28, 91)})
    monkeypatch.setattr(blend, "settings", lambda model: {"sales_sha256": blend.file_sha256(blend.SALES)})
    monkeypatch.setattr(blend, "check_cutoffs", lambda horizons: None)
    monkeypatch.setattr(blend, "reproduction", lambda model, frame: {})
    sales = pd.DataFrame({"ds": pd.date_range("2022-01-01", LAST)})
    sales["y"] = 100. + np.arange(len(sales))
    sales.to_csv(blend.SALES, index=False)
    seen = []

    def predictor(model, horizon):
        def predict(train):
            seen.append((horizon, train["ds"].max(), train["y"].iloc[-1]))
            return np.full(horizon, 5.)
        return predict

    monkeypatch.setattr(blend, "predictor", predictor)
    return sales, seen


def test_cutoffs_step_back_28_days_and_end_with_the_live_one():
    found = blend.cutoffs(pd.Timestamp("2026-12-14"), 91)
    assert found[-1] == pd.Timestamp("2026-12-14") and found[-2] == pd.Timestamp("2026-09-14")
    assert found[0] == blend.FIRST_CUTOFF and len(found) == 46
    assert set(np.diff(found[:-1])) == {pd.Timedelta(days=28)}
    order = blend.jobs("timesfm_2_5", pd.Timestamp("2026-12-14"))
    assert len(order) == len(set(order)) == 48 + 46 + 42
    assert {cutoff for h, cutoff in order[:50] if h > 28} == {pd.Timestamp("2026-12-14")}


def test_training_stops_at_each_cutoff(study):
    sales, seen = study
    blend.fit_all(MODEL, sales, 1)
    assert [(h, cutoff) for h, cutoff, _ in seen] == blend.jobs(MODEL, LAST)
    level = sales.set_index("ds").y
    assert all(y == level[cutoff] for _, cutoff, y in seen)
    blend.assemble(MODEL, sales)
    rows = pd.read_csv(blend.OUT / f"{MODEL}.csv", parse_dates=["cutoff", "ds"])
    assert list(rows) == blend.COLUMNS and rows.ds.gt(rows.cutoff).all()
    assert rows.groupby(["horizon", "cutoff"]).size().to_dict() == {job: job[0] for job in blend.jobs(MODEL, LAST)}


def test_resuming_runs_only_the_missing_fit(study):
    sales, seen = study
    blend.fit_all(MODEL, sales, 1)
    seen.clear()
    blend.fit_path(MODEL, 28, LAST).unlink()
    blend.fit_all(MODEL, sales, 1)
    assert [(h, cutoff) for h, cutoff, _ in seen] == [(28, LAST)]
    sales.head(600).to_csv(blend.SALES, index=False)
    with pytest.raises(SystemExit, match="other data or settings"):
        blend.fit_all(MODEL, sales, 1)


def test_incomplete_or_malformed_fits_are_refused(study):
    sales, _ = study
    blend.fit_all(MODEL, sales, 1)
    path = blend.fit_path(MODEL, 91, LAST)
    rows = pd.read_csv(path)
    for broken in (rows.iloc[:-1], rows.assign(forecast=np.nan), rows.assign(cutoff="2023-01-01")):
        broken.to_csv(path, index=False)
        with pytest.raises(ValueError, match="malformed"):
            blend.assemble(MODEL, sales)
    path.unlink()
    with pytest.raises(ValueError, match="1 of 10 fits are missing"):
        blend.assemble(MODEL, sales)
    assert not list(blend.OUT.glob("*.csv")) and not list(blend.OUT.glob("*manifest.json"))


def test_a_failed_fit_stops_the_run_and_saves_nothing(study, monkeypatch):
    sales, _ = study
    monkeypatch.setattr(blend, "predictor", lambda model, horizon: lambda train: np.full(horizon, np.nan))
    with pytest.raises(ValueError, match="finite"):
        blend.fit_all(MODEL, sales, 1)
    assert [path.name for path in (blend.OUT / "fits" / MODEL).iterdir()] == ["settings.json"]


def test_workers_and_arguments_use_the_chosen_refresh(study, monkeypatch):
    for name in ("SOURCE", "SALES", "OUT"):
        monkeypatch.setattr(blend, name, getattr(blend, name))  # Restores the folders afterwards.
    blend.use_folders(blend.Path("later"), blend.Path("out"))
    assert blend.SALES == blend.Path("later/daily_sales.csv")
    assert blend.fit_path(MODEL, 28, LAST) == blend.Path("out/fits") / MODEL / "28d_2023-09-30.csv"
    monkeypatch.setattr("sys.argv", ["blend", "fit", MODEL, "--refresh-dir", "another"])
    with pytest.raises(SystemExit):
        blend.main()


def test_manifest_records_the_file_it_describes(study):
    sales, _ = study
    blend.fit_all(MODEL, sales, 1)
    blend.assemble(MODEL, sales)
    manifest = json.loads((blend.OUT / f"{MODEL}_manifest.json").read_text())
    assert manifest["output"]["sha256"] == blend.file_sha256(blend.OUT / f"{MODEL}.csv")
    assert manifest["horizons"]["28d"]["cutoffs"] == len(blend.cutoffs(LAST, 28))
