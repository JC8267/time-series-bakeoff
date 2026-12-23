import json

import numpy as np
import pandas as pd
import pytest

import run_holiday_backtest as study
from run_calendar_backtest import calendar_forecast
from run_holiday_backtest import (EFFECTS, HORIZONS, blend, candidate_paths, holiday_forecast, load_components,
                                  nth_monday, recent_forecast, special_days)
from study_significance import touches_2024

DAY = pd.Timedelta(days=1)


def weekday_sales(start, end):
    dates = pd.date_range(start, end)
    return pd.Series(1000. + 10 * dates.dayofweek, index=dates)


def noisy_sales(start, end):
    dates = pd.date_range(start, end)
    return pd.Series(np.random.default_rng(3).uniform(500, 1500, len(dates)), index=dates)


@pytest.mark.parametrize("month, day", [date for date in EFFECTS if date != (6, 19)])
@pytest.mark.parametrize("year", [2024, 2026])  # Last year's weekday falls two days early in 2024 and one in 2026.
def test_effect_moves_to_its_date_and_leaves_last_years_weekday(month, day, year):
    source, target = pd.Timestamp(year - 1, month, day), pd.Timestamp(year, month, day)
    plain = weekday_sales(source - 400 * DAY, target - 10 * DAY)
    sales = plain.copy()
    sales[source] += 300
    path, normal = holiday_forecast(sales, 28), holiday_forecast(plain, 28)
    moved = path - normal
    assert moved[target] == pytest.approx(300)
    assert moved.drop(target).abs().max() < 1e-9
    assert calendar_forecast(sales, 28, 1).calendar[source + 364 * DAY] == plain[source] + 300


def test_juneteenth_does_not_reach_july():
    sales = weekday_sales("2024-05-01", "2026-06-09")
    sales["2025-06-19"] += 300
    path = holiday_forecast(sales, 28)
    assert path["2026-06-19"] == pytest.approx(1340)
    assert path["2026-06-20":].max() <= 1060 and path["2026-06-20":].min() >= 1000


def test_neighboring_christmas_effects_all_land_once():
    """December 25 and January 1 move in the calendar path and the rest here, so none may count twice."""
    sales = weekday_sales("2024-10-01", "2026-12-14")
    dates = pd.date_range("2025-12-22", "2026-01-02")
    lifts = pd.Series(50. * np.arange(1, 13) * np.resize([1, -1], 12), index=dates)
    sales[dates] += lifts
    path = holiday_forecast(sales, 28)
    expected = pd.Series(1000. + 10 * path.index.dayofweek, index=path.index)
    expected["2026-12-22":"2027-01-02"] += lifts.to_numpy()
    pd.testing.assert_series_equal(path, expected, check_names=False, check_freq=False)


def test_effect_waits_for_both_neighbors():
    """December 22 needs January 5, so an origin before then leaves last year's weekday alone."""
    for origin, moves in [("2026-01-04", False), ("2026-01-05", True)]:
        sales = weekday_sales("2024-10-01", origin)
        sales["2025-12-22"] += 300
        path = holiday_forecast(sales, 365)
        assert (path["2026-12-22"] > 1200) == moves
        assert (path["2026-12-21"] > 1200) != moves


@pytest.mark.parametrize("month, n, year", [(1, 3, 2025), (2, 3, 2028), (10, 2, 2024)])
def test_monday_holidays_swap_with_last_years_weekday(month, n, year):
    source, target = nth_monday(year - 1, month, n), nth_monday(year, month, n)
    projected = source + 364 * DAY
    assert projected != target
    sales = weekday_sales(source - 400 * DAY, target - 10 * DAY)
    sales[source] = 5000
    path = holiday_forecast(sales, 28)
    assert path[target] == 5000 and path[projected] == 1000
    assert (path > 2000).sum() == 1


def test_monday_holiday_on_the_same_weekday_count_stays_put():
    assert nth_monday(2025, 1, 3) + 364 * DAY == nth_monday(2026, 1, 3) == pd.Timestamp("2026-01-19")
    sales = weekday_sales("2024-10-01", "2026-01-10")
    sales["2025-01-20"] = 5000
    path = holiday_forecast(sales, 28)
    assert path["2026-01-19"] == 5000 and (path > 2000).sum() == 1


@pytest.mark.parametrize("origin", ["2024-02-29", "2025-07-05", "2025-11-05", "2025-12-15", "2026-01-02"])
def test_later_sales_never_change_a_path(origin):
    sales = noisy_sales("2022-06-01", "2027-02-01")
    changed = sales.copy()
    changed[changed.index > origin] *= 7
    for horizon in HORIZONS:
        first, second = [candidate_paths(series.loc[:origin], horizon, {}) for series in (sales, changed)]
        assert ("holidays_recent25" in first) == (horizon != 365)
        for name, path in first.items():
            assert len(path) == horizon and path.notna().all() and path.index[0] == pd.Timestamp(origin) + DAY
            pd.testing.assert_series_equal(path, second[name])


def test_recent_path_reproduces_weekdays_and_seasonal_change():
    dates = pd.date_range("2023-01-02", "2026-06-28")
    weekday = np.array([.8, .7, .8, .9, 1., 1.5, 1.3])[dates.dayofweek]
    # Sales step up 30% from September to November every year, and by 20% overall in 2026.
    season = np.where(dates.month.isin([9, 10, 11]), 1.3, 1.)
    level = np.where(dates.year == 2026, 1.2, 1.)
    sales = pd.Series(1000 * weekday * season * level, index=dates)
    future = pd.date_range("2026-06-29", periods=180)
    path = recent_forecast(sales, future)
    assert path.index.equals(future)
    pattern = 1200 * np.array([.8, .7, .8, .9, 1., 1.5, 1.3])[future.dayofweek]
    summer, autumn = [(future >= start) & (future <= end) for start, end in
                      [("2026-06-29", "2026-08-10"), ("2026-09-20", "2026-11-10")]]
    np.testing.assert_allclose(path[summer], pattern[summer])
    np.testing.assert_allclose(path[autumn], 1.3 * pattern[autumn])


def test_recent_holidays_do_not_change_the_weekday_pattern():
    sales = weekday_sales("2024-10-01", "2026-12-14")
    future = pd.date_range("2026-12-15", periods=28)
    plain = recent_forecast(sales, future)
    busy = sales.copy()
    busy[["2026-11-11", "2026-11-27"]] *= 3
    busy["2026-11-26"] = 1.
    pd.testing.assert_series_equal(recent_forecast(busy, future), plain)


def test_special_days():
    dates = pd.date_range("2026-01-01", "2026-12-31")
    found = set(dates[special_days(dates)].strftime("%m-%d"))
    fixed = {"01-01", "01-02", "06-19", "07-03", "07-04", "07-05", "11-11", *(f"12-{day}" for day in range(22, 32))}
    moving = {"01-19", "02-16", "04-05", "05-25", "09-07", "10-12", "11-26", "11-27"}
    assert fixed | moving <= found
    assert not {"12-10", "03-10", "08-12"} & found


def test_blend_protects_only_special_days():
    dates = pd.date_range("2026-12-15", periods=28)
    path, other = pd.Series(100., index=dates), pd.Series(200., index=dates)
    special = special_days(dates)
    protected = blend(path, other)
    assert special.sum() >= 12
    assert (protected[special] == 100).all() and (protected[~special] == 125).all()
    assert (blend(path, other, protect=False) == 125).all()


def test_candidate_blends_use_the_matching_model_path():
    sales = noisy_sales("2023-01-01", "2026-12-14")
    dates = pd.date_range("2026-12-15", periods=28)
    model = pd.Series(900., index=dates)
    result = candidate_paths(sales, 28, {"timesfm": {(28, sales.index[-1]): model}, "neuralprophet": {}})
    assert not any("neuralprophet" in name for name in result)
    np.testing.assert_allclose(result["baseline_timesfm25"], .75 * result["baseline"] + 225)
    np.testing.assert_allclose(result["holidays_timesfm25_unprotected"], .75 * result["holidays"] + 225)
    special = special_days(dates)
    np.testing.assert_allclose(result["holidays_timesfm25"][special], result["holidays"][special])
    np.testing.assert_allclose(result["holidays_recent25_timesfm25"][~special],
                               .75 * result["holidays_recent25"][~special] + 225)


def test_model_dates_must_match_the_window():
    sales = noisy_sales("2023-01-01", "2026-12-14")
    cutoff = sales.index[-1]
    late, short = pd.date_range("2026-12-16", periods=28), pd.date_range("2026-12-15", periods=27)
    for dates in (late, short):
        with pytest.raises(ValueError, match="timesfm does not cover"):
            candidate_paths(sales, 28, {"timesfm": {(28, cutoff): pd.Series(900., index=dates)}})
    # A blank forecast would otherwise drop out of the error sum and score as perfect.
    blank = pd.Series(900., index=pd.date_range("2026-12-15", periods=28))
    blank.iloc[5] = np.nan
    with pytest.raises(ValueError, match="timesfm does not cover"):
        candidate_paths(sales, 28, {"timesfm": {(28, cutoff): blank}})
    blank.iloc[5] = np.inf
    with pytest.raises(ValueError, match="timesfm does not cover"):
        candidate_paths(sales, 28, {"timesfm": {(28, cutoff): blank}})
    # Forecasts saved for another origin or horizon are skipped.
    other = {(28, cutoff - 28 * DAY): pd.Series(900., index=late), (91, cutoff): pd.Series(900., index=late)}
    assert not any("timesfm" in name for name in candidate_paths(sales, 28, {"timesfm": other}))


def test_load_components_skips_missing_files(tmp_path):
    assert load_components(tmp_path / "missing") == {}
    dates = pd.date_range("2026-12-15", periods=28)
    rows = pd.DataFrame(dict(horizon=28, cutoff="2026-12-14", ds=dates, forecast=np.arange(28.)))
    rows.iloc[::-1].to_csv(tmp_path / "timesfm_2_5.csv", index=False)
    components = load_components(tmp_path)
    assert list(components) == ["timesfm"]
    path = components["timesfm"][(28, pd.Timestamp("2026-12-14"))]
    assert path.index.equals(dates) and path.tolist() == list(range(28))


def test_component_manifest_checks_sales_and_forecast(tmp_path):
    sales = tmp_path / "daily_sales.csv"
    sales.write_text("original")
    file = tmp_path / "timesfm_2_5.csv"
    file.write_text("horizon,cutoff,ds,forecast\n1,2026-12-14,2026-12-15,100\n")
    manifest = {"fit_settings": {"sales_sha256": study.file_sha256(sales)},
                "output": {"sha256": study.file_sha256(file)}}
    (tmp_path / "timesfm_2_5_manifest.json").write_text(json.dumps(manifest))
    assert "timesfm" in load_components(tmp_path, sales)
    sales.write_text("revised")
    with pytest.raises(ValueError, match="sales"):
        load_components(tmp_path, sales)
    sales.write_text("original")
    file.write_text(file.read_text().replace("100", "101"))
    with pytest.raises(ValueError, match="manifest"):
        load_components(tmp_path, sales)


def test_shared_sample_requires_the_same_models_even_when_counts_match():
    folds = pd.DataFrame([(28, 1, "base"), (28, 1, "a"), (28, 2, "base"), (28, 2, "b"),
                          (91, 1, "base")], columns=["horizon", "cutoff", "model"])
    assert study.shared_origins(folds).horizon.tolist() == [91]


def test_scored_origins_skip_the_pandemic(monkeypatch):
    sales = noisy_sales("2018-01-01", "2023-08-31")
    wanted = {"2019-02-23": False, "2019-02-24": True, "2019-12-03": True, "2019-12-04": False,
              "2021-06-30": False, "2023-04-30": False, "2023-05-01": True}

    def roll(sales, horizon, days, refresh_dir):
        rows = []
        for cutoff in pd.to_datetime(list(wanted)):
            window = calendar_forecast(sales.loc[:cutoff], horizon, days)
            rows.append(window.assign(cutoff=cutoff, actual=sales[window.index]))
        return pd.concat(rows).rename_axis("ds").reset_index()

    monkeypatch.setattr(study, "roll", roll)
    folds = study.score_horizon(28, sales, {}, None)
    assert set(folds.cutoff) == {pd.Timestamp(cutoff) for cutoff, keep in wanted.items() if keep}
    assert (folds.end == folds.cutoff + 28 * DAY).all()
    # The clean filter in run_bias_backtest.extended.
    assert ((folds.end < "2020-01-01") | (folds.cutoff >= "2023-05-01")).all()
    row = folds[(folds.model == "holidays") & (folds.cutoff == "2023-05-01")].iloc[0]
    path = holiday_forecast(sales.loc[:"2023-05-01"], 28)
    assert row.daily_abs == pytest.approx((path - sales[path.index]).abs().sum())
    assert row.total_abs == pytest.approx(abs(path.sum() - sales[path.index].sum()))


def test_summary_samples_drop_every_window_touching_2024(tmp_path, monkeypatch):
    """Run main on fixed folds, without worker processes or a row in the experiment list."""
    cutoffs = pd.to_datetime(["2023-12-03", "2023-12-04", "2024-06-01", "2024-12-30", "2024-12-31", "2025-03-01"])

    def score_horizon(horizon, sales, components, refresh_dir):
        rows = [dict(horizon=horizon, cutoff=cutoff, end=cutoff + horizon * DAY, model=model, forecast=100., actual=100.,
                     daily_abs=10. + i, total_abs=1., special_abs=0., special_actual=1.)
                for i, cutoff in enumerate(cutoffs) for model in ("holidays", "holidays_timesfm25", "holidays_neuralprophet25")
                if i >= {"holidays": 0, "holidays_timesfm25": 4, "holidays_neuralprophet25": 5}[model]]
        return pd.DataFrame(rows)

    class InlinePool:
        def __init__(self, workers): pass
        def __enter__(self): return self
        def __exit__(self, *error): return False
        def map(self, function, values): return map(function, values)

    saved = {}
    monkeypatch.setattr(study, "HORIZONS", (28,))
    monkeypatch.setattr(study, "score_horizon", score_horizon)
    monkeypatch.setattr(study, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(study, "load_history", lambda *args: noisy_sales("2025-01-01", "2025-06-30"))
    monkeypatch.setattr(study, "load_components", lambda folder, sales: {"timesfm": {}})
    monkeypatch.setattr(study, "write_study_manifest", lambda folder, *args, **kwargs: saved.update(folder=folder))
    study.main(["--output-dir", str(tmp_path / "out"), "--components-dir", str(tmp_path)])

    folds = pd.read_csv(tmp_path / "out" / "folds.csv", parse_dates=["cutoff", "end"])
    kept = folds[~touches_2024(folds.cutoff, folds.end) & folds.model.eq("holidays")]
    assert list(kept.cutoff) == [cutoffs[0], *cutoffs[-2:]]
    summary = pd.read_csv(tmp_path / "out" / "summary.csv").set_index(["sample", "model"])
    origins = summary.xs("holidays", level="model").origins.to_dict()
    # The shared sample keeps only the origin that every model covers.
    assert origins == dict(clean=6, without_2024=3, issued_2025_2026=1, before_2024=1, model_origins_without_2024=1)
    assert summary.daily_wape["without_2024", "holidays"] == pytest.approx(kept.daily_abs.sum() / kept.actual.sum())
    assert saved["folder"] == tmp_path / "out"
