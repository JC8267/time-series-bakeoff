import numpy as np
import pandas as pd
import pytest

from run_interval_study import (adaptive_scale, bands, calibration_windows, evaluate, historical_paths,
                                matches_snapshot, summarize)


@pytest.fixture(params=[(28, 1), (4, 7)], ids=["daily", "weekly"])
def saved_grid(request, tmp_path):
    """Seven saved naive windows on synthetic sales, the last ending four days before the refresh."""
    h, days = request.param
    dates = pd.date_range("2022-01-01", "2024-12-15", name="transaction_date")
    sales = pd.Series(100. + np.arange(len(dates)) % 11, index=dates, name="sales")
    sales.to_csv(tmp_path / "daily_sales.csv")
    lag, model, folder = ((364, "seasonal_naive_lag_364", "outputs_multifold_28d_validation") if days == 1 else
                          (365, "daily_reagg_seasonal_naive_lag_365", "outputs_weekly_multifold_4w_daily_reagg_pool"))
    rows = []
    for cutoff in pd.date_range(end="2024-11-13", periods=7, freq="28D"):
        ds = pd.date_range(cutoff + pd.Timedelta(days=1), periods=28)
        frame = pd.DataFrame({"forecast": sales.loc[ds - pd.Timedelta(days=lag)].to_numpy(), "actual": sales.loc[ds].to_numpy()})
        frame = frame.groupby(np.arange(28) // days).sum()
        rows.append(frame.assign(cutoff=cutoff, ds=ds[days - 1::days], model_name=model))
    (tmp_path / folder).mkdir()
    path = tmp_path / folder / "multifold_grid_predictions.csv"
    pd.concat(rows).to_csv(path, index=False)
    return sales, h, days, path


def test_earlier_end_keeps_only_finished_windows(saved_grid, tmp_path):
    sales, h, days, _ = saved_grid
    end = pd.Timestamp("2024-11-15")
    full = pd.concat(evaluate(sales, h, days, tmp_path, snapshot=False))
    cut = pd.concat(evaluate(sales.loc[:end], h, days, tmp_path, snapshot=False))
    scored = cut[cut.actual.notna()]
    finished = full[full.actual.notna() & (full.cutoff + pd.Timedelta(days=28) <= end)]
    pd.testing.assert_frame_equal(scored, finished)
    assert scored.ds.max() <= end and full.ds.max() > end
    # The live path starts at the new end, or at its last complete Wednesday week.
    live = cut[cut.actual.isna()]
    assert live.cutoff.unique() == [end if days == 1 else pd.Timestamp("2024-11-13")]
    first = live[live.method == "baseline"].iloc[0]
    dates = pd.date_range(first.cutoff + pd.Timedelta(days=1), periods=days) - pd.Timedelta(days=364 if days == 1 else 365)
    assert first.ds == first.cutoff + pd.Timedelta(days=days) and first.forecast == sales.loc[dates].sum()
    assert summarize(scored.copy()).origins.eq(2).all()


def test_saved_windows_are_still_checked_after_truncation(saved_grid, tmp_path):
    sales, h, days, path = saved_grid
    grid = pd.read_csv(path)
    end = pd.Timestamp("2024-11-15")
    grid.loc[grid.index[-1], "forecast"] += 1  # This window finishes after the earlier end.
    grid.to_csv(path, index=False)
    list(evaluate(sales.loc[:end], h, days, tmp_path, snapshot=False))
    with pytest.raises(AssertionError):
        list(evaluate(sales, h, days, tmp_path, snapshot=False))
    grid.loc[0, "forecast"] += 1
    grid.to_csv(path, index=False)
    with pytest.raises(AssertionError):
        list(evaluate(sales.loc[:end], h, days, tmp_path, snapshot=False))


def test_saved_results_are_skipped_only_for_another_end(tmp_path, capsys):
    sales = pd.Series(1., index=pd.date_range("2024-01-01", "2024-01-31", name="transaction_date"), name="sales")
    sales.to_csv(tmp_path / "daily_sales.csv")
    assert matches_snapshot(sales, tmp_path) and capsys.readouterr().out == ""
    assert not matches_snapshot(sales.iloc[:-1], tmp_path)
    assert "Skipping checks" in capsys.readouterr().out


def test_adaptive_scale_uses_only_last_12_weeks_through_cutoff():
    sales = pd.Series(100., index=pd.date_range("2023-01-01", periods=600))
    cutoff = sales.index[499]
    sales.iloc[415] = 10000
    sales.iloc[416:500] = 120
    sales.iloc[500:] = 20000
    for days in (1, 7):
        f = np.full((4, 28), 100. * days)
        assert np.isclose(adaptive_scale(sales, cutoff, days, f, f * 1.1), 1.5)
        assert np.isclose(adaptive_scale(sales, cutoff, days, f, f * 1.4), .75)
        assert adaptive_scale(sales, cutoff, days, f, f) == 1


def test_adaptation_scales_offsets_before_clipping():
    f = np.full((4, 4), 10.)
    p = np.array([1., 19., 10., 10.])
    bounds = bands(p, f, f + 2, 4, scale=.75)
    np.testing.assert_allclose(bounds[0], [0, 17.5, 8.5, 8.5])
    np.testing.assert_allclose(bounds[-1], p + 1.5)


def test_clean_paths_require_unaffected_targets_and_lags():
    sales = pd.Series(1., index=pd.date_range("2018-01-01", "2025-01-01"))
    origins = pd.to_datetime(["2019-01-01", "2019-12-15", "2022-01-01", "2023-01-01"])
    _, _, clean = historical_paths(sales, origins, 4, 7)
    assert clean.tolist() == [True, False, False, True]


def test_last_day_repeats_first_lag_and_excludes_future_sales():
    sales = pd.Series(np.arange(800.), index=pd.date_range("2018-01-01", periods=800))
    point, _, _ = historical_paths(sales, sales.index[[363]], 365, 1)
    np.testing.assert_array_equal(point[0], np.r_[np.arange(364), 0])


def test_relative_bands_scale_by_lead_and_preserve_order():
    point = np.ones(8) * 10
    forecasts = np.ones((4, 8)) * 5
    actual = forecasts + np.repeat([1, 2], 4)
    bounds = bands(point, forecasts, actual, 4)
    np.testing.assert_allclose(bounds[1], np.repeat([8, 6], 4))
    np.testing.assert_allclose(bounds[2], np.repeat([12, 14], 4))
    assert (np.diff(bounds, axis=0) >= 0).all()


def test_every_history_waits_for_complete_paths_and_common_start():
    ends = pd.date_range("2025-01-01", periods=12, freq="28D")
    mask = np.ones(len(ends), dtype=bool)
    assert not calibration_windows(ends, ends[3] - pd.Timedelta(days=1), mask, mask, mask)
    histories = calibration_windows(ends, ends[9], mask, mask, mask)
    for name, indices in histories.items():
        selected = ends[indices]
        assert selected.max() == ends[9]
        assert len(selected) == (8 if name in ("baseline", "symmetric", "recent8") else 10)
