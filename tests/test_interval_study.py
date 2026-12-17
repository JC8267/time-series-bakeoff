import numpy as np
import pandas as pd

from run_interval_study import adaptive_scale, bands, calibration_windows, historical_paths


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
