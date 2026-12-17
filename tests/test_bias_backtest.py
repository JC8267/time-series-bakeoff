import numpy as np
import pandas as pd

from run_bias_backtest import conditional_rules, features, corrections


def test_cutoff_features_respect_calendar_and_ignore_future():
    idx = pd.date_range("2024-01-01", "2026-12-14")
    data = pd.DataFrame(100., index=idx, columns=["sales", "units", "orders", "Store", "Online"])
    data.loc[["2025-09-01", "2026-09-07"], "sales"] = 300
    cutoff = pd.Timestamp("2026-09-02")
    data.loc[cutoff, "units"] = 200
    original = features(data, cutoff)
    assert original["sales_28"] == 0
    assert np.isclose(original["units_28"], 1 / 28)
    data.loc[data.index > cutoff] = 99999
    assert features(data, cutoff) == original


def test_bias_training_waits_for_complete_forecasts():
    dates = pd.date_range("2024-01-01", periods=16, freq="28D")
    x = pd.DataFrame({"sales_84": np.full(16, .1), "orders_84": np.full(16, .2)}, index=dates)
    y = pd.Series(.1, index=dates)
    first = corrections(x, y, 180)
    assert first.index.min() == dates[14]
    assert first.iloc[0].windows == 8
    assert 0 < first.iloc[0].all_signals < .1
    y.iloc[8:] = -10
    pd.testing.assert_series_equal(first.iloc[0], corrections(x, y, 180).iloc[0])


def test_persistence_requires_three_matching_nonzero_signs():
    for short, mid, long, expected in [
        (.01, .02, .04, .02), (-.01, -.02, -.04, -.02),
        (.01, -.02, .04, 0.), (0., -.02, -.04, 0.),
    ]:
        assert conditional_rules(short, mid, long, 28)["persistence"] == expected


def test_magnitude_boundary_and_daily_decay():
    for sign in (-1, 1):
        assert conditional_rules(0., 0., sign * .049, 28)["magnitude"] == 0
        rules = conditional_rules(0., 0., sign * .05, 180)
        assert rules["magnitude"] == sign * .025
        np.testing.assert_allclose(rules["decay"][[0, 84, 168]], sign * np.array([.025, .0125, .00625]))
        np.testing.assert_array_equal(rules["decay"][:28], conditional_rules(0., 0., sign * .05, 28)["decay"])
