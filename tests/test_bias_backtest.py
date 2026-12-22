import numpy as np
import pandas as pd

import run_bias_backtest
from run_bias_backtest import conditional_rules, corrections, extended, features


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


def test_magnitude_decay_gates_the_whole_path_independently_of_persistence():
    for sign in (-1, 1):
        off = conditional_rules(sign * .1, sign * .1, sign * .0499, 365)
        np.testing.assert_array_equal(off["magnitude_decay"], np.zeros(365))
        for gap in (.05, .12):
            on = conditional_rules(-sign * .1, 0., sign * gap, 365)
            np.testing.assert_array_equal(on["magnitude_decay"], on["decay"])


def test_extended_rules_need_replay_history_and_flag_clean_windows(monkeypatch):
    sales = pd.Series(100., index=pd.date_range("2022-01-01", "2023-09-30"))
    sales.loc["2023-02-01":] = 120.
    cutoffs = [sales.index[446], sales.index[447], pd.Timestamp("2023-05-01")]
    grid = pd.concat(pd.DataFrame({"cutoff": c, "ds": pd.date_range(c + pd.Timedelta(days=1), periods=28),
                                   "calendar": 100., "actual": 120.}) for c in cutoffs)
    monkeypatch.setattr(run_bias_backtest, "roll", lambda *args: grid)
    result = extended(sales, 28)
    assert result.groupby("cutoff").clean.first().to_dict() == {cutoffs[1]: False, cutoffs[2]: True}
    assert (result.end == result.cutoff + pd.Timedelta(days=28)).all()
    last = result[result.cutoff == cutoffs[2]].set_index("model")
    np.testing.assert_allclose(last.loc[["calendar", "half_sales84", "magnitude"], "forecast"], [2800, 3080, 3080])
    np.testing.assert_allclose(last.required, .2)
    assert last.loc["calendar", "daily_abs"] == 560


def test_corrections_without_enough_history_return_no_rows():
    dates = pd.date_range("2024-01-01", periods=5, freq="28D")
    x = pd.DataFrame({"sales_84": .1, "orders_84": .2}, index=dates)
    assert corrections(x, pd.Series(.1, index=dates), 365).empty
