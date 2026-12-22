import numpy as np
import pandas as pd
import pytest

from run_calendar_backtest import calendar_forecast, roll


def test_roll_drops_unfinished_windows_and_checks_the_rest(tmp_path):
    dates = pd.date_range("2022-01-01", "2024-12-15")
    sales = pd.Series(100. + np.arange(len(dates)) % 11, index=dates)
    windows = []
    for cutoff in pd.date_range(end="2024-11-13", periods=3, freq="28D"):
        ds = pd.date_range(cutoff + pd.Timedelta(days=1), periods=28)
        windows.append(pd.DataFrame({"cutoff": cutoff, "ds": ds, "model_name": "seasonal_naive_lag_364",
                                     "forecast": sales.loc[ds - pd.Timedelta(days=364)].to_numpy(),
                                     "actual": sales.loc[ds].to_numpy()}))
    grid = pd.concat(windows, ignore_index=True)
    path = tmp_path / "outputs_multifold_28d_validation" / "multifold_grid_predictions.csv"
    path.parent.mkdir()
    grid.to_csv(path, index=False)
    full = roll(sales, 28, 1, tmp_path)
    assert full.cutoff.min() < pd.Timestamp("2023-02-01") and full[full.frozen].cutoff.nunique() == 3
    end = pd.Timestamp("2024-11-15")
    cut = roll(sales.loc[:end], 28, 1, tmp_path)
    pd.testing.assert_frame_equal(cut, full[full.cutoff + pd.Timedelta(days=28) <= end])
    assert cut[cut.frozen].cutoff.nunique() == 2
    grid.loc[0, "actual"] += 1
    grid.to_csv(path, index=False)
    with pytest.raises(AssertionError):
        roll(sales.loc[:end], 28, 1, tmp_path)


def test_labor_day_moves_once_and_preserves_two_weeks():
    history = pd.Series(100., index=pd.date_range("2025-01-01", "2026-08-26"))
    history.loc["2025-09-01"] = 300
    for days in (1, 7):
        result = calendar_forecast(history, 14 // days, days)
        assert result.baseline.sum() == result.calendar.sum()
        assert result.calendar.idxmax() == pd.Timestamp("2026-09-07" if days == 1 else "2026-09-09")
        assert result.baseline.idxmax() == pd.Timestamp("2026-08-31" if days == 1 else "2026-09-02")
        assert (result.calendar > 100 * days).sum() == 1


def test_fixed_effect_preserves_weekday_pattern():
    dates = pd.date_range("2024-01-01", "2026-07-01")
    history = pd.Series(100. + dates.dayofweek, index=dates)
    history.loc["2025-07-04"] -= 50
    result = calendar_forecast(history, 7, 1)
    assert result.calendar.loc["2026-07-03"] == 104
    assert result.calendar.loc["2026-07-04"] == 55
    assert result.calendar.sum() == result.baseline.sum()


def test_unavailable_source_falls_back_and_last_day_tiles():
    history = pd.Series(np.arange(730.) + 1, index=pd.date_range(end="2025-04-05", periods=730))
    result = calendar_forecast(history, 365, 1)
    assert result.baseline.iloc[-1] == result.baseline.iloc[0]
    assert result.calendar.iloc[-1] == result.baseline.iloc[-1]
    assert np.isfinite(result.to_numpy()).all()


def test_thanksgiving_week_includes_black_friday_and_cyber_monday():
    history = pd.Series(100., index=pd.date_range("2023-01-01", "2024-11-20"))
    history.loc["2023-11-24"] = 300
    history.loc["2023-11-27"] = 200
    result = calendar_forecast(history, 14, 1)
    assert result.calendar.loc["2024-11-29"] == 300
    assert result.calendar.loc["2024-12-02"] == 200
    assert result.calendar.sum() == result.baseline.sum()


def test_new_year_removes_displaced_effect_across_year_boundary():
    history = pd.Series(100., index=pd.date_range("2024-01-01", "2025-12-29"))
    history.loc["2025-01-01"] = 20
    result = calendar_forecast(history, 3, 1)
    assert result.calendar.loc["2025-12-31"] == 100
    assert result.calendar.loc["2026-01-01"] == 20
