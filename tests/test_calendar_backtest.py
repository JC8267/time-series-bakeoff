import numpy as np
import pandas as pd

from run_calendar_backtest import calendar_forecast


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
