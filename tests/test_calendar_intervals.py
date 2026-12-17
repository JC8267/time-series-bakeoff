import numpy as np
import pandas as pd

from run_calendar_intervals import intervals


def test_calendar_calibration_uses_adjusted_history_and_recent_errors():
    sales = pd.Series(100., index=pd.date_range("2023-01-01", "2026-12-14"))
    sales.loc[["2025-09-01", "2026-09-07"]] = 300
    sales.loc["2026-09-08"] = 110
    origins = pd.date_range("2026-06-03", periods=6, freq="28D")
    grid = pd.DataFrame({"cutoff": origins, "ds": origins + pd.Timedelta(days=1),
                         "actual": 100., "baseline": 90., "calendar": 80.})
    result = pd.concat(intervals(sales, grid, 1))
    row = result[(result.cutoff == origins[-1]) & (result.method == "calendar_adaptive")].iloc[0]
    assert row.windows == 5
    assert np.isclose(row.scale, .5 + .5 * (10 / 8600) / (20 / 80))
    assert np.isclose(row.p90, 80 + 20 * row.scale)


def test_unfinished_paths_and_future_sales_cannot_change_bounds():
    sales = pd.Series(100., index=pd.date_range("2023-01-01", "2026-12-14"))
    origins = pd.date_range("2026-01-01", periods=7, freq="28D")
    grid = pd.DataFrame({"cutoff": origins.repeat(56), "actual": 110., "baseline": 90., "calendar": 95.})
    grid["ds"] = grid.cutoff + pd.to_timedelta(np.tile(np.arange(1, 57), len(origins)), unit="D")
    cutoff = origins[-1]
    def snapshot():
        result = pd.concat(intervals(sales, grid, 56))
        return result[result.cutoff == cutoff].drop(columns="actual")
    before = snapshot()
    assert before.windows.eq(5).all()
    sales.loc[sales.index > cutoff] = 500
    grid.loc[grid.ds > cutoff, "actual"] = 500
    pd.testing.assert_frame_equal(before, snapshot())
