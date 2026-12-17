from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metrics import score_group
from run_bakeoff import add_conformal_intervals
from run_forecast_significance_tests import hac_standard_error, moving_block_bootstrap
from run_interval_coverage_backtest import add_rolling_intervals, coverage_for_run, quantiles_for_group


def build_preds(n_cutoffs: int, horizon: int = 3) -> pd.DataFrame:
    rows = []
    for c in range(n_cutoffs):
        cutoff = pd.Timestamp("2025-01-01") + pd.Timedelta(days=28 * c)
        for step in range(1, horizon + 1):
            rows.append(
                {
                    "unique_id": "total_sales",
                    "horizon": horizon,
                    "cutoff": cutoff,
                    "ds": cutoff + pd.Timedelta(days=step),
                    "horizon_step": step,
                    "actual": 100.0 + step,
                    "model_name": "model_a",
                    "forecast": 100.0,
                }
            )
    return pd.DataFrame(rows)


def test_conformal_calibration_cutoffs_get_no_intervals() -> None:
    preds = build_preds(n_cutoffs=6)

    out = add_conformal_intervals(preds)

    cutoffs = sorted(out["cutoff"].unique())
    calibration = out[out["cutoff"].isin(cutoffs[:2])]
    later = out[out["cutoff"].isin(cutoffs[2:])]
    assert calibration["p10"].isna().all()
    assert calibration["p50"].notna().all()
    assert later["p10"].notna().all()
    assert later["p975"].notna().all()


def test_conformal_residuals_come_from_earliest_cutoffs() -> None:
    preds = build_preds(n_cutoffs=6)
    cutoffs = sorted(preds["cutoff"].unique())
    # Distinct residuals per era: early cutoffs +10, later cutoffs +50.
    early = preds["cutoff"].isin(cutoffs[:2])
    preds.loc[early, "actual"] = preds.loc[early, "forecast"] + 10.0
    preds.loc[~early, "actual"] = preds.loc[~early, "forecast"] + 50.0

    out = add_conformal_intervals(preds)

    later = out[~out["cutoff"].isin(cutoffs[:2])]
    # All early residuals equal +10, so every quantile offset is +10.
    np.testing.assert_allclose(later["p90"] - later["forecast"], 10.0)
    np.testing.assert_allclose(later["p10"] - later["forecast"], 10.0)


def test_coverage_ignores_rows_without_intervals() -> None:
    group = pd.DataFrame(
        {
            "actual": [100.0, 100.0, 100.0, 100.0],
            "forecast": [100.0, 100.0, 100.0, 100.0],
            "p10": [90.0, 90.0, np.nan, np.nan],
            "p90": [110.0, 110.0, np.nan, np.nan],
            "p025": [80.0, 80.0, np.nan, np.nan],
            "p975": [120.0, 120.0, np.nan, np.nan],
        }
    )

    scores = score_group(group)

    assert scores["coverage_80"] == 1.0
    assert scores["coverage_95"] == 1.0


def test_hac_standard_error_handles_positive_autocorrelation() -> None:
    values = np.asarray([-0.02, -0.01, 0.0, 0.01, 0.02])

    se, long_run_var = hac_standard_error(values, max_lag=2)

    assert se >= 0.0
    assert long_run_var >= 0.0


def test_moving_block_bootstrap_preserves_sample_size() -> None:
    values = np.asarray([1.0, 2.0, 3.0, 4.0])

    means = moving_block_bootstrap(values, block_length=2, n_bootstrap=25, seed=7)

    assert len(means) == 25
    assert means.min() >= values.min()
    assert means.max() <= values.max()


def test_rolling_segment_intervals_use_prior_cutoffs_only() -> None:
    preds = build_preds(n_cutoffs=5, horizon=2)
    preds["model_name"] = "model_a"
    preds.loc[preds["cutoff"] < pd.Timestamp("2025-01-01") + pd.Timedelta(days=28 * 2), "actual"] = preds["forecast"] + 10.0
    preds.loc[preds["cutoff"] >= pd.Timestamp("2025-01-01") + pd.Timedelta(days=28 * 2), "actual"] = preds["forecast"] + 50.0

    out = add_rolling_intervals(preds, interval_windows=2, min_calibration_windows=2, mode="global")

    first_eval = out[out["cutoff"].eq(sorted(preds["cutoff"].unique())[2])]
    np.testing.assert_allclose(first_eval["p90"] - first_eval["forecast"], 10.0)


@pytest.mark.parametrize("mode", ["global", "segment", "shrunken"])
def test_rolling_intervals_require_completed_windows(mode):
    preds = build_preds(n_cutoffs=5, horizon=56)
    cutoff = preds["cutoff"].max()
    preds["actual"] = preds["forecast"] + 1
    preds.loc[preds["ds"] > cutoff, "actual"] += 1000
    out = add_rolling_intervals(preds, 2, 2, mode)

    assert out["cutoff"].min() == cutoff - pd.Timedelta(days=28)
    current = out[out["cutoff"].eq(cutoff)]
    assert len(current) == 56
    assert current["calibration_windows"].eq(2).all()
    np.testing.assert_allclose(current["p975"], 101)


@pytest.mark.parametrize("grain", ["daily", "weekly"])
def test_production_quantiles_ignore_unfinished_windows(tmp_path, grain):
    from run_production_forecast import residual_quantiles as daily
    from run_weekly_production_forecast import residual_quantiles as weekly

    preds = build_preds(3, 5)
    if grain == "weekly":
        preds["ds"] = preds["cutoff"] + pd.to_timedelta(preds["horizon_step"] * 7, unit="D")
    preds["model_name"] = "seasonal_naive_lag_364"
    cutoff = preds["ds"].iloc[9]
    preds["actual"] = preds["forecast"] + 2
    preds.loc[preds["cutoff"].eq(preds["cutoff"].max()), "actual"] += 500
    path = tmp_path / "grid.csv"
    preds.to_csv(path, index=False)
    if grain == "daily":
        qs = daily(path, 1, 5, as_of=cutoff)["seasonal_naive"]
    else:
        qs = weekly(path, "seasonal_naive_lag_364", 1, as_of=cutoff)
    np.testing.assert_allclose(qs["global"], 2)


def test_overlapping_grid_without_enough_history_has_no_coverage(tmp_path):
    preds = build_preds(5, horizon=56)
    preds.to_csv(tmp_path / "multifold_grid_predictions.csv", index=False)
    summary, segments = coverage_for_run("daily56", tmp_path, "model_a", "global", 8, 4, 30)
    assert summary.at[0, "eval_cutoffs"] == 0
    assert pd.isna(summary.at[0, "coverage_80"])
    assert segments.empty


def test_production_rejects_legacy_grid_with_revised_actuals(tmp_path):
    from run_production_forecast import residual_quantiles

    preds = build_preds(2)
    preds["model_name"] = "seasonal_naive_lag_364"
    path = tmp_path / "grid.csv"
    preds.to_csv(path, index=False)
    actuals = preds.set_index("ds")["actual"] + 1
    with pytest.raises(ValueError, match="sales snapshot"):
        residual_quantiles(path, 8, 3, as_of=actuals.index.max(), actuals=actuals)


def test_shrunken_quantiles_blend_segment_toward_global() -> None:
    calibration = pd.DataFrame(
        {
            "actual": [0.0, 0.0, 100.0, 100.0],
            "forecast": [0.0, 0.0, 0.0, 0.0],
            "seasonal_segment": ["rest_weeks", "rest_weeks", "holiday_weeks", "holiday_weeks"],
        }
    )

    out = quantiles_for_group(calibration, "shrunken", "holiday_weeks", shrinkage_k=2)

    global_qs = np.quantile(calibration["actual"].to_numpy(), [0.025, 0.10, 0.90, 0.975])
    segment_qs = np.asarray([100.0, 100.0, 100.0, 100.0])
    np.testing.assert_allclose(out, 0.5 * segment_qs + 0.5 * global_qs)


def test_shrunken_quantiles_use_global_when_segment_missing() -> None:
    calibration = pd.DataFrame(
        {
            "actual": [1.0, 2.0, 3.0],
            "forecast": [0.0, 0.0, 0.0],
            "seasonal_segment": ["rest_weeks", "rest_weeks", "rest_weeks"],
        }
    )

    out = quantiles_for_group(calibration, "shrunken", "holiday_weeks", shrinkage_k=30)

    np.testing.assert_allclose(out, np.quantile(calibration["actual"].to_numpy(), [0.025, 0.10, 0.90, 0.975]))


def test_shrunken_quantiles_k_boundaries() -> None:
    calibration = pd.DataFrame(
        {
            "actual": [1.0, 2.0, 10.0, 20.0],
            "forecast": [0.0, 0.0, 0.0, 0.0],
            "seasonal_segment": ["rest_weeks", "rest_weeks", "holiday_weeks", "holiday_weeks"],
        }
    )

    out = quantiles_for_group(calibration, "shrunken", "holiday_weeks", shrinkage_k=0)

    np.testing.assert_allclose(out, np.quantile([10.0, 20.0], [0.025, 0.10, 0.90, 0.975]))
    with pytest.raises(ValueError, match="non-negative"):
        quantiles_for_group(calibration, "shrunken", "holiday_weeks", shrinkage_k=-1)
