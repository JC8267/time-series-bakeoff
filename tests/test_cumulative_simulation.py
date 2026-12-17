import numpy as np
import pandas as pd

from run_cumulative_simulation import block_totals, simulate


def test_blocks_preserve_contiguous_days_and_partial_final_block():
    paths = np.array([[1., 2., 4., 8.], [10., 20., 40., 80.]])
    draws = block_totals(paths, 3, np.random.default_rng(1))
    valid = np.add.outer([7, 14, 70, 140], paths.ravel())
    assert np.isin(draws, valid).all()
    np.testing.assert_array_equal(draws, block_totals(paths, 3, np.random.default_rng(1)))


def test_whole_paths_keep_offsetting_errors_together():
    point = np.full(28, 10.)
    forecasts = np.full((4, 28), 20.)
    actual = forecasts + np.tile([5., -5.], (4, 14))
    bounds = simulate(point, forecasts, actual, 1.)
    np.testing.assert_allclose(bounds["path_signed"], 280.)
    assert bounds["block7_centered"][0] < 280 < bounds["block7_centered"][-1]


def test_signed_paths_allow_bias_without_shifting_centered_interval():
    point = np.full(28, 10.)
    f = np.full((4, 28), 20.)
    bounds = simulate(point, f, f + 2, .5)
    np.testing.assert_allclose(bounds["path_signed"], 294.)
    np.testing.assert_allclose(bounds["calendar_adaptive"], [266, 266, 294, 294])
    for values in bounds.values():
        assert min(values) >= 0 and (np.diff(values) >= 0).all()


def test_persistent_percentage_error_does_not_create_daily_noise():
    forecasts = np.tile(np.arange(1., 29.), (4, 1))
    bias = np.array([-.2, -.1, .1, .2])
    actual = forecasts * (1 + bias[:, None])
    result = simulate(forecasts[0], forecasts, actual, 1.)
    expected = forecasts[0].sum() * np.array([.8, .8, 1.2, 1.2])
    np.testing.assert_allclose(result["two_component_centered"], expected)
    np.testing.assert_allclose(result["two_component_signed"], expected)


def test_two_component_retains_volatility_with_zero_total_error():
    f = np.full((4, 28), 20.)
    actual = f + np.tile([5., -5.], (4, 14))
    result = simulate(f[0], f, actual, 1.)
    bounds = result["two_component_centered"]
    assert bounds[0] < f[0].sum() < bounds[-1]
    np.testing.assert_array_equal(bounds, simulate(f[0], f, actual, 1.)["two_component_centered"])
