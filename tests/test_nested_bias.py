import numpy as np
import pandas as pd

from run_nested_bias import SETTINGS, evaluate, paths, select


def test_grid_and_activation():
    assert len(set(SETTINGS)) == len(SETTINGS) == 96
    point = np.ones(180)
    predictions = paths(point, -.05)
    np.testing.assert_allclose(predictions[SETTINGS.index((.05, .5, 84))][[0, 84]], [.975, .9875])
    np.testing.assert_allclose(predictions[SETTINGS.index((.05, 1., np.inf))], .95)
    np.testing.assert_array_equal(predictions[SETTINGS.index((.075, 1., 28))], point)


def test_selection_ignores_unfinished_windows_and_breaks_ties():
    ends = pd.date_range("2024-01-01", periods=10, freq="28D")
    errors = np.ones((10, 96))
    errors[8:, 0] = 100
    assert select(errors, ends, ends[6]) is None
    assert select(errors, ends, ends[7]) == 0
    assert SETTINGS[0] == (.10, .25, 28)
    assert select(errors, ends, ends[8]) == 1


def test_grid_average_is_the_mean_of_every_path_and_exactly_calendar_when_inactive():
    sales = pd.Series(100. + np.arange(1100) % 7 / 3, index=pd.date_range("2022-01-01", periods=1100))
    sales.iloc[-90:] *= 1.2
    origins = pd.date_range(end=sales.index[-29], periods=12, freq="28D")
    ds = [pd.date_range(c + pd.Timedelta(days=1), periods=28) for c in origins]
    grid = pd.DataFrame({"cutoff": origins.repeat(28), "ds": np.concatenate(ds)})
    grid["actual"], grid["calendar"] = sales.loc[grid.ds].to_numpy(), 100 / 3
    folds, choices, _ = evaluate(sales, grid, 28)
    assert set(folds.model) == {"calendar", "magnitude", "magnitude_decay", "nested", "grid_average"}
    average = folds[folds.model == "grid_average"].set_index("cutoff")
    gaps = choices[~choices.live].set_index("cutoff").gap
    assert gaps.abs().lt(.025).any() and gaps.abs().gt(.05).any()
    for cutoff, gap in gaps.items():
        expected = paths(np.full(28, 100 / 3), gap).mean(axis=0).sum()
        assert np.isclose(average.at[cutoff, "forecast"], expected, rtol=1e-12)
        if abs(gap) < .025:
            assert average.at[cutoff, "adjustment"] == 0
