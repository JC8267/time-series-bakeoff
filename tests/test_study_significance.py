import json

import numpy as np
import pandas as pd
import pytest

import study_significance as sig

DAY = pd.Timedelta(days=1)
FLAGS = ["bias", "holiday", "calendar", "intervals", "simulation", "interval-study"]


def studies(root, origins):
    """Tiny versions of every required file. The candidate halves the baseline's error."""
    def write(folder, name, frames):
        path = root / folder
        path.mkdir(exist_ok=True)
        pd.concat(frames).to_csv(path / name, index=False)

    points = [pd.DataFrame(dict(horizon=28, cutoff=origins, model=model, forecast=100. + error, actual=100.,
                                daily_abs=2. * error)) for model, error in [("calendar", 8.), ("nested", 4.)]]
    for name in ("folds", "nested_matched_folds", "nested_clean_folds", "nested_extended_folds"):
        write("bias", f"{name}.csv", points)
    write("calendar", "folds.csv", [pd.DataFrame(dict(model=model, wape=wape, bias=-wape / 2, horizon="4w", cutoff=origins,
                                                      frozen=True, end=origins + 28 * DAY))
                                    for model, wape in [("baseline", .08), ("calendar", .06)]])
    for folder, methods in [("intervals", ("adaptive", "calendar_adaptive")),
                            ("simulation", ("calendar_adaptive", "block7_centered"))]:
        bands = [pd.DataFrame(dict(horizon="28d", target=target, method=method, cutoff=origins, ds=origins + 28 * DAY,
                                   first_origin=origins - 112 * DAY, actual=100., p025=80., p10=90., p90=high, p975=120.))
                 for target in ("step", "total") for method, high in zip(methods, (95., 105.))]
        for grid in ("matched", "extended"):
            write(folder, f"{grid}_rows.csv", bands)


def arguments(root):
    folders = [part for name in FLAGS for part in (f"--{name}-dir", str(root / name))]
    return [*folders, "--output-dir", str(root / "out")]


def test_non_overlapping_counts_windows_across_gaps():
    origins = pd.date_range("2023-01-01", periods=8, freq="28D")
    assert sig.non_overlapping(origins, 28) == 8  # A window may start on the day another ends.
    assert sig.non_overlapping(origins, 29) == 4
    assert sig.non_overlapping(origins, 91) == 2
    assert sig.non_overlapping(origins[::-1], 365) == 1
    # Dropping the middle origins leaves one window on each side of the gap.
    assert sig.non_overlapping(origins[[0, 1, 6, 7]], 91) == 2
    assert sig.non_overlapping(origins[:0], 28) == 0


def test_2024_rule_covers_every_target_day():
    origin = pd.to_datetime(["2023-12-03", "2023-12-04", "2024-06-01", "2024-12-30", "2024-12-31", "2023-06-01"])
    end = origin + pd.to_timedelta([28, 28, 28, 28, 28, 730], unit="D")
    assert end[0] == pd.Timestamp("2023-12-31") and end[1] == pd.Timestamp("2024-01-01")
    # The window issued on December 31, 2024 first forecasts January 1, 2025.
    assert list(sig.touches_2024(origin, end)) == [False, True, True, True, False, True]


def test_interval_score_by_hand():
    # Inside scores the width. Ten below an 80% band adds 10 * 10, and one above a 95% band adds 40.
    assert sig.interval_score(np.array([100.]), 90., 110., 80) == 20
    assert sig.interval_score(np.array([80.]), 90., 110., 80) == pytest.approx(120)
    assert sig.interval_score(np.array([111.]), 90., 110., 95) == pytest.approx(60)


def test_bootstrap_uses_contiguous_blocks_and_repeats():
    counts = sig.block_counts(12, 4)
    assert counts.shape == (sig.DRAWS, 12) and (counts.sum(axis=1) == 12).all()
    # Circular blocks give every origin the same chance, including those at the ends.
    np.testing.assert_allclose(counts.mean(axis=0), 1, atol=.05)
    np.testing.assert_array_equal(sig.block_counts.__wrapped__(12, 4), counts)
    # A block as long as the sample always returns every origin once.
    assert (sig.block_counts(5, 5) == 1).all()


def test_interval_for_constant_and_noisy_differences():
    weight = np.linspace(50, 150, 40)
    np.testing.assert_allclose(sig.ratio_interval(-.02 * weight, weight, 4), -.02)
    noise = np.random.default_rng(1).normal(0, 1, 400)
    low, high = sig.ratio_interval(noise, np.ones(400), 1)
    # Independent errors should recover the usual 1.96 standard errors.
    assert high - low == pytest.approx(2 * 1.96 * noise.std() / 20, rel=.05)
    assert np.isnan(sig.ratio_interval(noise[:7], np.ones(7), 4)).all()
    assert np.isfinite(sig.ratio_interval(noise[:8], np.ones(8), 4)).all()


def test_report_orders_horizons_even_when_a_method_lacks_one():
    cells = [("a", "all", "180d", "1"), ("a", "all", "4w", "2"), ("b", "all", "28d", "3")]
    lines = sig.horizon_table(cells)
    assert lines[0] == "|  | Sample | 28d | 180d | 4w |"
    assert lines[2:4] == ["| a | all |  | 1 | 2 |", "| b | all | 3 |  |  |"]


def test_pairing_wins_and_samples():
    origins = pd.date_range("2023-01-02", periods=39, freq="28D")
    shared = dict(study="s", grid="g", horizon="28d", days=28, target="total", measure="total_error", baseline="old",
                  origin=origins, end=origins + 28 * DAY, weight=100.)
    in_2024 = sig.touches_2024(origins, origins + 28 * DAY)
    rows = pd.concat([pd.DataFrame(dict(shared, model="old", loss=10.)),
                      pd.DataFrame(dict(shared, model="new", loss=np.where(in_2024, 6., 10.))),
                      pd.DataFrame(dict(shared, model="late", loss=11.)).iloc[5:]])
    table = sig.compare(rows).set_index(["model", "sample"])
    # All of the gain sits in 2024, so nothing is left without it.
    assert table.at[("new", "all"), "difference_pp"] == pytest.approx(-4 * in_2024.mean())
    assert table.at[("new", "all"), "wins"] == table.at[("new", "all"), "changed"] == in_2024.sum()
    assert table.at[("new", "ex_2024"), "difference_pp"] == table.at[("new", "ex_2024"), "wins"] == 0
    assert table.at[("new", "ex_2024"), "origins"] == (~in_2024).sum()
    assert "differs from the baseline at only 0 origins" in table.at[("new", "ex_2024"), "warning"]
    # A model with fewer origins is compared on the shared ones.
    assert table.at[("late", "all"), "origins"] == 34 and table.at[("late", "all"), "difference_pp"] == pytest.approx(1)
    with pytest.raises(ValueError, match="duplicate"):
        sig.compare(pd.concat([rows, rows.iloc[:1]]))


def test_run_without_optional_files(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    studies(tmp_path, pd.date_range("2023-06-05", periods=30, freq="28D"))
    sig.main(arguments(tmp_path))
    printed = capsys.readouterr().out
    assert "extended_folds.csv: not found" in printed and "rows.csv: not found" in printed
    table = pd.read_csv(tmp_path / "out/comparisons.csv")
    assert set(table.study) == {"bias", "nested", "calendar", "calendar_intervals", "simulation"}
    bias = table[(table.study == "bias") & (table["sample"] == "all")].set_index("measure")
    np.testing.assert_allclose(bias.loc[["total_error", "daily_wape"], "difference_pp"], [-4, -8])
    # The wider band costs 10 in width and saves a miss of five at 10 per unit.
    scores = table[(table.study == "calendar_intervals") & (table["sample"] == "all") & (table.measure == "score_80")]
    np.testing.assert_allclose(scores.difference_pp, 10 - 50)
    assert not ((table.target == "total") & (table.measure == "score_95")).any()
    covered = pd.read_csv(tmp_path / "out/coverage.csv")
    assert set(covered[covered.target == "total"].level) == {80}
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    assert len(manifest["skipped"]) == 3 and len(manifest["inputs"]) == 9
    assert len(pd.read_csv(tmp_path / "experiments.csv")) == 1
    assert "blocks as independent" in (tmp_path / "out/report.md").read_text()


def test_optional_files_are_used_when_present(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    origins = pd.date_range("2023-06-05", periods=30, freq="28D")
    studies(tmp_path, origins)
    folds = pd.read_csv(tmp_path / "bias/folds.csv")
    folds.assign(clean=folds.cutoff >= "2024-01-01").to_csv(tmp_path / "bias/extended_folds.csv", index=False)
    rows = pd.read_csv(tmp_path / "simulation/matched_rows.csv").drop(columns=["ds", "first_origin"])
    (tmp_path / "holiday").mkdir()
    folds.to_csv(tmp_path / "holiday/folds.csv", index=False)
    (tmp_path / "interval-study").mkdir()
    rows.assign(method=rows.method.replace({"calendar_adaptive": "baseline"})).to_csv(
        tmp_path / "interval-study/rows.csv", index=False)
    sig.main(arguments(tmp_path))
    table = pd.read_csv(tmp_path / "out/comparisons.csv")
    sizes = table[(table.study == "bias") & (table["sample"] == "all") & (table.target == "total")].set_index("grid").origins
    assert sizes["extended"] == 30 and sizes["clean"] == (origins >= "2024-01-01").sum()
    assert {"interval_study", "holidays"} <= set(table.study)
    assert "## holidays, clean grid, daily_wape" in (tmp_path / "out/report.md").read_text()
    assert json.loads((tmp_path / "out/manifest.json").read_text())["skipped"] == []
