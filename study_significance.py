"""Score every study challenger against its baseline, with and without the 2024 sales shift.

Reads the per-origin results the studies already saved. Origins are 28 days apart
and windows run up to 365 days, so nearby origins repeat the same days.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_registry import append_experiment
from study_data import code_version, file_sha256

ORIGIN_DAYS = 28
DRAWS = 5_000
SEED = 20261222
FEW = 10  # Below this many periods or changed origins, a row carries a warning.
LEVELS = {80: ("p10", "p90"), 95: ("p025", "p975")}
KEYS = ["study", "grid", "horizon", "days", "target", "measure", "baseline"]
SAMPLES = ["all", "ex_2024"]
CAVEATS = [
    "Differences are candidate minus baseline in percentage points of actual sales. Negative favours the candidate.",
    f"Intervals come from {DRAWS:,} circular block bootstrap draws of the pooled ratio, with blocks as long as the forecast "
    "window. They treat separate blocks as independent, so errors that persist across blocks make them too narrow. At 28 "
    "days each origin is its own block, so one long shift such as 2024 counts as many separate periods.",
    "They do not protect candidates that were chosen or designed after seeing these results.",
    "`ex_2024` drops every window with a target day in 2024. Later forecasts still learned from 2024, so it removes "
    "the scores from that year and not its influence.",
    "Wins count only origins where the candidate and baseline differ. Periods are windows that do not overlap in time.",
    "95% results for cumulative totals are left out. They rest on at most eight past windows, too few to place a 95% limit.",
    "Extended grids include pandemic sales. The calendar study averages each origin's percentage error. The others pool "
    "errors over sales.",
]


def interval_score(actual, low, high, level):
    """Width plus a penalty for each unit of sales outside the band."""
    miss = np.maximum(low - actual, 0) + np.maximum(actual - high, 0)
    return high - low + 2 / (1 - level / 100) * miss


def base_rows(raw, study, grid, model, baseline):
    # The bias studies save horizons as day counts and the others as 28d or 4w.
    horizon = raw.horizon.astype(str).str.replace(r"^(\d+)$", r"\1d", regex=True)
    days = horizon.str[:-1].astype(int) * np.where(horizon.str[-1] == "w", 7, 1)
    return pd.DataFrame(dict(study=study, grid=grid, horizon=horizon, days=days, model=raw[model], baseline=baseline,
                             origin=raw.cutoff, end=raw.cutoff + pd.to_timedelta(days, unit="D")))


def point_rows(raw, study, grid):
    rows = base_rows(raw, study, grid, "model", "calendar")
    total = rows.assign(target="total", measure="total_error", loss=(raw.forecast - raw.actual).abs(), weight=raw.actual)
    return pd.concat([total, rows.assign(target="step", measure="daily_wape", loss=raw.daily_abs, weight=raw.actual)])


def calendar_rows(raw, grid):
    # Only percentages were saved, so origins count equally as in the study's own tables.
    rows = base_rows(raw, "calendar", grid, "model", "baseline").assign(weight=1.)
    step = np.where(rows.horizon.str.endswith("w"), "weekly_wape", "daily_wape")
    return pd.concat([rows.assign(target="total", measure="total_error", loss=raw.bias.abs()),
                      rows.assign(target="step", measure=step, loss=raw.wape)])


def interval_rows(raw, study, grid, baseline):
    raw = raw[raw.actual.notna()]
    rows = base_rows(raw, study, grid, "method", baseline).assign(target=raw.target, weight=raw.actual, observations=1)
    parts = []
    for level, (low, high) in LEVELS.items():
        part = rows.assign(measure=f"score_{level}", hits=raw.actual.between(raw[low], raw[high]).astype(int),
                           loss=interval_score(raw.actual, raw[low], raw[high], level))
        parts.append(part[part.target.eq("step") | (level == 80)])
    names = [*KEYS, "model", "origin", "end"]
    return pd.concat(parts).groupby(names, as_index=False, sort=False)[["loss", "weight", "hits", "observations"]].sum()


def load_studies(args):
    """One row per study, grid, horizon, target, measure, model and origin."""
    frames, used, skipped = [], [], []

    def read(folder, name, optional=False):
        path = Path(folder) / name
        if optional and not path.exists():
            skipped.append(path.as_posix())
            print(f"Skipped {path}: not found.")
            return None
        used.append(path)
        return pd.read_csv(path, parse_dates=["cutoff"])

    frames.append(point_rows(read(args.bias_dir, "folds.csv"), "bias", "matched"))
    extended = read(args.bias_dir, "extended_folds.csv", optional=True)
    if extended is not None:
        frames += [point_rows(extended, "bias", "extended"), point_rows(extended[extended.clean.astype(bool)], "bias", "clean")]
    for grid in ("matched", "clean", "extended"):
        frames.append(point_rows(read(args.bias_dir, f"nested_{grid}_folds.csv"), "nested", grid))

    holidays = read(args.holiday_dir, "folds.csv", optional=True)
    if holidays is not None:
        frames.append(point_rows(holidays, "holidays", "clean"))

    folds = read(args.calendar_dir, "folds.csv")
    end = pd.to_datetime(folds.end)
    # Same filter as run_calendar_backtest.py, which keeps lag years clear of the pandemic.
    clean = (end < "2020-01-01") | (folds.cutoff >= "2023-01-31")
    for grid, mask in [("frozen", folds.frozen.astype(bool)), ("clean", clean), ("extended", clean | ~clean)]:
        frames.append(calendar_rows(folds[mask], grid))

    for grid in ("matched", "extended"):
        frames.append(interval_rows(read(args.intervals_dir, f"{grid}_rows.csv"), "calendar_intervals", grid, "adaptive"))
    for grid in ("matched", "extended"):
        raw = read(args.simulation_dir, f"{grid}_rows.csv")
        frames.append(interval_rows(raw, "simulation", grid, "calendar_adaptive"))
    # Same filter as run_cumulative_simulation.py, applied to calibration windows too.
    clean = (pd.to_datetime(raw.ds) < "2020-01-01") | (pd.to_datetime(raw.first_origin) >= "2023-01-31")
    frames.append(interval_rows(raw[clean], "simulation", "clean", "calendar_adaptive"))
    raw = read(args.interval_study_dir, "rows.csv", optional=True)
    if raw is not None:
        frames.append(interval_rows(raw, "interval_study", "matched", "baseline"))
    return pd.concat(frames, ignore_index=True), used, skipped


def touches_2024(origin, end):
    """The first target day is the day after the origin."""
    return (origin < pd.Timestamp("2024-12-31")) & (end >= pd.Timestamp("2024-01-01"))


def non_overlapping(origins, days):
    """Most windows that fit without sharing a target day, taken in date order."""
    count, free = 0, pd.Timestamp.min
    for origin in sorted(origins):
        if origin >= free:
            count, free = count + 1, origin + pd.Timedelta(days=days)
    return count


@lru_cache(maxsize=None)
def block_counts(n, block):
    """How often each origin appears in each draw. Every candidate shares the same draws."""
    # Blocks follow the order of the scored origins, so they join the origins either side of a dropped year.
    starts = np.random.default_rng(SEED).integers(0, n, size=(DRAWS, math.ceil(n / block)))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(DRAWS, -1)[:, :n]
    return np.bincount((index + n * np.arange(DRAWS)[:, None]).ravel(), minlength=DRAWS * n).reshape(DRAWS, n)


def ratio_interval(difference, weight, block):
    """95% limits of the pooled loss difference over weight, or missing below two blocks."""
    if len(difference) < 2 * block:
        return np.nan, np.nan
    counts = block_counts(len(difference), block)
    return tuple(np.quantile(counts @ difference / (counts @ weight), [.025, .975]))


def paired(origin, loss, base, weight, days):
    n, block = len(origin), math.ceil(days / ORIGIN_DAYS)
    periods = non_overlapping(origin, days)
    difference = loss - base
    tolerance = 1e-9 * weight  # Ignore rounding when a rule leaves the forecast unchanged.
    changed = int((np.abs(difference) > tolerance).sum())
    low, high = ratio_interval(difference, weight, block)
    warnings = []
    if n == 0:
        warnings.append("no windows")
    else:
        if n < 2 * block:
            warnings.append("too few origins for an interval")
        if periods < FEW:
            warnings.append(f"only {periods} non-overlapping periods")
        if changed < FEW:
            warnings.append(f"differs from the baseline at only {changed} origins")
    total = weight.sum() if n else np.nan
    return dict(origins=n, non_overlapping=periods, block=block, baseline_loss=base.sum() / total,
                candidate_loss=loss.sum() / total, difference_pp=100 * difference.sum() / total,
                ci_low_pp=100 * low, ci_high_pp=100 * high, changed=changed,
                wins=int((difference < -tolerance).sum()), warning="; ".join(warnings))


def compare(rows):
    results = []
    for key, group in rows.groupby(KEYS, sort=False):
        labels = dict(zip(KEYS, key))
        # pivot also rejects duplicate origins, which would inflate the sample.
        losses = group.pivot(index="origin", columns="model", values="loss").sort_index()
        if labels["baseline"] not in losses:
            raise ValueError(f"{labels['study']} {labels['grid']} {labels['horizon']} has no {labels['baseline']} rows.")
        weight = group[group.model == labels["baseline"]].set_index("origin").weight.reindex(losses.index)
        kept = ~touches_2024(losses.index, losses.index + pd.Timedelta(days=labels["days"]))
        for model in losses.columns.drop(labels["baseline"]):
            both = losses[[model, labels["baseline"]]].notna().all(axis=1).to_numpy()
            for sample, mask in zip(SAMPLES, (both, both & kept)):
                part = losses[mask]
                results.append({**labels, "model": model, "sample": sample,
                                **paired(part.index, part[model].to_numpy(), part[labels["baseline"]].to_numpy(),
                                         weight[mask].to_numpy(), labels["days"])})
    return pd.DataFrame(results)


def coverage(rows):
    rows = rows[rows.measure.str.startswith("score")]
    results = []
    for sample in SAMPLES:
        part = rows if sample == "all" else rows[~touches_2024(rows.origin, rows.end)]
        for key, group in part.groupby([*KEYS, "model"], sort=False):
            labels = dict(zip([*KEYS, "model"], key))
            level = int(labels.pop("measure")[-2:])
            hits, observations = int(group.hits.sum()), int(group.observations.sum())
            results.append({**labels, "sample": sample, "level": level, "origins": len(group),
                            "non_overlapping": non_overlapping(group.origin, labels["days"]),
                            "hits": hits, "observations": observations, "rate": hits / observations})
    return pd.DataFrame(results)


def horizon_table(cells):
    """One row per label and sample, one column per horizon."""
    rows = {}
    for label, sample, horizon, text in cells:
        rows.setdefault((label, sample), {})[horizon] = text
    horizons = sorted({cell[2] for cell in cells}, key=lambda h: (h[-1], int(h[:-1])))  # Days, then weeks.
    lines = [["", "Sample", *horizons], ["---"] * (2 + len(horizons))]
    lines += [[*key, *(row.get(h, "") for h in horizons)] for key, row in rows.items()]
    return ["| " + " | ".join(line) + " |" for line in lines] + [""]


def comparison_cells(group):
    for row in group.itertuples():
        yield f"`{row.baseline}` loss", row.sample, row.horizon, f"{row.baseline_loss:.2%}" if row.origins else "none"
    for row in group.itertuples():
        yield "Origins (periods)", row.sample, row.horizon, f"{row.origins} ({row.non_overlapping})"
    for row in group.itertuples():
        text = "none"
        if row.origins:
            star = "*" if min(row.non_overlapping, row.changed) < FEW else ""
            limits = "no interval" if np.isnan(row.ci_low_pp) else f"{row.ci_low_pp:+.2f} to {row.ci_high_pp:+.2f}{star}"
            text = f"{row.difference_pp:+.2f} ({limits}) {row.wins}/{row.changed}"
        yield row.model, row.sample, row.horizon, text


def write_report(comparisons, covered, skipped, output_dir):
    lines = ["# Study significance", "", *(f"- {text}" for text in CAVEATS)]
    lines += [f"- Skipped, not found: `{path}`" for path in skipped]
    lines += ["", "Each cell shows the change in points, its 95% interval, and wins out of the origins where the two differ. "
              f"A star marks fewer than {FEW} non-overlapping periods or differing origins, where the interval is only a rough "
              "guide. Daily WAPE for the bias studies and total error for the calendar and holiday studies are in `comparisons.csv`.", ""]
    # One headline measure per point study keeps the report short.
    headline = np.where(comparisons.study.isin(["calendar", "holidays"]), comparisons.target == "step",
                        ~comparisons.study.isin(["bias", "nested"]) | (comparisons.target == "total"))
    names = ["study", "grid", "target", "measure"]
    for (study, grid, target, measure), group in comparisons[headline].groupby(names, sort=False):
        title = f"{target} {measure}" if measure.startswith("score") else measure
        lines += [f"## {study}, {grid} grid, {title}", "", *horizon_table(list(comparison_cells(group)))]

    lines += ["## Coverage", "", "Totals show covered origins. Daily and weekly steps show the share of dates covered.", ""]
    for (study, grid, target, level), group in covered.groupby(["study", "grid", "target", "level"], sort=False):
        cells = [(row.model, row.sample, row.horizon, f"{row.hits}/{row.origins}" if target == "total" else f"{row.rate:.1%}")
                 for row in group.sort_values(["model", "sample"], kind="stable").itertuples()]
        lines += [f"### {study}, {grid} grid, {target} {level}%", "", *horizon_table(cells)]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag, folder, text in [
        ("--bias-dir", "outputs_bias_backtest_20261217", "Bias and nested bias folds."),
        ("--holiday-dir", "outputs_holiday_backtest_20261222", "Holiday, recent-sales and model blend folds."),
        ("--calendar-dir", "outputs_calendar_backtest_20261217", "Calendar backtest folds."),
        ("--intervals-dir", "outputs_calendar_intervals_20261217", "Calendar interval rows."),
        ("--simulation-dir", "outputs_cumulative_simulation_20261217", "Cumulative simulation rows."),
        ("--interval-study-dir", "outputs_interval_study_20261215", "Interval study rows."),
        ("--output-dir", "outputs_study_significance", "Folder for the tables, report and manifest."),
    ]:
        parser.add_argument(flag, type=Path, default=Path(folder), help=text)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rows, used, skipped = load_studies(args)
    comparisons, covered = compare(rows), coverage(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparisons.to_csv(args.output_dir / "comparisons.csv", index=False)
    covered.to_csv(args.output_dir / "coverage.csv", index=False)
    write_report(comparisons, covered, skipped, args.output_dir)

    better = comparisons[comparisons.ci_high_pp < 0].groupby("sample").size().reindex(SAMPLES, fill_value=0)
    tested = comparisons[comparisons.ci_high_pp.notna()].groupby("sample").size().reindex(SAMPLES, fill_value=0)
    headline = "Intervals wholly below zero: " + ", ".join(f"{s} {better[s]}/{tested[s]}" for s in SAMPLES)
    now = datetime.now(timezone.utc)
    manifest = dict(run_id=now.strftime("%Y%m%dT%H%M%SZ"), created_at=now.isoformat(), script=Path(__file__).name,
                    code=code_version(), inputs={path.as_posix(): file_sha256(path) for path in used}, skipped=skipped,
                    arguments={key: str(value) for key, value in vars(args).items()}, draws=DRAWS, seed=SEED,
                    horizons=list(comparisons.horizon.unique()), models=sorted(rows.model.unique()),
                    outputs=["comparisons.csv", "coverage.csv", "report.md"], headline=headline, caveats=CAVEATS)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    append_experiment(args.output_dir, manifest["script"], manifest, headline)
    print(f"{len(comparisons)} comparisons. {headline}. See {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
