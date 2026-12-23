"""Channel opening analysis v2: the v1 estimate plus the robustness checks from review.

Reuses the v1 model code unchanged; the current source is dc_proper.csv.
Added: method range, pre-opening placebo, same-season backtests, June 3 training cutoff,
105-day cumulative-error validation, period run-rates, and a model-free year-over-year check.
"""
import analyze_dc1130_channels as v1  # first: sets thread/offline env vars before model imports

from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_prophet_timesfm_benchmark import load_timesfm

base = v1.base
OUT = base.ROOT / "outputs_dc1130" / "created_channels_v2"
V1_SUMMARY = base.ROOT / "outputs_dc1130" / "created_channels" / "selected_channel_summary.csv"
DAY = pd.Timedelta(days=1)
PRIMARY_END = v1.SOFT - DAY            # 2026-04-06, as in v1
ALT_END = pd.Timestamp("2026-06-03")   # last day before material soft-opening Store sales
SEASON_SHIFTS = (371, 735)             # 53 and 105 weeks: weekday- and Labor-Day-aligned
YOY_SHIFT = 371
WINDOWS = {
    "pre_opening_placebo": ("2026-04-07", "2026-06-03"),
    "soft_opening": ("2026-06-04", "2026-06-17"),
    "formal_opening": ("2026-06-18", "2026-09-30"),
    "jun18_jul31": ("2026-06-18", "2026-07-31"),
    "aug01_sep06": ("2026-08-01", "2026-09-06"),
    "sep07_sep30": ("2026-09-07", "2026-09-30"),
}
STORE_1130 = ("1130", "Store")


def design(train_end):
    first = train_end + DAY
    gap = (base.OPEN - first).days
    return first, gap, gap + v1.POST_DAYS


def keyed(by_key):
    return np.column_stack([by_key[k] for k in v1.KEYS])


def with_selected(preds, winners, horizon):
    for name, chosen in winners.items():
        preds[name] = {k: preds[chosen[k]][k] if k in chosen else np.zeros(horizon) for k in v1.KEYS}
    return preds


def validate(panel, full_dates, train_end, tfm):
    """v1 gap-matched folds, also recording errors over the placebo-length lead window."""
    first, gap, horizon = design(train_end)
    early = max(0, (ALT_END - first).days + 1)
    rows, residuals = [], {}
    for fold, i in enumerate((2, 1, 0)):
        end = first - DAY - pd.Timedelta(days=horizon * i)
        dates = pd.date_range(end - pd.Timedelta(days=horizon - 1), end)
        train = full_dates[full_dates < dates.min()]
        for method, by_key in v1.all_predictions(panel, train, dates, tfm).items():
            for k in v1.MODELED:
                y, p = panel.loc[dates, k].to_numpy(), by_key[k]
                e = y - p
                residuals.setdefault((method, k), []).append(e[gap:])
                rows.append(dict(method=method, market=k[0], channel=k[1], fold=fold,
                    training_end=str(train.max().date()), score_start=str(dates[gap].date()), score_end=str(end.date()),
                    gap_days=gap, scored_days=horizon - gap,
                    wape=float(np.abs(e[gap:]).sum() / np.abs(y[gap:]).sum()),
                    bias_pct=float((p[gap:].sum() - y[gap:].sum()) / np.abs(y[gap:]).sum()),
                    cumulative_error=float(e[gap:].sum()), actual=float(y[gap:].sum()),
                    early_days=early, early_error=float(e[:early].sum()), early_actual=float(y[:early].sum())))
        print(f"Validated cutoff {train_end.date()} fold {fold} ending {end.date()}", flush=True)
    return pd.DataFrame(rows), {k: np.concatenate(v) for k, v in residuals.items()}


def rank_and_select(validation):
    ranking = validation.groupby(["market", "channel", "method"]).agg(
        mean_wape=("wape", "mean"), mean_abs_bias=("bias_pct", lambda x: x.abs().mean()),
        mean_abs_cumulative_error=("cumulative_error", lambda x: x.abs().mean())).reset_index()
    # Standalone TimesFM has no contemporaneous control; benchmark only, as in v1.
    eligible = ranking[ranking.method != "timesfm_2_5"]
    pick = lambda order: eligible.sort_values(order).groupby(["market", "channel"]).first().method.to_dict()
    return ranking, {"selected": pick(["mean_wape", "mean_abs_bias"]),
                     "selected_by_window_bias": pick(["mean_abs_bias", "mean_wape"])}


def selected_validation(validation, winners):
    """Validation rows for each selection rule, so rules can be scored like methods."""
    parts = [validation]
    for name, chosen in winners.items():
        for k, method in chosen.items():
            rows = validation[(validation.method == method) & (validation.market == k[0]) & (validation.channel == k[1])]
            parts.append(rows.assign(method=name))
    return pd.concat(parts, ignore_index=True)


def fold_group_errors(validation):
    """105-day cumulative errors (actual minus forecast) summed to the reported groups."""
    rows = []
    for (method, fold), g in validation.groupby(["method", "fold"]):
        g = g.set_index(["market", "channel"])
        vec = lambda col: np.array([g[col].get(k, 0.0) for k in v1.KEYS])
        err, act = v1.aggregate(vec("cumulative_error")), v1.aggregate(vec("actual"))
        early_err, early_act = v1.aggregate(vec("early_error")), v1.aggregate(vec("early_actual"))
        for (m, ch), e in err.items():
            if (m, ch) == STORE_1130:
                continue
            rows.append(dict(method=method, fold=fold, score_start=g.score_start.iloc[0], score_end=g.score_end.iloc[0],
                             market=m, channel=ch, cumulative_error=float(e),
                             error_pct_of_forecast=float(e / (act[(m, ch)] - e)),
                             early_error=float(early_err[(m, ch)]),
                             early_error_pct_of_forecast=float(early_err[(m, ch)] / (early_act[(m, ch)] - early_err[(m, ch)]))
                             if early_act[(m, ch)] else np.nan))
    return pd.DataFrame(rows)


def estimate(panel, full_dates, train_end, tfm, residuals, winners, periods, blocks=(7, 14)):
    """v1 estimation: fit before train_end, rolling-fold bias correction, joint block bootstrap."""
    first, gap, horizon = design(train_end)
    dates = pd.date_range(first, base.END)
    preds = with_selected(v1.all_predictions(panel, full_dates[full_dates <= train_end], dates, tfm), winners, horizon)
    actual = panel.loc[dates, v1.KEYS].to_numpy()
    summaries, daily = [], []
    for method, by_key in preds.items():
        raw_cf = keyed(by_key)
        rr = np.column_stack([residuals[(winners[method][k] if method in winners else method, k)]
                              if k in v1.MODELED else np.zeros(3 * v1.POST_DAYS) for k in v1.KEYS])
        mean_error = rr.mean(axis=0)
        cf = raw_cf + mean_error
        assert np.isfinite(cf).all() and (cf >= 0).all(), method
        for period, start in periods.items():
            n = len(dates) - start
            observed = actual[start:].sum(axis=0)
            effect = observed - cf[start:].sum(axis=0)
            points, raw_points = v1.aggregate(effect), v1.aggregate(observed - raw_cf[start:].sum(axis=0))
            oa, ca = v1.aggregate(observed), v1.aggregate(cf[start:].sum(axis=0))
            for block in blocks:
                draws = effect - (base.bootstrap_errors(rr, n, block, fold_days=v1.POST_DAYS) - mean_error * n)
                groups = v1.aggregate(draws)
                for (m, ch), value in points.items():
                    lo, hi = np.quantile(groups[(m, ch)], [.05, .95])
                    summaries.append(dict(method=method, period=period, block_days=block, market=m, channel=ch,
                        actual=float(oa[(m, ch)]), counterfactual=float(ca[(m, ch)]), effect=float(value),
                        p05=float(lo), p95=float(hi), raw_model_effect=float(raw_points[(m, ch)]),
                        probability_negative=float((groups[(m, ch)] < 0).mean())))
        for j, (m, ch) in enumerate(v1.KEYS):
            daily.append(pd.DataFrame(dict(method=method, date=dates, market=m, channel=ch, control=base.PAIRS[m],
                actual=actual[:, j], counterfactual=cf[:, j], effect=actual[:, j] - cf[:, j],
                raw_counterfactual=raw_cf[:, j], raw_effect=actual[:, j] - raw_cf[:, j])))
    return pd.DataFrame(summaries), pd.concat(daily, ignore_index=True)


def window_effects(daily):
    """Observed-minus-baseline by calendar window, raw and bias-corrected, summed to groups."""
    rows = []
    for method, g in daily.groupby("method"):
        for name, (a, b) in WINDOWS.items():
            w = g[(g.date >= a) & (g.date <= b)]
            if w.empty:
                continue
            sums = w.groupby(["market", "channel"])[["actual", "counterfactual", "raw_counterfactual"]].sum()
            agg = {col: v1.aggregate(np.array([sums.loc[k, col] for k in v1.KEYS])) for col in sums}
            days = w.date.nunique()
            for (m, ch), act in agg["actual"].items():
                cf, raw = agg["counterfactual"][(m, ch)], agg["raw_counterfactual"][(m, ch)]
                rows.append(dict(method=method, window=name, start=a, end=b, days=days, market=m, channel=ch,
                    actual=float(act), counterfactual=float(cf), effect=float(act - cf),
                    effect_per_day=float((act - cf) / days), effect_pct=float((act - cf) / cf) if cf else np.nan,
                    raw_effect=float(act - raw), raw_effect_pct=float((act - raw) / raw) if raw else np.nan))
    return pd.DataFrame(rows)


def season_backtests(panel, full_dates, tfm, winners):
    """Same origin, gap, horizon, and calendar windows as the 2026 analysis, one and two years earlier."""
    first, gap, horizon = design(PRIMARY_END)
    offsets = {name: ((pd.Timestamp(a) - first).days, (pd.Timestamp(b) - first).days + 1) for name, (a, b) in WINDOWS.items()}
    rows = []
    for shift in SEASON_SHIFTS:
        dates = pd.date_range(first - pd.Timedelta(days=shift), periods=horizon)
        train = full_dates[full_dates < dates.min()]
        preds = with_selected(v1.all_predictions(panel, train, dates, tfm), winners, horizon)
        actual = panel.loc[dates, v1.KEYS].to_numpy()
        for method, by_key in preds.items():
            p = keyed(by_key)
            for name, (s, e) in offsets.items():
                err = v1.aggregate((actual[s:e] - p[s:e]).sum(axis=0))
                pred = v1.aggregate(p[s:e].sum(axis=0))
                for (m, ch), value in err.items():
                    if (m, ch) == STORE_1130:
                        continue
                    rows.append(dict(backtest_year=dates[gap].year, shift_days=shift, training_end=str(train.max().date()),
                        method=method, window=name, start=str(dates[s].date()), end=str(dates[e - 1].date()),
                        market=m, channel=ch, predicted=float(pred[(m, ch)]), error=float(value),
                        error_pct_of_forecast=float(value / pred[(m, ch)])))
        print(f"Season-aligned backtest trained through {train.max().date()}", flush=True)
    return pd.DataFrame(rows)


def yoy_check(panel):
    """Model-free ratio difference-in-differences against the 53-week-earlier window."""
    def window(a, b):
        d = pd.date_range(a, b)
        prior = d - pd.Timedelta(days=YOY_SHIFT)
        act = np.array([panel.loc[d, k].sum() for k in v1.KEYS])
        cf = np.array([0.0 if k == STORE_1130 else panel.loc[prior, k].sum() * panel.loc[d, (base.PAIRS[k[0]], k[1])].sum()
                       / panel.loc[prior, (base.PAIRS[k[0]], k[1])].sum() for k in v1.KEYS])
        return prior, act, cf

    _, act, cf = window(*WINDOWS["pre_opening_placebo"])
    # Each series' pre-opening gap to its year-earlier baseline, carried forward as a relative trend.
    ratios = np.where(cf > 0, act / np.where(cf > 0, cf, 1), 1.0)
    rows = []
    for name, (a, b) in WINDOWS.items():
        prior, act, cf = window(a, b)
        for label, baseline in [("yoy_did", cf), ("yoy_did_pretrend_adjusted", cf * ratios)]:
            if label.endswith("adjusted") and name in ("pre_opening_placebo", "soft_opening"):
                continue
            A, C = v1.aggregate(act), v1.aggregate(baseline)
            for (m, ch), value in A.items():
                rows.append(dict(method=label, window=name, start=a, end=b, prior_start=str(prior.min().date()),
                                 prior_end=str(prior.max().date()), market=m, channel=ch, actual=float(value),
                                 counterfactual=float(C[(m, ch)]), effect=float(value - C[(m, ch)]),
                                 effect_pct=float((value - C[(m, ch)]) / C[(m, ch)]) if C[(m, ch)] else np.nan))
    return pd.DataFrame(rows)


def sensitivity_table(summary, season, alt_summary, yoy, winners):
    """One row per estimate of the formal-opening effect, most-defended first."""
    groups = ["1130", "411", "168", "nearby_combined", "net_local"]
    rows = []

    def add(scenario, note, effects, intervals=None):
        row = dict(scenario=scenario, note=note, **{f"{g}_total": float(effects[g]) for g in groups})
        for g in ("nearby_combined", "net_local"):
            row[f"{g}_p05"], row[f"{g}_p95"] = intervals[g] if intervals else (np.nan, np.nan)
        rows.append(row)

    def from_summary(s, method, column="effect"):
        t = s[(s.method == method) & (s.period == "formal_opening") & (s.block_days == 7) & (s.channel == "Total")].set_index("market")
        return t[column], {g: (t.loc[g, "p05"], t.loc[g, "p95"]) for g in ("nearby_combined", "net_local")}

    eff, ci = from_summary(summary, "selected")
    add("selected (v1 primary)", "WAPE-selected per channel; rolling-fold bias correction", eff, ci)
    add("selected, no bias correction", "raw model baseline", from_summary(summary, "selected", "raw_model_effect")[0])
    # Same-season correction: subtract the mean Jun 18-Sep 30 backtest error of each selected channel model.
    t = summary[(summary.method == "selected") & (summary.period == "formal_opening") & (summary.block_days == 7)]
    raw = np.array([t.set_index(["market", "channel"]).raw_model_effect[k] for k in v1.KEYS])
    s = season[(season.method == "selected") & (season.window == "formal_opening")].groupby(["market", "channel"]).error.mean()
    corrected = v1.aggregate(raw - np.array([s.get(k, 0.0) for k in v1.KEYS]))
    add("selected, same-season bias correction", "mean error of the two Jun 18-Sep 30 backtests replaces rolling-fold mean",
        {g: corrected[(g, "Total")] for g in groups})
    eff, ci = from_summary(summary, "selected_by_window_bias")
    add("selected by 105-day bias", "per channel lowest mean |window bias|; " +
        ", ".join(f"{m} {c}: {v}" for (m, c), v in winners["selected_by_window_bias"].items()), eff, ci)
    eff, ci = from_summary(alt_summary, "selected")
    add("training through June 3", "own gap-matched folds (14-day gap); treats Apr 7-Jun 3 as pre-treatment", eff, ci)
    for method in list(v1.FIXED) + base.METHODS + ["timesfm_2_5", "timesfm_control_residual"]:
        eff, ci = from_summary(summary, method)
        add(f"single method: {method}", "same method for every channel", eff, ci)
    for label, note in [("yoy_did", "model-free; year-earlier window x control growth"),
                        ("yoy_did_pretrend_adjusted", "model-free; also scales by each series' Apr 7-Jun 3 gap to its year-earlier baseline")]:
        t = yoy[(yoy.method == label) & (yoy.window == "formal_opening") & (yoy.channel == "Total")].set_index("market").effect
        add(label, note, t)
    return pd.DataFrame(rows)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=base.ROOT / "dc_proper.csv")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    v1.SOURCE = args.source.resolve()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cutoff_jun03").mkdir(exist_ok=True)
    raw = pd.read_csv(v1.SOURCE, dtype={"sub_market_no": str}, parse_dates=["transaction_date"])
    assert not raw.isna().any().any() and not raw.duplicated(["transaction_date", "sub_market_no", "sales_channel"]).any()
    full_dates = pd.date_range(raw.transaction_date.min(), base.END)
    panel = raw.pivot(index="transaction_date", columns=["sub_market_no", "sales_channel"], values="sales").reindex(full_dates).fillna(0)
    first_store_sale = raw[(raw.sub_market_no == "1130") & (raw.sales_channel == "Store") & (raw.sales > 0)].transaction_date.min()
    assert first_store_sale == v1.SOFT and design(PRIMARY_END)[1:] == (72, 177) and design(ALT_END)[1:] == (14, 119)
    print("Loading cached TimesFM 2.5", flush=True)
    tfm = load_timesfm(v1.CONTEXT, 192)

    # Primary design, identical to v1, plus diagnostics.
    validation, residuals = validate(panel, full_dates, PRIMARY_END, tfm)
    ranking, winners = rank_and_select(validation)
    validation.to_csv(OUT / "validation.csv", index=False)
    ranking.to_csv(OUT / "method_ranking.csv", index=False)
    fold_group_errors(selected_validation(validation, winners)).to_csv(OUT / "fold_cumulative_errors.csv", index=False)
    summary, daily = estimate(panel, full_dates, PRIMARY_END, tfm, residuals, winners,
                              {"formal_opening": 72, "including_soft_opening": 0})
    summary.to_csv(OUT / "impact_intervals.csv", index=False)
    daily.to_csv(OUT / "daily_counterfactuals.csv", index=False)
    selected = summary[(summary.method == "selected") & (summary.period == "formal_opening") & (summary.block_days == 7)]
    selected.to_csv(OUT / "selected_channel_summary.csv", index=False)
    window_effects(daily).to_csv(OUT / "window_effects.csv", index=False)

    season = season_backtests(panel, full_dates, tfm, winners)
    season.to_csv(OUT / "season_aligned_backtests.csv", index=False)
    yoy = yoy_check(panel)
    yoy.to_csv(OUT / "yoy_did_check.csv", index=False)

    # Sensitivity: training through June 3 with its own gap-matched validation.
    alt_validation, alt_residuals = validate(panel, full_dates, ALT_END, tfm)
    alt_ranking, alt_winners = rank_and_select(alt_validation)
    alt_summary, _ = estimate(panel, full_dates, ALT_END, tfm, alt_residuals, {"selected": alt_winners["selected"]},
                              {"formal_opening": 14})
    alt_validation.to_csv(OUT / "cutoff_jun03" / "validation.csv", index=False)
    alt_ranking.to_csv(OUT / "cutoff_jun03" / "method_ranking.csv", index=False)
    alt_summary.to_csv(OUT / "cutoff_jun03" / "impact_intervals.csv", index=False)

    sensitivity = sensitivity_table(summary, season, alt_summary, yoy, winners)
    sensitivity.to_csv(OUT / "sensitivity_summary.csv", index=False)

    # Reproduction is meaningful only when both runs use the same source snapshot.
    source_hash = hashlib.sha256(v1.SOURCE.read_bytes()).hexdigest()
    v1_meta = json.loads(V1_SUMMARY.with_name("manifest.json").read_text())
    comparable = source_hash == v1_meta["source_sha256"]
    diff = None
    if comparable:
        v1_selected = pd.read_csv(V1_SUMMARY, dtype={"market": str})
        diff = float(np.abs(selected[["effect", "p05", "p95"]].to_numpy() - v1_selected[["effect", "p05", "p95"]].to_numpy()).max())
    for _, g in summary.groupby(["method", "period", "block_days"]):
        g = g.set_index(["market", "channel"])
        for m in list(base.PAIRS) + ["nearby_combined", "net_local"]:
            assert np.isclose(g.loc[(m, "Total"), "effect"], g.loc[(m, "Store"), "effect"] + g.loc[(m, "Online"), "effect"])
        assert g.loc[STORE_1130, "counterfactual"] == 0
    assert (summary.p05 <= summary.p95).all() and (alt_summary.p05 <= alt_summary.p95).all()

    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), version=2, source=v1.SOURCE.name,
        source_sha256=source_hash, sales_basis="Created sales; user-filtered Online exclusions in dc_proper.csv" if v1.SOURCE.name == "dc_proper.csv" else "Created sales",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        v1_script_sha256=hashlib.sha256(Path(v1.__file__).read_bytes()).hexdigest(),
        v1_comparison_source_matches=comparable,
        reproduces_v1_selected_summary=diff < 1e-3 if comparable else None, max_abs_difference_vs_v1=diff,
        primary_train_end=str(PRIMARY_END.date()), alt_train_end=str(ALT_END.date()),
        opening=str(base.OPEN.date()), cutoff=str(base.END.date()), control_pairs=base.PAIRS,
        selected_models={name: [dict(market=m, channel=c, method=v) for (m, c), v in w.items()] for name, w in winners.items()},
        alt_selected_models=[dict(market=m, channel=c, method=v) for (m, c), v in alt_winners["selected"].items()],
        season_backtest_shifts_days=list(SEASON_SHIFTS), yoy_shift_days=YOY_SHIFT, windows=WINDOWS,
        timesfm_revision=(Path.home() / ".cache/huggingface/hub/models--google--timesfm-2.5-200m-pytorch/refs/main").read_text().strip(),
        ci_level=.90, sims=10000, blocks=[7, 14],
        source_max_date=str(raw.transaction_date.max().date()),
        excluded_after_cutoff_rows=int((raw.transaction_date > base.END).sum()),
        notes="v1 outputs untouched. Original v1 reproduction is checked only for identical source snapshots. Diagnostics are predictive and accounting checks, not causal identification.")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Max |difference| vs v1 selected summary: {diff:.6f}" if comparable else "Original v1 uses a different source snapshot; reproduction comparison is not applicable.")
    print(sensitivity.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
