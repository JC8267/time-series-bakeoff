"""Historical opening impact; reuse the San Marcos predictors, never fit on post-event sales."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "new_opening_incremental" / "scripts"))
import incremental_sales_analysis as reference

OUT = ROOT / "outputs_dc1130"
OPEN = pd.Timestamp("2026-06-18")
SOFT = pd.Timestamp("2026-04-08")
END = pd.Timestamp("2026-09-30")
PAIRS = {"1130": "569", "411": "154", "168": "028"}
METHODS = reference.MODEL_NAMES + ["ratio_recent90", "seasonal_control_adjusted"]


def predict(method, y, c, train, dates):
    if method in ("did_ratio", "ratio_recent90"):
        use = train[-90:] if method == "ratio_recent90" else train
        return reference.ratio_predict(y.loc[use], c.loc[use], c.loc[dates])
    if method == "seasonal_control_adjusted":
        lag = dates - pd.Timedelta(days=364)
        # Contemporaneous control growth preserves the target's prior-year seasonality.
        smooth = c.rolling(7, min_periods=7).sum()
        return y.loc[lag].to_numpy() * smooth.loc[dates].to_numpy() / smooth.loc[lag].to_numpy()
    fn = reference.ridge_predict if method == "ridge_control" else reference.tabular_predict
    kw = {} if method == "ridge_control" else {"model_name": method}
    return fn(train, y.loc[train], dates, origin=train.min(),
              control_train=c.loc[train], control_pred=c.loc[dates], **kw)


def bootstrap_errors(residuals, n, block, seed=1130, sims=10000, fold_days=91):
    """Synchronized multivariate blocks + resampled persistent fold bias."""
    rng = np.random.default_rng(seed)
    a = np.asarray(residuals)
    assert a.shape[0] == 3 * fold_days and np.isfinite(a).all()
    fold_means = a.reshape(3, fold_days, -1).mean(axis=1)
    centered = a - np.repeat(fold_means, fold_days, axis=0)
    # Sample inside a fold so no artificial join between validation windows enters a block.
    starts = (rng.integers(0, 3, (sims, int(np.ceil(n / block)))) * fold_days
              + rng.integers(0, fold_days - block + 1, (sims, int(np.ceil(n / block)))))
    idx = (starts[..., None] + np.arange(block)).reshape(sims, -1)[:, :n]
    return centered[idx].sum(axis=1) + n * fold_means[rng.integers(0, 3, sims)]


def main():
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(ROOT / "dc_data.csv", dtype={"sub_market_no": str},
                      parse_dates=["transaction_date"])
    assert not raw.isna().any().any()
    assert not raw.duplicated(["transaction_date", "sub_market_no", "sales_channel"]).any()
    dates = pd.date_range(raw.transaction_date.min(), END)
    pivot = raw.pivot(index="transaction_date", columns=["sub_market_no", "sales_channel"], values="sales").reindex(dates)
    missing = pivot.isna().stack([0, 1], future_stack=True)
    missing[missing].rename("missing").reset_index().to_csv(OUT / "missing_records.csv", index=False)
    # Absent Store rows are assumed no transactions; preserve and audit every such date.
    pivot = pivot.fillna(0)
    ys = {m: pivot[(m, "Online")] if m == "1130" else pivot[m].sum(axis=1) for m in PAIRS}
    controls = {m: pivot[c].sum(axis=1) for m, c in PAIRS.items()}
    actual = pd.DataFrame({m: pivot[m].sum(axis=1) for m in PAIRS})
    actual.to_csv(OUT / "actual_daily_sales.csv", index_label="date")
    val_rows, res = [], {}
    fold_ends = [SOFT - pd.Timedelta(days=1 + 91 * i) for i in (2, 1, 0)]
    for m in PAIRS:
        for method in METHODS:
            chunks = []
            for fold, end in enumerate(fold_ends):
                vd = pd.date_range(end - pd.Timedelta(days=90), end)
                train = dates[dates < vd.min()]
                p = predict(method, ys[m], controls[m], train, vd)
                e = ys[m].loc[vd].to_numpy() - p
                chunks.append(pd.Series(e, index=vd))
                val_rows.append(dict(market=m, method=method, fold=fold,
                                     start=str(vd.min().date()), end=str(end.date()),
                                     wape=reference.wmape(ys[m].loc[vd], p),
                                     bias_pct=float((p.sum()-ys[m].loc[vd].sum()) / ys[m].loc[vd].sum()),
                                     cumulative_error=float(e.sum())))
            res[(m, method)] = pd.concat(chunks)
        print("Validated", m, flush=True)
    validation = pd.DataFrame(val_rows)
    validation.to_csv(OUT / "validation.csv", index=False)
    ranking = validation.groupby(["market", "method"]).agg(mean_wape=("wape", "mean"),
                  mean_abs_bias=("bias_pct", lambda x: x.abs().mean())).reset_index()
    winners = ranking.sort_values(["mean_wape", "mean_abs_bias"]).groupby("market").first()["method"].to_dict()
    ranking.to_csv(OUT / "method_ranking.csv", index=False)
    daily, summary = [], []
    post = pd.date_range(OPEN, END)
    extended = pd.date_range(SOFT, END)
    train = dates[dates < SOFT]
    predictions = {}
    for method in METHODS:
        for m in PAIRS:
            predictions[(m, method)] = pd.Series(predict(method, ys[m], controls[m], train, extended), index=extended)
    for label in METHODS + ["selected"]:
        use = {m: winners[m] if label == "selected" else label for m in PAIRS}
        r = np.column_stack([res[(m, use[m])].to_numpy() for m in PAIRS])
        cf = pd.DataFrame({m: predictions[(m, use[m])] for m in PAIRS})
        for period, pdays in [("formal_opening", post), ("including_soft_opening", extended)]:
            effects = actual.loc[pdays] - cf.loc[pdays]
            point = effects.sum().to_numpy()
            for block in (7, 14):
                draws = point - bootstrap_errors(r, len(pdays), block)
                groups = {"1130": draws[:, 0], "411": draws[:, 1], "168": draws[:, 2],
                          "nearby_combined": draws[:, 1:].sum(axis=1), "net_local": draws.sum(axis=1)}
                points = dict(zip(PAIRS, point))
                points.update(nearby_combined=point[1:].sum(), net_local=point.sum())
                for market, ds in groups.items():
                    lo, hi = np.quantile(ds, [.05, .95])
                    summary.append(dict(method=label, period=period, block_days=block, market=market,
                                        incremental_sales=points[market], p05=lo, p95=hi,
                                        median_draw=float(np.median(ds)),
                                        probability_positive=float((ds > 0).mean())))
            if label == "selected":
                effects.to_csv(OUT / f"selected_{period}_daily.csv", index_label="date")
        for m in PAIRS:
            for dt in extended:
                daily.append(dict(date=str(dt.date()), market=m, control=PAIRS[m], method=label,
                                  actual=float(actual.loc[dt,m]), counterfactual=float(cf.loc[dt,m]),
                                  effect=float(actual.loc[dt,m]-cf.loc[dt,m])))
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "impact_intervals.csv", index=False)
    daily = pd.DataFrame(daily)
    daily.to_csv(OUT / "daily_counterfactuals.csv", index=False)
    selected = daily[(daily.method == "selected") & (daily.date >= str(OPEN.date()))].copy()
    selected["month"] = selected.date.str[:7]
    selected.groupby(["month", "market"])[["actual", "counterfactual", "effect"]].sum().to_csv(OUT / "monthly_impacts.csv")
    sensitivity = []
    for cutoff in ["2026-04-07", "2026-06-03", "2026-06-17"]:
        for method in ("ratio_recent90", "ridge_control"):
            for m in PAIRS:
                tr = dates[dates <= cutoff]
                # Store sales at 1130 remain observed lift, never its no-store baseline.
                p = predict(method, ys[m], controls[m], tr, post)
                sensitivity.append(dict(cutoff=cutoff, method=method, market=m,
                                        effect=float(actual.loc[post,m].sum()-p.sum())))
    pd.DataFrame(sensitivity).to_csv(OUT / "baseline_sensitivity.csv", index=False)
    metadata = dict(source="dc_data.csv", sha256=hashlib.sha256((ROOT/"dc_data.csv").read_bytes()).hexdigest(),
                    opening=str(OPEN.date()), first_positive_soft_opening=str(SOFT.date()), cutoff=str(END.date()),
                    pairs=PAIRS, selected_models=winners, ci_level=.90, bootstrap_sims=10000,
                    formal_days=len(post), soft_store_net=float(raw[(raw.sub_market_no=="1130") &
                      (raw.sales_channel=="Store") & (raw.transaction_date<OPEN)].sales.sum()),
                    reference="new_units_incremental_texas_macro_158_026/metadata.json",
                    missing_rows_assumption="No transactions; see missing_records.csv",
                    interval_method="Joint residual blocks and resampled 91-day fold mean bias; three pre-event folds; conditional, not proven coverage")
    (OUT / "manifest.json").write_text(json.dumps(metadata, indent=2))
    # Runnable reconciliation: treatment components must add to local net, including bootstrap covariance.
    assert len(post) == 105
    assert np.allclose((actual.loc[post] - pd.DataFrame({m:predictions[(m,winners[m])] for m in PAIRS}).loc[post]).sum().sum(),
                       summary[(summary.method=="selected") & (summary.period=="formal_opening") &
                               (summary.block_days==7) & (summary.market=="net_local")].incremental_sales.iloc[0])
    assert (summary.p05 <= summary.p95).all()
    print(json.dumps(metadata, indent=2))
    print(summary[(summary.method=="selected") & (summary.period=="formal_opening")].to_string(index=False))


if __name__ == "__main__":
    check = bootstrap_errors(np.tile([1., 2., 3.], (273, 1)), 105, 7, sims=10)
    assert np.allclose(check, [105., 210., 315.])
    main()
