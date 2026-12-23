"""Channel-level controlled opening analysis, with gap-matched validation and TimesFM."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import analyze_dc1130 as base
from run_prophet_timesfm_benchmark import load_timesfm

ROOT = base.ROOT
SOURCE = ROOT / "dc_created.csv"
OUT = ROOT / "outputs_dc1130" / "created_channels"
SOFT = pd.Timestamp("2026-04-07")
CHANNELS = ["Store", "Online"]
KEYS = [(m, ch) for m in base.PAIRS for ch in CHANNELS]
MODELED = [k for k in KEYS if k != ("1130", "Store")]
CONTEXT = 1024
GAP = (base.OPEN - SOFT).days
POST_DAYS = (base.END - base.OPEN).days + 1
HORIZON = GAP + POST_DAYS
FIXED = {
    "ensemble_trees": ["extra_trees_control", "hist_gradient_control"],
    "ensemble_trees_timesfm": ["extra_trees_control", "hist_gradient_control", "timesfm_control_residual"],
}


def all_predictions(panel, train, dates, tfm):
    predictions = {method: {} for method in base.METHODS}
    for m, ch in MODELED:
        y, c = panel[(m, ch)], panel[(base.PAIRS[m], ch)]
        for method in base.METHODS:
            predictions[method][(m, ch)] = base.predict(method, y, c, train, dates)
    # TimesFM forecasts are pre-event only; zero-shot series and Ridge residuals share one batch.
    contexts, ridge_predictions = [], []
    for m, ch in MODELED:
        y, c = panel[(m, ch)], panel[(base.PAIRS[m], ch)]
        origin = train.min() + (train.max()-train.min())/2
        xt = base.reference.calendar_features(train, origin=origin, control=c.loc[train])
        xp = base.reference.calendar_features(dates, origin=origin, control=c.loc[dates])
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge.fit(xt, y.loc[train].to_numpy())
        residual = y.loc[train].to_numpy() - ridge.predict(xt)
        contexts.extend([y.loc[train].to_numpy()[-CONTEXT:], residual[-CONTEXT:]])
        ridge_predictions.append(ridge.predict(xp))
    points, _ = tfm.forecast(horizon=len(dates), inputs=contexts)
    predictions["timesfm_2_5"] = {}
    predictions["timesfm_control_residual"] = {}
    for i, k in enumerate(MODELED):
        predictions["timesfm_2_5"][k] = np.maximum(0, np.asarray(points[2*i])[:len(dates)])
        predictions["timesfm_control_residual"][k] = np.maximum(0, ridge_predictions[i] + np.asarray(points[2*i+1])[:len(dates)])
    for name, members in FIXED.items():
        predictions[name] = {k: np.mean([predictions[m][k] for m in members], axis=0) for k in MODELED}
    for method in predictions:
        predictions[method][("1130", "Store")] = np.zeros(len(dates))
        assert all(np.isfinite(p).all() for p in predictions[method].values())
    return predictions


def aggregate(values):
    """Sum point vectors or joint draw matrices using identical channel membership."""
    groups = {}
    for m in list(base.PAIRS) + ["nearby_combined", "net_local"]:
        markets = [m] if m in base.PAIRS else ["411", "168"] if m == "nearby_combined" else list(base.PAIRS)
        for ch in CHANNELS + ["Total"]:
            indices = [i for i,(market,channel) in enumerate(KEYS) if market in markets and (ch=="Total" or channel==ch)]
            groups[(m,ch)] = np.asarray(values)[...,indices].sum(axis=-1)
    return groups


def shifting_decomposition(effects):
    """Accounting overlap only: aggregate sales cannot identify individual customer transfers."""
    e = aggregate(effects)
    metrics = {}
    for m in list(base.PAIRS) + ["nearby_combined", "net_local"]:
        store, online = e[(m,"Store")], e[(m,"Online")]
        metrics[(m,"online_loss_offset_by_store_gain")] = np.minimum(np.maximum(-online,0),np.maximum(store,0))
        metrics[(m,"store_loss_offset_by_online_gain")] = np.minimum(np.maximum(-store,0),np.maximum(online,0))
        metrics[(m,"net_loss_after_channel_offsets")] = np.maximum(-(store+online),0)
        metrics[(m,"net_gain_after_channel_offsets")] = np.maximum(store+online,0)
    return metrics


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    raw = pd.read_csv(SOURCE,dtype={"sub_market_no":str},parse_dates=["transaction_date"])
    assert not raw.isna().any().any() and not raw.duplicated(["transaction_date","sub_market_no","sales_channel"]).any()
    full_dates = pd.date_range(raw.transaction_date.min(), base.END)
    panel = raw.pivot(index="transaction_date",columns=["sub_market_no","sales_channel"],values="sales").reindex(full_dates)
    missing = panel.isna().stack([0,1],future_stack=True)
    missing[missing].rename("missing").reset_index().to_csv(OUT/"missing_records.csv",index=False)
    panel = panel.fillna(0)
    first_store_sale = raw[(raw.sub_market_no=="1130") & (raw.sales_channel=="Store") & (raw.sales>0)].transaction_date.min()
    assert first_store_sale == SOFT
    assert HORIZON == 177 and GAP == 72 and POST_DAYS == 105
    print("Loading cached TimesFM 2.5",flush=True)
    tfm = load_timesfm(CONTEXT,192)
    print("TimesFM ready",flush=True)
    fold_ends = [SOFT - pd.Timedelta(days=1+HORIZON*i) for i in (2,1,0)]
    validations, residuals, details = [], {}, []
    for fold,end in enumerate(fold_ends):
        forecast_dates = pd.date_range(end-pd.Timedelta(days=HORIZON-1),end)
        score_dates = forecast_dates[GAP:]
        train = full_dates[full_dates < forecast_dates.min()]
        preds = all_predictions(panel,train,forecast_dates,tfm)
        for method,by_key in preds.items():
            for k in MODELED:
                m,ch = k
                p = by_key[k][GAP:]
                y = panel.loc[score_dates,k].to_numpy()
                e = y-p
                residuals.setdefault((method,k),[]).append(e)
                validations.append(dict(method=method,market=m,channel=ch,fold=fold,
                    training_end=str(train.max().date()),score_start=str(score_dates.min().date()),score_end=str(end.date()),
                    gap_days=GAP,scored_days=len(score_dates),wape=float(np.abs(e).sum()/np.abs(y).sum()),
                    bias_pct=float((p.sum()-y.sum())/np.abs(y).sum()),cumulative_error=float(e.sum())))
                details.extend(dict(method=method,market=m,channel=ch,fold=fold,date=str(dt.date()),actual=float(a),counterfactual=float(b),residual=float(err))
                               for dt,a,b,err in zip(score_dates,y,p,e))
        print("Validated gap-matched fold",fold,str(end.date()),flush=True)
    validation = pd.DataFrame(validations)
    validation.to_csv(OUT/"validation.csv",index=False)
    pd.DataFrame(details).to_csv(OUT/"validation_predictions.csv",index=False)
    ranking = validation.groupby(["market","channel","method"]).agg(mean_wape=("wape","mean"),
               mean_abs_bias=("bias_pct",lambda x: x.abs().mean())).reset_index()
    # Standalone TimesFM has no contemporaneous control; retain as a predictive benchmark only.
    eligible = ranking[ranking.method != "timesfm_2_5"]
    winners = eligible.sort_values(["mean_wape","mean_abs_bias"]).groupby(["market","channel"]).first().method.to_dict()
    ranking.to_csv(OUT/"method_ranking.csv",index=False)
    full_pred = all_predictions(panel,full_dates[full_dates < SOFT],pd.date_range(SOFT,base.END),tfm)
    actual = panel.loc[pd.date_range(SOFT,base.END),KEYS].to_numpy()
    methods = list(full_pred)
    selected = {k:full_pred[winners[k]][k] if k in winners else np.zeros(HORIZON) for k in KEYS}
    full_pred["selected"] = selected
    summaries, daily_rows, shift_rows = [], [], []
    for method,by_key in full_pred.items():
        raw_cf = np.column_stack([by_key[k] for k in KEYS])
        rr = np.column_stack([np.concatenate(residuals[(winners[k] if method=="selected" else method,k)])
                              if k in MODELED else np.zeros(3*POST_DAYS) for k in KEYS])
        # Calibrate baseline bias using only pre-soft-opening holdouts; keep raw predictions inspectable.
        mean_error = rr.mean(axis=0)
        cf = raw_cf + mean_error
        assert np.isfinite(cf).all() and (cf >= 0).all()
        for period,start in [("formal_opening",GAP),("including_soft_opening",0)]:
            observed = actual[start:].sum(axis=0)
            counterfactual = cf[start:].sum(axis=0)
            effect = observed-counterfactual
            points = aggregate(effect)
            raw_points = aggregate(observed-raw_cf[start:].sum(axis=0))
            oa, ca = aggregate(observed),aggregate(counterfactual)
            for block in (7,14):
                draws = effect-(base.bootstrap_errors(rr,len(actual)-start,block,fold_days=POST_DAYS)
                                - mean_error*(len(actual)-start))
                draw_groups = aggregate(draws)
                for (m,ch),value in points.items():
                    lo,hi = np.quantile(draw_groups[(m,ch)],[.05,.95])
                    summaries.append(dict(method=method,period=period,block_days=block,market=m,channel=ch,
                        actual=oa[(m,ch)],counterfactual=ca[(m,ch)],effect=float(value),p05=float(lo),p95=float(hi),
                        raw_model_effect=float(raw_points[(m,ch)]),
                        probability_negative=float((draw_groups[(m,ch)]<0).mean())))
                if method=="selected":
                    point_shift=shifting_decomposition(effect)
                    draw_shift=shifting_decomposition(draws)
                    for (m,metric),value in point_shift.items():
                        lo,hi=np.quantile(draw_shift[(m,metric)],[.05,.95])
                        shift_rows.append(dict(period=period,block_days=block,market=m,metric=metric,
                                               value=float(value),p05=float(lo),p95=float(hi)))
        for i,dt in enumerate(pd.date_range(SOFT,base.END)):
            for j,(m,ch) in enumerate(KEYS):
                daily_rows.append(dict(method=method,date=str(dt.date()),market=m,channel=ch,control=base.PAIRS[m],
                    actual=float(actual[i,j]),counterfactual=float(cf[i,j]),effect=float(actual[i,j]-cf[i,j]),
                    raw_counterfactual=float(raw_cf[i,j]),raw_effect=float(actual[i,j]-raw_cf[i,j])))
    summary=pd.DataFrame(summaries)
    summary.to_csv(OUT/"impact_intervals.csv",index=False)
    pd.DataFrame(shift_rows).to_csv(OUT/"channel_offset_diagnostics.csv",index=False)
    daily=pd.DataFrame(daily_rows)
    daily.to_csv(OUT/"daily_counterfactuals.csv",index=False)
    final=summary[(summary.method=="selected")&(summary.period=="formal_opening")&(summary.block_days==7)]
    final.to_csv(OUT/"selected_channel_summary.csv",index=False)
    dm=daily[(daily.method=="selected")&(daily.date>=str(base.OPEN.date()))].copy()
    dm["month"]=dm.date.str[:7]
    dm.groupby(["month","market","channel"])[["actual","counterfactual","effect"]].sum().to_csv(OUT/"monthly_impacts.csv")
    # Reconciliation and no-store counterfactual are invariants of the requested channel accounting.
    for method,g in summary.groupby(["method","period","block_days"]):
        g=g.set_index(["market","channel"])
        for m in list(base.PAIRS)+["nearby_combined","net_local"]:
            assert np.isclose(g.loc[(m,"Total"),"effect"],g.loc[(m,"Store"),"effect"]+g.loc[(m,"Online"),"effect"])
        assert np.isclose(g.loc[("net_local","Total"),"effect"],sum(g.loc[(m,"Total"),"effect"] for m in base.PAIRS))
        assert g.loc[("1130","Store"),"counterfactual"]==0
    assert (summary.p05<=summary.p95).all()
    manifest=dict(created_at=datetime.now(timezone.utc).isoformat(),source=SOURCE.name,sales_basis="Created sales (user-confirmed)",
       source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
       script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       opening=str(base.OPEN.date()),first_soft_opening=str(SOFT.date()),train_end=str((SOFT-pd.Timedelta(days=1)).date()),cutoff=str(base.END.date()),
       control_pairs=base.PAIRS,control_channel="Matched: Store→Store and Online→Online",
       horizon_days=HORIZON,gap_days=GAP,scored_days=POST_DAYS,folds=3,
       selected_models=[dict(market=m,channel=ch,method=v) for (m,ch),v in winners.items()],
       methods=methods,ci_level=.90,sims=10000,blocks=[7,14],timesfm_model="google/timesfm-2.5-200m-pytorch",
       timesfm_revision=(Path.home()/".cache/huggingface/hub/models--google--timesfm-2.5-200m-pytorch/refs/main").read_text().strip(),
       timesfm_context=CONTEXT,timesfm_device="cpu",ensemble_members=FIXED,
       interval_method="Joint six-channel residual blocks plus fold mean error; gap-matched 105-day residuals; conditional model intervals",
       bias_adjustment="Add mean actual-minus-predicted error from the three pre-event holdouts to each channel baseline; raw model effects also retained",
       zero_store_baseline="1130 Store absent without opening; observed Store sales, including soft opening, retained",
       identification_limit="Channel offsets are accounting overlap, not identified customer transfers or proven causal cannibalization")
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest["selected_models"],indent=2))
    print(final[["market","channel","effect","p05","p95"]].to_string(index=False))


if __name__ == "__main__":
    check=np.tile([1.,2.,3.,4.,5.,6.],(315,1))
    assert np.allclose(base.bootstrap_errors(check,105,7,fold_days=105,sims=10),105*np.arange(1,7))
    a=np.array([100.,-40.,-80.,30.,-20.,-10.])
    offsets=shifting_decomposition(a)
    assert offsets[("1130","online_loss_offset_by_store_gain")]==40
    assert offsets[("411","net_loss_after_channel_offsets")]==50
    assert aggregate(a)[("net_local","Total")]==-20
    main()
