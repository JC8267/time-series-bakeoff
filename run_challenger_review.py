"""Evaluate the first six consecutive registered 28-day forecasts for one challenger set."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from freeze_challengers import SETS
from run_bakeoff import load_sales
from study_data import file_sha256

FINAL = "final_28d_seasonal_naive_production"
CALENDAR = "challenger_28d_calendar"


def verify_registration(registration: Path, forecast_csv: Path) -> tuple[dict, str]:
    """Stop unless the forecast file is byte-identical to the registered one."""
    data = json.loads(registration.read_text(encoding="utf-8"))
    registered = data.get("forecast_file") or {}
    if not registered.get("sha256"):
        raise ValueError(f"Registration {registration} has no forecast_file.sha256.")
    sha256 = file_sha256(forecast_csv)
    if sha256 != registered["sha256"].lower():
        raise ValueError(
            f"{forecast_csv} does not match registration {registration} (registered file {registered.get('name')}): "
            f"expected sha256 {registered['sha256']}, got {sha256}. Nothing was scored."
        )
    return data, sha256


def decision(gains):
    if len(gains) < 6:
        return "pending"
    if sum(gains) > 0 and sum(g > 0 for g in gains) >= 4 and sum(gains) >= max(gains):
        return "eligible"
    return "hold"


def review(registrations, root, family, actuals, current=None):
    spec = SETS[family]
    prefix, rule = spec["prefix"], spec["decision_rule"]
    files = sorted(registrations.glob(prefix + "_" + "[0-9]" * 8 + ".json"))
    if not files:
        raise ValueError(f"No {family} registrations in {registrations}")
    first = pd.to_datetime(files[0].stem[-8:], format="%Y%m%d")
    if family == "holidays":
        primary = rule["primary_candidate"].split(".")[0]
        comparisons = [(primary, ref, rule["primary_metric"]) for ref in (FINAL, CALENDAR)]
    else:
        comparisons = [(f"challenger_28d_{name}", FINAL, metric) for name, metric in rule["primary_metric"].items()]

    windows = []
    losses = {pair: [] for pair in comparisons}
    for origin in pd.date_range(first, periods=6, freq="28D"):
        run = f"{prefix}_{origin:%Y%m%d}"
        registration = registrations / f"{run}.json"
        dates = pd.date_range(origin, periods=29)[1:]
        window = dict(run_id=run, start=str(dates[0].date()), end=str(dates[-1].date()))
        windows.append(window)
        if not registration.exists():
            window["status"] = "missing_registration"
            continue
        path = root / f"outputs_{run}" / "challenger_forecasts.csv"
        if current and current[0] == run:
            path = current[1]
        if not path.exists():
            window["status"] = "missing_forecast"
            continue
        record, digest = verify_registration(registration, path)
        if (record["status"] != "frozen_before_scoring" or record["origin"] != str(origin.date())
                or record["run_id"] != run or record["rules"] != spec["rules"] or record["decision_rule"] != rule):
            raise ValueError(f"Inconsistent origin or registered rules in {registration}")
        window["sha256"] = digest
        rows = pd.read_csv(path, parse_dates=["ds", "training_cutoff"])
        steps = rows[rows.target.eq("step") & rows.horizon.eq(28)]
        forecasts = steps.pivot(index="ds", columns="model_name", values="forecast").sort_index()
        needed = {name for model, ref, _ in comparisons for name in (model, ref)}
        if (not steps.training_cutoff.eq(origin).all() or not forecasts.index.equals(dates)
                or not needed.issubset(forecasts.columns) or not np.isfinite(forecasts[list(needed)]).all(axis=None)):
            raise ValueError(f"Incomplete or misaligned 28-day forecasts in {path}")
        observed = actuals.reindex(dates)
        if observed.isna().any():
            window.update(status="missing_actuals", observed_days=int(observed.count()))
            continue
        window.update(status="complete", comparisons=[])
        for model, ref, metric in comparisons:
            errors = forecasts[[model, ref]].sub(observed, axis=0)
            loss = errors.abs().sum() if metric == "daily WAPE" else errors.sum().abs()
            candidate, benchmark = loss.round(2).tolist()
            volume = float(observed.abs().sum())
            losses[model, ref, metric].append((candidate, benchmark, volume))
            window["comparisons"].append(dict(model=model, reference=ref, loss=candidate / volume,
                                               reference_loss=benchmark / volume))

    results = []
    for (model, ref, metric), scores in losses.items():
        gains = [round((b - a) * 100) for a, b, _ in scores]
        result = dict(model=model, reference=ref, metric=metric, decision=decision(gains),
                      wins=sum(g > 0 for g in gains))
        if scores:
            candidate, benchmark, volume = np.sum(scores, axis=0)
            result.update(pooled_loss=candidate / volume, reference_loss=benchmark / volume,
                          best_window_removed_pass=sum(gains) >= max(gains))
        results.append(result)
    eligible = sorted({r["model"] for r in results} - {r["model"] for r in results if r["decision"] != "eligible"})
    return dict(family=family, complete=sum(w["status"] == "complete" for w in windows),
                windows=windows, results=results, eligible=eligible)


def write_review(registrations, root, family, sales_csv, output, current=None):
    sales = load_sales(sales_csv)
    actuals = sales[sales.data_gap_filled_flag.eq(0)].set_index("ds").y
    report = review(registrations, root, family, actuals, current)
    report.update(sales_sha256=file_sha256(sales_csv), actuals_through=str(actuals.index.max().date()))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{family}: {report['complete']}/6 windows complete. Review: {output}")
    if report["complete"] == 6:
        print("Eligible for review:", ", ".join(report["eligible"]) or "none")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales-csv", required=True, type=Path)
    parser.add_argument("--set", choices=SETS, required=True)
    parser.add_argument("--registration-dir", type=Path, default=Path("registrations"))
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    folder = args.root / f"outputs_{SETS[args.set]['prefix']}_monitor"
    write_review(args.registration_dir, args.root, args.set, args.sales_csv, folder / "six_window_review.json")
