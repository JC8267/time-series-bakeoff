"""TimesFM 2.5 and NeuralProphet trend forecasts at every 28-day cutoff, for blending into a seasonal path.

"fit" forecasts each cutoff with the saved recipe and keeps every finished fit, so a stopped run resumes.
"assemble" refuses missing or malformed fits, then writes the model's CSV and manifest. Run it on Windows.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from run_bakeoff import SEED, load_sales, set_seeds
from run_neuralprophet_screen import REGISTRATION, neuralprophet_predict
from run_new_model_screen import validate_forecast
from study_data import REFRESH, REFRESH_START, code_version, file_sha256

SOURCE = REFRESH
SALES = SOURCE / "daily_sales.csv"
OUT = Path("outputs_blend_components_20261214")
DAY = pd.Timedelta(days=1)
FIRST_CUTOFF = pd.Timestamp("2023-05-01")
HORIZONS = {"timesfm_2_5": (28, 91, 180), "neuralprophet_trend": (28, 91)}
PACKAGES = {"timesfm_2_5": ("timesfm", "torch", "numpy"), "neuralprophet_trend": ("neuralprophet", "torch", "numpy")}
CONTEXT = 1024
THREADS = 3
COLUMNS = ["horizon", "cutoff", "ds", "forecast", "runtime_seconds"]


def use_folders(source: Path, out: Path) -> None:
    """Point this process, or a new worker, at another refresh."""
    global SOURCE, SALES, OUT
    SOURCE, SALES, OUT = source, source / "daily_sales.csv", out


def cutoffs(last: pd.Timestamp, horizon: int) -> list[pd.Timestamp]:
    """Every 28-day cutoff whose window is complete by the last sales date, then the live one."""
    return [*pd.date_range(last - horizon * DAY, FIRST_CUTOFF, freq="-28D")[::-1], last]


def jobs(model: str, last: pd.Timestamp) -> list[tuple[int, pd.Timestamp]]:
    """All fits, with the 28-day horizon and the live cutoffs first."""
    pairs = [(h, cutoff) for h in HORIZONS[model] for cutoff in cutoffs(last, h)]
    return sorted(pairs, key=lambda job: job[0] > 28 and job[1] < last)


def fit_path(model: str, horizon: int, cutoff: pd.Timestamp) -> Path:
    return OUT / "fits" / model / f"{horizon}d_{cutoff.date()}.csv"


def write_atomic(path: Path, text: str) -> None:
    part = path.with_suffix(".part")
    part.write_text(text, encoding="utf-8", newline="\n")
    os.replace(part, path)


def trend_spec() -> dict:
    return json.loads(REGISTRATION.read_text(encoding="utf-8"))["candidates"]["neuralprophet_trend"]


@lru_cache(maxsize=1)
def predictor(model: str, horizon: int):
    """The function behind the saved forecasts, with TimesFM loaded once per horizon."""
    if model == "timesfm_2_5":
        from run_prophet_timesfm_benchmark import forecast_timesfm, load_timesfm

        loaded = load_timesfm(CONTEXT, horizon)
        return lambda train: forecast_timesfm(loaded, train, horizon, CONTEXT)["forecast"]

    import torch

    spec = trend_spec()

    def predict(train):
        torch.manual_seed(SEED)  # set_seeds() skips torch, which draws the starting weights and starts each process at random.
        with tempfile.TemporaryDirectory() as folder, chdir(folder):  # Keeps lightning_logs out of the repo.
            return neuralprophet_predict(train, horizon, spec)
    return predict


def fit(model: str, horizon: int, cutoff: pd.Timestamp, sales: pd.DataFrame) -> str:
    train = sales[sales["ds"].le(cutoff)]
    predict = predictor(model, horizon)
    set_seeds()
    started = time.perf_counter()
    forecast = validate_forecast(predict(train), horizon)
    frame = pd.DataFrame({"horizon": horizon, "cutoff": cutoff, "ds": pd.date_range(cutoff + DAY, periods=horizon),
                          "forecast": forecast, "runtime_seconds": time.perf_counter() - started})
    write_atomic(fit_path(model, horizon, cutoff), frame.to_csv(index=False, lineterminator="\n"))
    return f"{model} {horizon}d {cutoff.date()} {frame.runtime_seconds[0]:.1f}s"


def settings(model: str) -> dict:
    """Everything that decides a fit. Saved fits are reused only when all of it matches."""
    recipe = {"context": CONTEXT} if model == "timesfm_2_5" else dict(trend_spec(), threads=THREADS)
    packages = {name: version(name) for name in PACKAGES[model]}
    if model == "neuralprophet_trend" and recipe["package"] != f"neuralprophet=={packages['neuralprophet']}":
        raise SystemExit("Installed NeuralProphet differs from the frozen registration.")
    return {"model": model, "sales_sha256": file_sha256(SALES), "train_start": REFRESH_START, "seed": SEED, "recipe": recipe,
            "packages": packages, "python": platform.python_version(), "system": platform.system()}


def fit_all(model: str, sales: pd.DataFrame, workers: int) -> None:
    record, current = OUT / "fits" / model / "settings.json", settings(model)
    record.parent.mkdir(parents=True, exist_ok=True)
    if record.exists() and json.loads(record.read_text(encoding="utf-8")) != current:
        raise SystemExit(f"{record.parent} holds fits from other data or settings. Move it away before fitting.")
    write_atomic(record, json.dumps(current, indent=2))
    todo = [job for job in jobs(model, sales["ds"].iloc[-1]) if not fit_path(model, *job).exists()]
    print(f"{model}: {len(todo)} fits to run", flush=True)
    if workers == 1:
        for job in todo:
            print(fit(model, *job, sales), flush=True)
        return
    os.environ.update(OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=use_folders, initargs=(SOURCE, OUT)) as pool:
        try:
            for done in as_completed([pool.submit(fit, model, *job, sales) for job in todo]):
                print(done.result(), flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def check_cutoffs(horizons: tuple[int, ...]) -> None:
    from run_calendar_backtest import roll
    from study_data import load_history

    history = load_history(SOURCE)
    for h in horizons:
        grid = pd.DatetimeIndex(roll(history, h, 1, SOURCE).cutoff.unique())
        if cutoffs(history.index[-1], h)[:-1] != list(grid[grid >= FIRST_CUTOFF]):
            raise ValueError(f"The {h}-day cutoffs differ from the calendar backtest.")


def collect(model: str, last: pd.Timestamp) -> pd.DataFrame:
    """Read every fit, requiring the exact cutoffs, dates and finite values."""
    expected = sorted(jobs(model, last))
    missing = [job for job in expected if not fit_path(model, *job).exists()]
    if missing:
        raise ValueError(f"{model} is incomplete: {len(missing)} of {len(expected)} fits are missing.")
    frames = []
    for h, cutoff in expected:
        frame = pd.read_csv(fit_path(model, h, cutoff), parse_dates=["cutoff", "ds"])
        dates = pd.DataFrame({"horizon": h, "cutoff": cutoff, "ds": pd.date_range(cutoff + DAY, periods=h)})
        if list(frame) != COLUMNS or not frame[["horizon", "cutoff", "ds"]].equals(dates) or not np.isfinite(frame[COLUMNS[3:]]).all(axis=None):
            raise ValueError(f"{fit_path(model, h, cutoff)} is malformed.")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def reproduction(model: str, frame: pd.DataFrame) -> dict:
    """Largest relative difference from each saved forecast of the same cutoff, when the refresh has any."""
    if model == "timesfm_2_5":
        saved = pd.concat([pd.read_csv(SOURCE / f"outputs_multifold_{h}d_validation/multifold_grid_predictions.csv") for h in HORIZONS[model]])
        saved = saved[saved.model_name.eq(model)]
    else:
        path = SOURCE / "outputs_trend_refresh/predictions.csv"
        if not path.exists():
            return {}
        saved = pd.read_csv(path).rename(columns={model: "forecast"})
    keys = ["horizon", "cutoff", "ds"]
    saved = saved[[*keys, "forecast"]].astype({"cutoff": "datetime64[ns]", "ds": "datetime64[ns]"})
    both = saved.merge(frame, on=keys, how="left", suffixes=("_saved", ""), validate="one_to_one")
    if both.forecast.isna().any():
        raise ValueError(f"Some saved {model} forecasts have no regenerated match.")
    both["gap"] = (both.forecast / both.forecast_saved - 1).abs()
    return {f"{h}d": {"rows": len(rows), "cutoffs": rows.cutoff.nunique(), "largest_relative_difference": rows.gap.max()}
            for h, rows in both.groupby("horizon")}


def assemble(model: str, sales: pd.DataFrame) -> dict:
    fitted = json.loads((OUT / "fits" / model / "settings.json").read_text(encoding="utf-8"))
    if fitted["sales_sha256"] != file_sha256(SALES):
        raise ValueError("The fits used a different sales file.")
    last = sales["ds"].iloc[-1]
    frame = collect(model, last)
    check_cutoffs(HORIZONS[model])
    checked, path = reproduction(model, frame), OUT / f"{model}.csv"
    write_atomic(path, frame.to_csv(index=False, lineterminator="\n"))
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": {"name": Path(__file__).name, "sha256": file_sha256(__file__)},
        "code": code_version(),
        "data_end": str(last.date()),
        "fit_settings": fitted,
        "output": {"name": path.name, "sha256": file_sha256(path), "rows": len(frame)},
        "horizons": {f"{h}d": {"rows": len(rows), "cutoffs": rows.cutoff.nunique(), "first_cutoff": str(rows.cutoff.min().date()),
                               "live_cutoff": str(last.date()), "mean_runtime_seconds": round(rows.groupby("cutoff").runtime_seconds.first().mean(), 2)}
                     for h, rows in frame.groupby("horizon")},
        "against_saved_forecasts": checked,
        "fallback_forecasts": 0,
    }
    write_atomic(OUT / f"{model}_manifest.json", json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["fit", "assemble"])
    parser.add_argument("model", choices=list(HORIZONS))
    parser.add_argument("--workers", type=int, default=1, help="Parallel fits, for NeuralProphet.")
    parser.add_argument("--refresh-dir", type=Path, default=SOURCE, help="Folder with daily_sales.csv and the validation grids.")
    parser.add_argument("--output-dir", type=Path, help="Defaults to outputs_blend_components_20261214, for the December refresh only.")
    args = parser.parse_args()
    if args.output_dir is None and args.refresh_dir != SOURCE:
        parser.error("Another refresh needs its own --output-dir.")
    use_folders(args.refresh_dir, args.output_dir or OUT)
    os.environ["HF_HUB_OFFLINE"] = "1"
    sales = load_sales(SALES, "error")
    if sales["ds"].iloc[0] != pd.Timestamp(REFRESH_START):
        raise SystemExit(f"{SALES} must start on {REFRESH_START}.")
    if args.action == "fit":
        fit_all(args.model, sales, args.workers)
    else:
        print(json.dumps(assemble(args.model, sales), indent=2))


if __name__ == "__main__":
    main()
