"""Shared inputs, command-line options and run records for the forecast studies."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_registry import append_experiment

REFRESH = Path("outputs_refresh_20261215")
HISTORY = Path("outputs_interval_study_20261215/history.csv")
HISTORY_START = "2018-01-01"
REFRESH_START = "2022-01-01"


class StudyParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        default = self.get_default("output_dir")
        if parsed.end is not None and default is not None and parsed.output_dir == default:
            self.error("--end needs its own --output-dir, so a shorter run cannot replace the saved results.")
        return parsed


def study_parser(description: str, output_dir: Path | str) -> argparse.ArgumentParser:
    """Options every study accepts. Callers add their own upstream folders."""
    parser = StudyParser(description=description)
    parser.add_argument("--refresh-dir", type=Path, default=REFRESH, help="Folder with daily_sales.csv and the validation grids.")
    parser.add_argument("--history-csv", type=Path, default=HISTORY, help="Daily sales from 2018 through January 2022.")
    parser.add_argument("--end", type=pd.Timestamp, help="Last sales date to use. Defaults to the last date in the refresh.")
    parser.add_argument("--output-dir", type=Path, default=Path(output_dir))
    return parser


def _daily(frame: pd.DataFrame, start: str, end: pd.Timestamp | None, source: Path) -> pd.DataFrame:
    """Trim to the end date and require one positive sales value for every day."""
    if end is not None:
        if end > frame.index[-1]:
            raise ValueError(f"{source} ends {frame.index[-1].date()}, before the requested {end.date()}.")
        frame = frame.loc[:end]
    if not frame.index.equals(pd.date_range(start, frame.index[-1])):
        raise ValueError(f"{source} must contain every date from {start} once, in order.")
    if frame.isna().any().any() or not frame.sales.gt(0).all():
        raise ValueError(f"{source} has missing values or non-positive sales.")
    return frame


def load_history(refresh_dir: Path = REFRESH, history_csv: Path = HISTORY, end: pd.Timestamp | None = None) -> pd.Series:
    """Daily sales from 2018, joining the older extract to the refresh at 2022."""
    old, new = [pd.read_csv(path, index_col="transaction_date", parse_dates=True)[["sales"]]
                for path in (Path(history_csv), Path(refresh_dir) / "daily_sales.csv")]
    # The extracts share January 2022, which proves they use the same sales definition.
    np.testing.assert_allclose(old.loc["2022"], new.loc["2022-01"], atol=.01, rtol=0)
    return _daily(pd.concat([old.loc[:"2021"], new]), HISTORY_START, end, Path(refresh_dir)).sales


def load_signals(refresh_dir: Path = REFRESH, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Daily sales, units and orders from 2022 with Store and Online sales."""
    refresh_dir = Path(refresh_dir)
    data = pd.read_csv(refresh_dir / "daily_sales.csv", index_col=0, parse_dates=True)
    channels = pd.read_csv(refresh_dir / "market_channel_sales.csv", parse_dates=["transaction_date"])
    by_day = channels.groupby(["transaction_date", "sales_channel"]).sales.sum().unstack()
    np.testing.assert_allclose(by_day.sum(axis=1), data.sales, rtol=0, atol=.01)
    return _daily(data.join(by_day[["Store", "Online"]]), REFRESH_START, end, refresh_dir)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_version() -> dict:
    """Commit that produced a run, and whether tracked files had local edits."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=Path(__file__).resolve().parent, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "modified": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "modified": None}


def write_study_manifest(output_dir: Path, script: str, args: argparse.Namespace, data_end: pd.Timestamp,
                         horizons: list, models: list, headline: str = "", extra_inputs: tuple = (),
                         name: str = "manifest.json") -> dict:
    """Save what produced a study folder and add it to the local experiment registry.

    Studies that share a folder need their own manifest name.
    """
    now = datetime.now(timezone.utc)
    inputs = [Path(args.refresh_dir) / "daily_sales.csv", Path(args.history_csv), *map(Path, extra_inputs)]
    manifest = {
        "run_id": now.strftime("%Y%m%dT%H%M%SZ"),
        "created_at": now.isoformat(),
        "script": script,
        "code": code_version(),
        "data_end": str(pd.Timestamp(data_end).date()),
        "inputs": {path.as_posix(): file_sha256(path) for path in inputs if path.exists()},
        "arguments": {key: None if value is None else str(value) for key, value in vars(args).items()},
        "horizons": [str(h) for h in horizons],
        "models": [str(m) for m in models],
        "outputs": sorted(path.name for path in Path(output_dir).glob("*.csv")),
    }
    (Path(output_dir) / name).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    append_experiment(Path(output_dir), script, manifest, headline)
    return manifest
