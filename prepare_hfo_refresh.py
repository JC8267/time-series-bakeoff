"""Prepare a grouped HFO sales extract for the studies, or print the query that creates it."""

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from study_data import REFRESH_START

SQL = Path(__file__).resolve().parent / "sql"
KEY = ["transaction_date", "sub_market_no", "sales_channel"]
VALUES = ["sales", "units", "orders"]


def render_query(name, table):
    """Fill in the table name, which stays out of the public repository."""
    table = (table or "").strip().strip("`")
    if not re.fullmatch(r"[\w-]+(\.[\w-]+){1,2}", table):
        raise ValueError("Give the sales table as project.dataset.table with --table or HFO_SALES_TABLE.")
    return (SQL / f"{name}.sql").read_text(encoding="utf-8").replace("{sales_table}", table)


def prepare(refresh_dir, start, end, expected_rows=None):
    """Check hfo.csv and write market_channel_sales.csv and daily_sales.csv beside it."""
    refresh_dir = Path(refresh_dir)
    # Market codes keep leading zeros, and codes such as NA are not missing values.
    frame = pd.read_csv(refresh_dir / "hfo.csv", dtype={"sub_market_no": "string"}, keep_default_na=False)
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"hfo.csv has {len(frame)} rows, expected {expected_rows}.")
    if frame.duplicated(KEY).any() or frame[KEY].eq("").any().any():
        raise ValueError("hfo.csv has repeated or blank date, market and channel keys.")
    frame = frame.sort_values(KEY)[KEY + VALUES]
    frame[VALUES] = frame[VALUES].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(frame[VALUES]).all().all():
        raise ValueError("hfo.csv has missing or invalid sales, units or orders.")
    daily = frame.groupby("transaction_date")[VALUES].sum()
    if not pd.DatetimeIndex(daily.index).equals(pd.date_range(start, end)):
        raise ValueError(f"hfo.csv must cover every date from {pd.Timestamp(start).date()} to {pd.Timestamp(end).date()}.")
    if not daily.sales.gt(0).all():
        raise ValueError("Every day needs positive total sales.")
    frame.to_csv(refresh_dir / "market_channel_sales.csv", index=False, float_format="%.9f")
    daily.to_csv(refresh_dir / "daily_sales.csv", float_format="%.9f")
    return frame, daily


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-dir", type=Path, help="Folder with hfo.csv. The two sales files are written there.")
    parser.add_argument("--start", type=pd.Timestamp, default=pd.Timestamp(REFRESH_START))
    parser.add_argument("--end", type=pd.Timestamp, help="Last date the extract must contain.")
    parser.add_argument("--expected-rows", type=int, help="Row count reported by BigQuery, to catch a cut-off download.")
    parser.add_argument("--print-query", choices=["hfo_daily", "hfo_history"],
                        help="Print this query with the table name filled in, then stop.")
    parser.add_argument("--table", default=os.environ.get("HFO_SALES_TABLE"),
                        help="project.dataset.table for --print-query. Defaults to HFO_SALES_TABLE.")
    args = parser.parse_args(argv)
    if args.print_query:
        try:
            print(render_query(args.print_query, args.table), end="")
        except ValueError as error:
            parser.error(str(error))
        return
    if args.refresh_dir is None or args.end is None:
        parser.error("--refresh-dir and --end are required to prepare an extract.")
    frame, daily = prepare(args.refresh_dir, args.start, args.end, args.expected_rows)
    print(f"Prepared {len(frame)} rows over {len(daily)} days in {args.refresh_dir}.")


if __name__ == "__main__":
    main()
