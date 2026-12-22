# Data Semantics

Local-only files (all gitignored). Confirmed with the data owner 2026-06-10.

## December 15, 2026 refresh

The queries and the preparation step are tracked. The data, and the original
copies of these files, stay in the local `outputs_*` folders.

- `sql/hfo_daily.sql` returns sales, units and orders by date, market and
  channel. Its result is saved as `hfo.csv` in the refresh folder.
- `sql/hfo_history.sql` returns daily sales for earlier years. Its result for
  2018-01-01 through 2022-01-31 is `history.csv` in
  `outputs_interval_study_20261215/`. January 2022 appears in both extracts so
  the studies can check that they agree.
- `prepare_hfo_refresh.py` checks `hfo.csv` for repeated keys, missing dates
  and invalid values. It writes `market_channel_sales.csv`, which retains
  market codes as strings, and `daily_sales.csv`, which sums those rows over
  all three channels. It replaces both files if they already exist.

Both queries take `start_date` and `end_date` as BigQuery DATE parameters. The
table name is not in this public repository. The files contain the placeholder
`{sales_table}`, filled in from `--table` or `HFO_SALES_TABLE`:

```powershell
$env:HFO_SALES_TABLE = "project.dataset.table"
python prepare_hfo_refresh.py --print-query hfo_daily
python prepare_hfo_refresh.py --refresh-dir outputs_refresh_YYYYMMDD --end YYYY-MM-DD --expected-rows N
```

The first command after the table name only prints the query. `--start`
defaults to 2022-01-01, and `--expected-rows` is optional. The December
refresh in `outputs_refresh_20261215/` covers 2022-01-01 through 2026-12-14.

The source uses US HFO business dates, created net sales and created net
quantity on SALE, ADJ and DESC lines. Orders count distinct sale transaction
identifiers within each date, market and channel, including store receipts.
Summed counts may include the same transaction in multiple groups.

This matches the August query definition. Daily absolute revisions total
0.102% of August-snapshot sales across 1,702 shared dates. Including all
line types instead gives a 10.99% discrepancy. Keep the original snapshots
for historical replay. The refresh is a revised vintage.

## daily_sales_data.csv

Total daily sales, `transaction_date, sales`, 2022-01-01 onward. This is the
target of the original bakeoff and the multifold validations.

## bu_level_sls.csv

`sub_market_no, transaction_date, sales`, daily from 2021-09-01, refreshed to
the pull date.

Semantics: each row is a TRADE AREA total — the physical unit's sales (once
open) plus e-commerce attributed to the market area. For some markets, ecomm
is backfilled before the physical unit's opening date, so pre-opening rows are
an ecomm-only baseline, not an error. Markets without ecomm backfill first
appear at (or just before) physical opening.

Known quirks:

- Summed by date, this file covers a stable ~88% of `daily_sales_data.csv`
  across the full overlap. Cause unresolved (possibly returns handling or
  sales not attributed to any sub-market). Do not treat the two files as the
  same measure; reconcile scope before mixing them in one target.
- A handful of far-future-dated rows exist (data errors);
  `prepare_market_level_data.py` drops and audits them.
- Zeros and small negatives are real (closure days, net-returns days).
- Some sub-markets have sales but no row in the opening metadata; these are
  presumed non-store/ecomm-only markets.

## complete_opening_info.csv

NOTE: this is an .xlsx workbook despite the .csv extension — read with
`pd.read_excel`. One row per physical unit: `Bu Number, Total Sqm, Unit Type,
Opening Date, Relocation Date, Unit Age`.

- `Opening Date` is the PHYSICAL unit opening (current format), not the first
  trading day of the trade area — ecomm backfill can long predate it.
- `Relocation Date` only records older relocations; blank does not mean a
  unit never moved.

## opening_info.csv (legacy)

Small subset (`Name, BU, Opening_date`) used by the original aggregate
bakeoff. Superseded by `complete_opening_info.csv` for anything unit-level.

## Derived (gitignored, rebuildable)

- `prepare_market_level_data.py` → `outputs_market_prep/`: clean panel with
  `has_physical`, `days_since_physical_open`, `pre_opening_ecomm` flags,
  market metadata, and a `normalized_openings.csv` compatible with
  `load_openings`.
- `estimate_market_opening_lift.py` → `outputs_market_opening_lift/`:
  within-market opening lift vs the ecomm-baseline counterfactual.
