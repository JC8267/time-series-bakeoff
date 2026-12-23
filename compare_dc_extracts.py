"""Compare created and proper extracts at date / market / channel grain."""
import csv
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_dc1130" / "proper_vs_created"
KEYS = ["transaction_date", "sub_market_no", "sales_channel"]

def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == KEYS + ["sales"], f"Unexpected schema: {name}"
        rows = {}
        for row in reader:
            assert all(row.values()), f"Missing field: {name}"
            key = tuple(row[k] for k in KEYS)
            assert key not in rows, f"Duplicate key: {key}"
            rows[key] = Decimal(row["sales"])
        return rows

def main():
    old, new = read("dc_created.csv"), read("dc_proper.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    differences = []
    for key in sorted(old.keys() | new.keys()):
        a, b = old.get(key), new.get(key)
        if a != b:
            differences.append(dict(zip(KEYS, key), created=a, proper=b,
                delta=b-a if a is not None and b is not None else None,
                status="changed" if a is not None and b is not None else "added" if a is None else "removed"))
    with (OUT / "differences.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=KEYS + ["created", "proper", "delta", "status"])
        writer.writeheader()
        writer.writerows(differences)
    print("Rows:", len(old), "created;", len(new), "proper. Shared:", len(old.keys() & new.keys()))
    print("Changes:", dict(Counter((r["sales_channel"], r["status"]) for r in differences)))
    summaries = []
    for period, start, end in [("History through Sep 30", "2023-01-01", "2026-09-30"), ("Opening window", "2026-06-18", "2026-09-30")]:
        for market in sorted({k[1] for k in old.keys() | new.keys()}):
            for channel in ["Store", "Online"]:
                select = lambda k: start <= k[0] <= end and k[1:] == (market, channel)
                a = sum((v for k, v in old.items() if select(k)), Decimal(0))
                b = sum((v for k, v in new.items() if select(k)), Decimal(0))
                row = dict(period=period, market=market, channel=channel, created=a, proper=b, delta=b-a,
                    percent_change=(b/a-1)*100 if a else None,
                    changed_records=sum(select(tuple(r[k] for k in KEYS)) for r in differences))
                summaries.append(row)
                print(period, market, channel, f"{a:,.2f} -> {b:,.2f}; delta {b-a:+,.2f}; changed {row['changed_records']}")
    with (OUT / "channel_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    assert sum(r["delta"] for r in summaries if r["period"] == "History through Sep 30" and r["channel"] == "Store") == Decimal("-124.55")
    print("Store changes through Sep 30:", [r for r in differences if r["sales_channel"] == "Store" and r["transaction_date"] <= "2026-09-30"])

if __name__ == "__main__":
    main()
