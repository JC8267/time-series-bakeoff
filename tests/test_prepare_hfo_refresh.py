import re

import numpy as np
import pandas as pd
import pytest

from prepare_hfo_refresh import SQL, main, prepare, render_query

DATES = pd.date_range("2024-01-01", "2024-01-03").strftime("%Y-%m-%d")


@pytest.fixture
def extract(tmp_path):
    keys = pd.MultiIndex.from_product([DATES, ["NA", "001"], ["Store", "Online"]],
                                      names=["transaction_date", "sub_market_no", "sales_channel"])
    frame = pd.DataFrame({"sales": 1 / 3, "units": 2., "orders": 1, "all_sales": 5.}, index=keys).reset_index()
    frame.sample(frac=1, random_state=1).to_csv(tmp_path / "hfo.csv", index=False)
    return tmp_path, frame


def test_queries_keep_the_table_out_of_the_repository():
    files = sorted(SQL.glob("*.sql"))
    assert [path.stem for path in files] == ["hfo_daily", "hfo_history"]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert re.findall(r"(?:FROM|JOIN)\s+(\S+)", text) == ["`{sales_table}`"]
        assert "BETWEEN @start_date AND @end_date" in text and not re.search(r"\d{4}-\d{2}-\d{2}", text)
        assert render_query(path.stem, "`demo-project.sales.lines`") == text.replace("{sales_table}", "demo-project.sales.lines")
    for table in (None, "", "lines", "a.b.c; DROP", "a.b.c.d"):
        with pytest.raises(ValueError, match="HFO_SALES_TABLE"):
            render_query("hfo_daily", table)


def test_print_query_takes_the_table_from_argument_or_environment(monkeypatch, capsys):
    monkeypatch.setenv("HFO_SALES_TABLE", "env.sales.lines")
    main(["--print-query", "hfo_daily"])
    assert "FROM `env.sales.lines`" in capsys.readouterr().out
    main(["--print-query", "hfo_history", "--table", "arg.sales.lines"])
    assert "FROM `arg.sales.lines`" in capsys.readouterr().out
    monkeypatch.delenv("HFO_SALES_TABLE")
    with pytest.raises(SystemExit):
        main(["--print-query", "hfo_daily"])


def test_prepare_sorts_keys_keeps_codes_and_sums_days(extract):
    folder, _ = extract
    main(["--refresh-dir", str(folder), "--start", "2024-01-01", "--end", "2024-01-03", "--expected-rows", "12"])
    lines = (folder / "market_channel_sales.csv").read_text().splitlines()
    assert lines[:2] == ["transaction_date,sub_market_no,sales_channel,sales,units,orders",
                         "2024-01-01,001,Online,0.333333333,2.000000000,1"]
    assert lines[3].startswith("2024-01-01,NA,Online")
    daily = pd.read_csv(folder / "daily_sales.csv")
    assert list(daily.transaction_date) == list(DATES)
    np.testing.assert_allclose(daily[["sales", "units", "orders"]], [[4 / 3, 8, 4]] * 3)


@pytest.mark.parametrize("change, message", [
    (lambda f: f.iloc[:-1], "rows, expected"),
    (lambda f: f.assign(sub_market_no="001"), "repeated or blank"),
    (lambda f: f.assign(sales_channel=f.sales_channel.where(f.index != 0, "")), "repeated or blank"),
    (lambda f: f.assign(sales=f.sales.where(f.index != 0)), "missing or invalid"),
    (lambda f: f.assign(transaction_date=f.transaction_date.replace("2024-01-02", "2024-01-05")), "every date"),
    (lambda f: f.assign(sales=f.sales.where(f.transaction_date != "2024-01-02", -1)), "positive"),
])
def test_prepare_rejects_bad_extracts_without_writing(extract, change, message):
    folder, frame = extract
    change(frame).to_csv(folder / "hfo.csv", index=False)
    with pytest.raises(ValueError, match=message):
        prepare(folder, "2024-01-01", "2024-01-03", expected_rows=12)
    assert not (folder / "daily_sales.csv").exists()
