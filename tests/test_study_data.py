import json

import numpy as np
import pandas as pd
import pytest

from study_data import load_history, load_signals, study_parser, write_study_manifest


@pytest.fixture
def extracts(tmp_path):
    def write(path, start, end, **columns):
        index = pd.date_range(start, end, name="transaction_date")
        frame = pd.DataFrame({"sales": 100. + np.arange(len(index)) % 7, **columns}, index=index)
        frame.to_csv(path)
        return frame
    refresh = tmp_path / "refresh"
    refresh.mkdir()
    daily = write(refresh / "daily_sales.csv", "2022-01-01", "2022-03-31", units=10., orders=2.)
    history = daily.sales.loc["2022-01"].to_frame()
    older = pd.DataFrame({"sales": 50.}, index=pd.date_range("2018-01-01", "2021-12-31"))
    pd.concat([older, history]).rename_axis("transaction_date").to_csv(tmp_path / "history.csv")
    rows = [daily.sales.mul(share).rename("sales").reset_index().assign(sub_market_no="001", sales_channel=channel)
            for channel, share in [("Store", .5), ("Online", .3), ("Other", .2)]]
    pd.concat(rows).to_csv(refresh / "market_channel_sales.csv", index=False)
    return refresh, tmp_path / "history.csv"


def test_history_joins_extracts_and_honours_end(extracts):
    sales = load_history(*extracts)
    assert sales.index[0] == pd.Timestamp("2018-01-01") and sales.index[-1] == pd.Timestamp("2022-03-31")
    assert load_history(*extracts, end=pd.Timestamp("2022-02-10")).index[-1] == pd.Timestamp("2022-02-10")
    with pytest.raises(ValueError, match="before the requested"):
        load_history(*extracts, end=pd.Timestamp("2023-01-01"))


def test_history_rejects_gaps_and_changed_definitions(extracts):
    refresh, history = extracts
    daily = pd.read_csv(refresh / "daily_sales.csv")
    daily.drop(index=70).to_csv(refresh / "daily_sales.csv", index=False)
    with pytest.raises(ValueError, match="every date"):
        load_history(refresh, history)
    daily.assign(sales=daily.sales + 1).to_csv(refresh / "daily_sales.csv", index=False)
    with pytest.raises(AssertionError):
        load_history(refresh, history)


def test_signals_reconcile_channels(extracts):
    data = load_signals(extracts[0])
    assert list(data) == ["sales", "units", "orders", "Store", "Online"]
    np.testing.assert_allclose(data.Store, data.sales * .5)


def test_manifest_records_inputs_and_registers_run(extracts, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "summary.csv").write_text("a\n1\n")
    args = study_parser("test", out).parse_args(["--refresh-dir", str(extracts[0]), "--history-csv", str(extracts[1])])
    write_study_manifest(out, "study.py", args, pd.Timestamp("2022-03-31"), [28], ["calendar"])
    saved = json.loads((out / "manifest.json").read_text())
    assert saved["data_end"] == "2022-03-31" and saved["outputs"] == ["summary.csv"] and len(saved["inputs"]) == 2
    assert len(pd.read_csv(tmp_path / "experiments.csv")) == 1


def test_shorter_run_needs_its_own_folder(tmp_path):
    parser = study_parser("test", tmp_path / "saved")
    assert parser.parse_args([]).output_dir == tmp_path / "saved"
    with pytest.raises(SystemExit):
        parser.parse_args(["--end", "2026-10-31"])
    assert parser.parse_args(["--end", "2026-10-31", "--output-dir", str(tmp_path / "new")]).end == pd.Timestamp("2026-10-31")
