import json

import pandas as pd
import pytest

from freeze_challengers import SETS
from run_challenger_review import review, decision
from study_data import file_sha256


def test_decision_requires_lower_loss_four_wins_and_robustness():
    assert decision([2, 2, 2, 2, -1, -1]) == "eligible"
    assert decision([2, 2, 2, 0, 0, 0]) == "hold"
    assert decision([1, 1, 1, 1, -2, -2]) == "hold"
    assert decision([20, 1, 1, 1, -4, -4]) == "hold"
    assert decision([1] * 5) == "pending"


def freezes(root, family, offsets=range(6)):
    spec = SETS[family]
    for i in offsets:
        origin = pd.Timestamp("2026-12-14") + pd.Timedelta(days=28 * i)
        run = f"{spec['prefix']}_{origin:%Y%m%d}"
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=28)
        models = {"final_28d_seasonal_naive_production": [102.] * 28,
                  "challenger_28d_calendar": [100.] * 28}
        if family == "holidays":
            models["challenger_28d_holidays_recent25_timesfm25"] = [101.] * 28
            models["challenger_28d_holidays"] = [100.] * 28
        else:
            for name in ("calendar_magnitude", "calendar_grid_average"):
                models[f"challenger_28d_{name}"] = [90., 110.] * 14
        path = root / f"outputs_{run}" / "challenger_forecasts.csv"
        path.parent.mkdir()
        pd.concat([pd.DataFrame(dict(ds=dates, training_cutoff=origin, model_name=k, forecast=v,
                                     target="step", horizon=28)) for k, v in models.items()]).to_csv(path, index=False)
        reg = dict(run_id=run, status="frozen_before_scoring", origin=str(origin.date()),
                   rules=spec["rules"], decision_rule=spec["decision_rule"],
                   forecast_file=dict(name=path.name, sha256=file_sha256(path)))
        (root / f"{run}.json").write_text(json.dumps(reg))
    return pd.Series(100., index=pd.date_range("2026-12-15", periods=168))


def test_review_requires_complete_actuals_and_uses_registered_metric(tmp_path):
    actual = freezes(tmp_path, "calendar")
    pending = review(tmp_path, tmp_path, "calendar", actual.drop(actual.index[9]))
    assert pending["complete"] == 5
    assert pending["windows"][0]["status"] == "missing_actuals"
    assert all(row["decision"] == "pending" for row in pending["results"])
    report = review(tmp_path, tmp_path, "calendar", actual)
    assert report["complete"] == 6
    assert len(report["results"]) == 3
    for row in report["results"]:
        assert row["decision"] == "eligible"
        assert row["pooled_loss"] == 0
        assert row["reference_loss"] == pytest.approx(.02)
    assert review(tmp_path, tmp_path, "calendar", actual) == report


def test_holiday_must_beat_both_references_and_only_primary_is_eligible(tmp_path):
    actual = freezes(tmp_path, "holidays")
    freezes(tmp_path, "calendar")
    report = review(tmp_path, tmp_path, "holidays", actual)
    assert len(report["results"]) == 2
    assert {r["wins"] for r in report["results"]} == {0, 6}
    assert report["eligible"] == []


def test_review_does_not_substitute_off_schedule_or_tampered_windows(tmp_path):
    actual = freezes(tmp_path, "calendar", [0, 1, 2, 4, 5, 6])
    report = review(tmp_path, tmp_path, "calendar", actual)
    assert report["complete"] == 5
    assert report["windows"][3]["status"] == "missing_registration"
    next(tmp_path.glob("outputs_challengers_20261214/*.csv")).write_text("edited")
    with pytest.raises(ValueError, match="does not match registration"):
        review(tmp_path, tmp_path, "calendar", actual)
