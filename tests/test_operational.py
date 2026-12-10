"""Unit & real-data tests for src/data/operational.py."""

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data import load_dataset, eval_lead1_operational_impact, eval_cps_control_impact


def test_dummy_operational():
    d_lead = load_dataset("lead1", mode="pilot")
    # 1) Identity sanitization should produce zero clean drift and 0% forecast change
    res_id = eval_lead1_operational_impact(d_lead, d_lead["X_test"])
    assert res_id["clean_tou_bill_drift_usd"] == 0.0
    assert res_id["clean_feeder_peak_drift_pct"] == 0.0
    assert abs(res_id["forecast_h1_rmse_red_pct"]) < 1e-6

    # 2) Counterfactual recovery check: corrupted input vs clean recovery
    X_true = d_lead["X_test"].copy()
    X_corrupt = X_true.copy()
    X_corrupt[:200, :5] += 5.0
    d_fake = dict(d_lead)
    d_fake["X_test"] = X_corrupt
    res_cf = eval_lead1_operational_impact(d_fake, X_true, X_true=X_true)
    assert res_cf["feeder_peak_err_san_pct"] == 0.0
    assert res_cf["tou_bill_err_san_usd"] == 0.0
    assert res_cf["tou_bill_err_raw_usd"] > 0.0
    print("[PASS] LEAD1 dummy & counterfactual operational test:", {k: round(v, 3) for k, v in res_cf.items() if "err" in k or "red" in k})


@pytest.mark.parametrize("name", ["hai23", "batadal"])
def test_cps_operational(name):
    data = load_dataset(name, mode="pilot")
    result = eval_cps_control_impact(data, data["y_test"], data["X_test"])
    assert result["false_alarms_per_24h"] == 0.0
    assert result["event_detection_rate"] == 1.0
    assert result["ttd_mean_sec"] == 0.0
    assert abs(result["control_dev_clean_delta"]) < 1e-9


def test_batadal_event_labels_include_unflagged_intervals():
    data = load_dataset("batadal", mode="pilot")
    assert int(data["y_val"].sum()) == 74
    assert int(data["y_test"].sum()) == 418


if __name__ == "__main__":
    test_dummy_operational()
    for dataset in ("hai23", "batadal"):
        test_cps_operational(dataset)
    test_batadal_event_labels_include_unflagged_intervals()
    print("ALL OPERATIONAL IMPACT TESTS PASSED!")
