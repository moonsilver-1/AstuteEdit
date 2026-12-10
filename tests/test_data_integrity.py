"""Integrity, chronology, and anti-leakage tests for all 5 datasets."""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data import load_dataset, list_datasets, get_clean_counterfactual_spans, evaluate_counterfactual_recovery


def check_dataset(name: str, mode: str):
    d = load_dataset(name, mode=mode)
    X_train, X_val, y_val, X_test, y_test = (
        d["X_train"], d["X_val"], d["y_val"], d["X_test"], d["y_test"]
    )
    meta = d["meta"]

    assert X_train.ndim == 2 and X_val.ndim == 2 and X_test.ndim == 2
    C = len(d["channel_names"])
    assert X_train.shape[1] == C and X_val.shape[1] == C and X_test.shape[1] == C
    assert len(y_val) == len(X_val) and len(y_test) == len(X_test)
    assert X_train.dtype == np.float32 and X_val.dtype == np.float32 and X_test.dtype == np.float32

    for arr_name, arr in [("X_train", X_train), ("X_val", X_val), ("X_test", X_test)]:
        assert np.all(np.isfinite(arr)), f"{name}/{mode} {arr_name} contains NaN or Inf"

    # Strict temporal ordering for timestamped datasets
    if name != "msu_ornl":
        t_tr_0, t_tr_1 = pd.Timestamp(meta["train_time_range"][0]), pd.Timestamp(meta["train_time_range"][1])
        t_va_0, t_va_1 = pd.Timestamp(meta["val_time_range"][0]), pd.Timestamp(meta["val_time_range"][1])
        t_te_0, t_te_1 = pd.Timestamp(meta["test_time_range"][0]), pd.Timestamp(meta["test_time_range"][1])
        if name == "hai22_to_23":
            assert t_tr_1 < t_te_0 and t_va_1 < t_te_0
        else:
            assert t_tr_0 < t_tr_1 < t_va_0 <= t_va_1 < t_te_0 < t_te_1, (
                f"Chronology violated for {name}/{mode}: {meta['train_time_range']} | "
                f"{meta['val_time_range']} | {meta['test_time_range']}"
            )
    else:
        assert len(np.unique(meta["y_test_3class"])) == 3

    assert 0.0 < meta["val_anomaly_rate"] < 1.0, f"{name}/{mode} val_anomaly_rate invalid"
    assert 0.0 < meta["test_anomaly_rate"] < 1.0, f"{name}/{mode} test_anomaly_rate invalid"
    if name == "skab":
        assert meta["scaler_fit_on"] == "per_file_causal_prefix"
        assert meta["prefix_len"] == 400
        assert len(meta["test_file_boundaries"]) >= 4
        for s, e in meta["val_file_boundaries"]:
            assert np.all(y_val[s:s + meta["prefix_len"]] == 0)
        for s, e in meta["test_file_boundaries"]:
            assert np.all(y_test[s:s + meta["prefix_len"]] == 0)
    else:
        assert meta["scaler_fit_on"] == "X_train_only"
    if name != "skab":
        med_abs = np.median(np.abs(np.median(X_train, axis=0)))
        assert med_abs < 1e-4, f"{name}/{mode} X_train median not centered ({med_abs})"
    else:
        va_n = X_val[y_val == 0]
        te_n = X_test[y_test == 0]
        assert np.median(np.abs(np.median(va_n, axis=0))) < 1.0
        assert np.median(np.abs(np.median(te_n, axis=0))) < 1.0

    if name in ("hai23", "hai22_to_23"):
        yc = d["y_channel_test"]
        assert yc is not None and yc.shape == X_test.shape
        atk_rows = y_test == 1
        assert (yc[atk_rows].sum(axis=1) >= 1).mean() == 1.0
    elif name == "lead1":
        yc = d["y_channel_test"]
        assert yc is not None and yc.shape == X_test.shape
        assert np.array_equal((yc.sum(axis=1) > 0).astype(np.int64), y_test)

    print(
        f"[PASS] {name:8s} ({mode:5s}) | "
        f"train={X_train.shape} val={X_val.shape} (pos={meta['val_anomaly_rate']:.3f}) "
        f"test={X_test.shape} (pos={meta['test_anomaly_rate']:.3f}) | "
        f"ch_gt={'YES' if d['y_channel_test'] is not None else 'NO'}"
    )


if __name__ == "__main__":
    for nm in list_datasets():
        for md in ["pilot", "full"]:
            check_dataset(nm, md)

    for cf_nm in ["hai23", "batadal", "lead1"]:
        cf = get_clean_counterfactual_spans(load_dataset(cf_nm, mode="pilot"), n_windows=60)
        assert cf["windows_clean"].shape[0] == 60
        assert int(cf["masks"].sum()) > 0
        ev = evaluate_counterfactual_recovery(
            cf["windows_clean"], np.zeros_like(cf["windows_clean"]), cf["masks"], cf["span_lengths"], cf["scaler"]
        )
        assert ev["norm"]["masked_mae"] > 0 and "phys" in ev
        print(f"[PASS] counterfactual {cf_nm:8s} | shape={cf['windows_clean'].shape} masked={ev['n_masked_points']}")
    print("ALL DATA INTEGRITY TESTS PASSED!")
