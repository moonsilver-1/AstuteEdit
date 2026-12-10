"""Unified strictly chronological data loaders for IEEE IoT-J real-attack benchmarks.

Supported datasets (`load_dataset(name, mode="pilot"|"full")`):
  - "skab":     Skoltech Anomaly Benchmark (8 sensors, 1 Hz, real physical valve/pump faults)
  - "hai23":    HAI 23.05 HIL ICS Security Dataset (86 channels, 1 Hz, real cyber attacks + channel GT)
  - "lead1":    LEAD1.0 Commercial Smart Meters (84 meters, hourly 2016, real interval anomalies + channel GT)
  - "msu_ornl": MSU/ORNL Power System Attack Dataset (112 continuous PMU channels, 3-class Normal/Natural/Attack)
  - "batadal":  BATADAL Water Distribution SCADA Attacks (43 channels, hourly, real SCADA attacks)

All scalers are fitted STRICTLY on `X_train` only with strict split separation.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

from .hai_targets import HAI23_ATTACKS, build_channel_mask

DEFAULT_DATA_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data")
)


def list_datasets() -> List[str]:
    return ["skab", "hai23", "lead1", "msu_ornl", "batadal", "hai22", "hai22_to_23"]


def _make_scaler(scaler_type: str):
    if scaler_type == "robust":
        return RobustScaler()
    if scaler_type == "standard":
        return StandardScaler()
    raise ValueError(f"Unsupported scaler_type={scaler_type!r}; use 'robust' or 'standard'.")


def _fit_and_transform(
    X_train_raw: np.ndarray,
    X_val_raw: np.ndarray,
    X_test_raw: np.ndarray,
    scaler_type: str,
):
    scaler = _make_scaler(scaler_type)
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)
    return X_train, X_val, X_test, scaler


def _load_skab(data_root: str, mode: str, scaler_type: str, prefix_len: int = 400) -> Dict[str, Any]:
    """Load SKAB with official per-file causal commissioning-prefix normalization.

    Each SKAB run is recorded in a distinct valve/pump operating regime whose
    initial `prefix_len=400` s (strictly before first anomaly >= 557 s) serves as
    the causal commissioning baseline for that stream.
    """
    skab_dir = os.path.join(data_root, "skab", "data")
    if not os.path.isdir(skab_dir):
        raise FileNotFoundError(f"SKAB directory not found at {skab_dir}")

    train_df = pd.read_csv(os.path.join(skab_dir, "anomaly-free", "anomaly-free.csv"), sep=";")
    train_df["datetime"] = pd.to_datetime(train_df["datetime"])
    train_df = train_df.sort_values("datetime").reset_index(drop=True)
    channel_names = [c for c in train_df.columns if c != "datetime"]
    train_max_ts = train_df["datetime"].iloc[-1]

    # Exclude other/2.csv (first_anom=104 < prefix_len=400); all selected files have >= 557 clean initial steps
    if mode == "pilot":
        val_files = [os.path.join(skab_dir, "other", f"{i}.csv") for i in [6, 7, 8, 9]]
        test_files = [os.path.join(skab_dir, "valve1", f"{i}.csv") for i in [0, 1, 2, 3]]
    elif mode == "full":
        val_files = [os.path.join(skab_dir, "other", f"{i}.csv") for i in [6, 7, 8, 9, 10, 12, 14, 1, 4]]
        test_files = (
            [os.path.join(skab_dir, "valve1", f"{i}.csv") for i in range(16)]
            + [os.path.join(skab_dir, "valve2", f"{i}.csv") for i in range(4)]
        )
    else:
        raise ValueError(f"Unsupported mode={mode!r}; use 'pilot' or 'full'.")

    X_train_raw = train_df[channel_names].to_numpy(dtype=np.float32)
    train_scaler = _make_scaler(scaler_type)
    train_scaler.fit(X_train_raw[:prefix_len])
    X_train = train_scaler.transform(X_train_raw).astype(np.float32)

    def _load_prefix_scaled(paths: List[str], min_exclusive_ts: pd.Timestamp):
        xs, ys, eval_masks, bounds = [], [], [], []
        t_first, t_last = None, None
        cursor = min_exclusive_ts
        offset = 0
        for p in paths:
            df = pd.read_csv(p, sep=";")
            df["datetime"] = pd.to_datetime(df["datetime"])
            df = df[df["datetime"] > cursor].sort_values("datetime").reset_index(drop=True)
            if len(df) <= prefix_len:
                continue
            y_file = df["anomaly"].to_numpy(dtype=np.int64)
            assert np.all(y_file[:prefix_len] == 0), (
                f"SKAB file {p} has anomaly inside causal prefix [0:{prefix_len}]"
            )
            x_raw = df[channel_names].to_numpy(dtype=np.float32)
            sc = _make_scaler(scaler_type)
            sc.fit(x_raw[:prefix_len])
            x_scaled = sc.transform(x_raw).astype(np.float32)
            mask = np.zeros(len(df), dtype=bool)
            mask[prefix_len:] = True

            xs.append(x_scaled)
            ys.append(y_file)
            eval_masks.append(mask)
            bounds.append((offset, offset + len(df)))
            offset += len(df)
            cursor = df["datetime"].iloc[-1]
            if t_first is None:
                t_first = str(df["datetime"].iloc[0])
            t_last = str(df["datetime"].iloc[-1])
        return (
            np.concatenate(xs, axis=0),
            np.concatenate(ys, axis=0),
            np.concatenate(eval_masks, axis=0),
            bounds,
            (t_first, t_last),
        )

    X_val, y_val, val_eval_mask, val_bounds, val_range = _load_prefix_scaled(val_files, train_max_ts)
    X_test, y_test, test_eval_mask, test_bounds, test_range = _load_prefix_scaled(
        test_files, pd.Timestamp(val_range[1])
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "y_channel_test": None,
        "channel_names": channel_names,
        "meta": {
            "dataset": "skab",
            "mode": mode,
            "sampling_hz": 1.0,
            "scaler_type": scaler_type,
            "scaler": train_scaler,
            "scaler_fit_on": "per_file_causal_prefix",
            "prefix_len": prefix_len,
            "train_file_boundaries": [(0, len(X_train))],
            "val_file_boundaries": val_bounds,
            "test_file_boundaries": test_bounds,
            "val_eval_mask": val_eval_mask,
            "test_eval_mask": test_eval_mask,
            "train_time_range": (str(train_df["datetime"].iloc[0]), str(train_df["datetime"].iloc[-1])),
            "val_time_range": val_range,
            "test_time_range": test_range,
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "val_anomaly_rate": float(y_val.mean()),
            "test_anomaly_rate": float(y_test.mean()),
            "y_channel_val": None,
            "notes": (
                f"SKAB per-file causal commissioning-prefix protocol (prefix_len={prefix_len}); "
                "each file scaler fit strictly on its initial normal prefix."
            ),
        },
    }


def _load_hai23(data_root: str, mode: str, scaler_type: str) -> Dict[str, Any]:
    hai_dir = os.path.join(data_root, "hai-23.05")
    if not os.path.isdir(hai_dir):
        raise FileNotFoundError(f"HAI-23.05 directory not found at {hai_dir}")

    train_df = pd.read_csv(os.path.join(hai_dir, "hai-train1.csv"))
    channel_names = [c for c in train_df.columns if c != "timestamp"]

    test1_df = pd.read_csv(os.path.join(hai_dir, "hai-test1.csv"))
    label1_df = pd.read_csv(os.path.join(hai_dir, "label-test1.csv"))
    assert len(test1_df) == len(label1_df), "hai-test1 and label-test1 length mismatch"

    if mode == "pilot":
        train_df = train_df.iloc[-60000:].reset_index(drop=True)
        mid = len(test1_df) // 2
        val_df = test1_df.iloc[:mid].reset_index(drop=True)
        y_val = label1_df["label"].to_numpy(dtype=np.int64)[:mid]
        test_df = test1_df.iloc[mid:].reset_index(drop=True)
        y_test = label1_df["label"].to_numpy(dtype=np.int64)[mid:]
    elif mode == "full":
        val_df = test1_df
        y_val = label1_df["label"].to_numpy(dtype=np.int64)
        test_df = pd.read_csv(os.path.join(hai_dir, "hai-test2.csv"))
        label2_df = pd.read_csv(os.path.join(hai_dir, "label-test2.csv"))
        assert len(test_df) == len(label2_df), "hai-test2 and label-test2 length mismatch"
        y_test = label2_df["label"].to_numpy(dtype=np.int64)
    else:
        raise ValueError(f"Unsupported mode={mode!r}; use 'pilot' or 'full'.")

    X_train_raw = train_df[channel_names].to_numpy(dtype=np.float32)
    X_val_raw = val_df[channel_names].to_numpy(dtype=np.float32)
    X_test_raw = test_df[channel_names].to_numpy(dtype=np.float32)

    X_train, X_val, X_test, scaler = _fit_and_transform(
        X_train_raw, X_val_raw, X_test_raw, scaler_type
    )

    y_channel_val = build_channel_mask(val_df["timestamp"], y_val, channel_names)
    y_channel_test = build_channel_mask(test_df["timestamp"], y_test, channel_names)

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "y_channel_test": y_channel_test,
        "channel_names": channel_names,
        "meta": {
            "dataset": "hai23",
            "mode": mode,
            "sampling_hz": 1.0,
            "scaler_type": scaler_type,
            "scaler": scaler,
            "scaler_fit_on": "X_train_only",
            "train_time_range": (str(train_df["timestamp"].iloc[0]), str(train_df["timestamp"].iloc[-1])),
            "val_time_range": (str(val_df["timestamp"].iloc[0]), str(val_df["timestamp"].iloc[-1])),
            "test_time_range": (str(test_df["timestamp"].iloc[0]), str(test_df["timestamp"].iloc[-1])),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "val_anomaly_rate": float(y_val.mean()),
            "test_anomaly_rate": float(y_test.mean()),
            "y_channel_val": y_channel_val,
            "attack_events": HAI23_ATTACKS,
            "notes": "HAI 23.05 HIL cyber-physical testbed; strict chronological train1 -> test1 -> test2.",
        },
    }


def _load_lead1(data_root: str, mode: str, scaler_type: str) -> Dict[str, Any]:
    npz_path = os.path.join(data_root, "lead1", "lead1_panel84.npz")
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"LEAD1 panel NPZ not found at {npz_path}")

    z = np.load(npz_path, allow_pickle=False)
    X_all = z["X"].astype(np.float32)
    Y_all = z["Y"].astype(np.int64)
    ts = z["timestamps"]
    ch_names = [str(c) for c in z["channel_names"]]

    if mode == "pilot":
        X_all = X_all[:, :24]
        Y_all = Y_all[:, :24]
        ch_names = ch_names[:24]
    elif mode != "full":
        raise ValueError(f"Unsupported mode={mode!r}; use 'pilot' or 'full'.")

    # Strict 2016 chronological split:
    # train = Jan-May (0:3648), val = Jun-Jul (3648:5112), test = Aug-Dec (5112:8784)
    i_tr_end = 3648
    i_va_end = 5112

    X_train_raw = X_all[:i_tr_end].copy()
    Y_train_cell = Y_all[:i_tr_end]
    # Cleanse the ~1.6% labeled training anomalies in X_train using train-only linear interpolation
    for c in range(X_train_raw.shape[1]):
        bad = Y_train_cell[:, c] == 1
        if np.any(bad) and not np.all(bad):
            idx = np.arange(i_tr_end)
            X_train_raw[bad, c] = np.interp(idx[bad], idx[~bad], X_train_raw[~bad, c])

    X_val_raw = X_all[i_tr_end:i_va_end]
    y_channel_val = Y_all[i_tr_end:i_va_end]
    y_val = (y_channel_val.sum(axis=1) > 0).astype(np.int64)

    X_test_raw = X_all[i_va_end:]
    y_channel_test = Y_all[i_va_end:]
    y_test = (y_channel_test.sum(axis=1) > 0).astype(np.int64)

    X_train, X_val, X_test, scaler = _fit_and_transform(
        X_train_raw, X_val_raw, X_test_raw, scaler_type
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "y_channel_test": y_channel_test,
        "channel_names": ch_names,
        "meta": {
            "dataset": "lead1",
            "mode": mode,
            "sampling_hz": 1.0 / 3600.0,
            "scaler_type": scaler_type,
            "scaler": scaler,
            "scaler_fit_on": "X_train_only",
            "train_time_range": (str(ts[0]), str(ts[i_tr_end - 1])),
            "val_time_range": (str(ts[i_tr_end]), str(ts[i_va_end - 1])),
            "test_time_range": (str(ts[i_va_end]), str(ts[-1])),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "val_anomaly_rate": float(y_val.mean()),
            "test_anomaly_rate": float(y_test.mean()),
            "val_cell_anomaly_rate": float(y_channel_val.mean()),
            "test_cell_anomaly_rate": float(y_channel_test.mean()),
            "y_channel_val": y_channel_val,
            "notes": "LEAD1.0 real commercial smart meters (hourly 2016); cell-level interval labels.",
        },
    }


def _load_msu_ornl(data_root: str, mode: str, scaler_type: str) -> Dict[str, Any]:
    msu_dir = os.path.join(data_root, "msu_ornl", "triple")
    if not os.path.isdir(msu_dir):
        raise FileNotFoundError(f"MSU/ORNL triple directory not found at {msu_dir}")

    if mode == "pilot":
        tr_ids, va_ids, te_ids = [1, 2, 3], [10], [13]
    elif mode == "full":
        tr_ids, va_ids, te_ids = list(range(1, 10)), [10, 11, 12], [13, 14, 15]
    else:
        raise ValueError(f"Unsupported mode={mode!r}; use 'pilot' or 'full'.")

    def _read_group(ids: List[int]):
        dfs = [pd.read_csv(os.path.join(msu_dir, f"data{i}.csv")) for i in ids]
        df = pd.concat(dfs, ignore_index=True)
        # Keep ONLY finite continuous physical PMU channels (drop Z=inf, status bitmasks R*:S, and discrete logs)
        drop_cols = {
            "marker",
            "R1-PA:Z", "R2-PA:Z", "R3-PA:Z", "R4-PA:Z",
            "R1:S", "R2:S", "R3:S", "R4:S",
            "control_panel_log1", "control_panel_log2", "control_panel_log3", "control_panel_log4",
            "relay1_log", "relay2_log", "relay3_log", "relay4_log",
            "snort_log1", "snort_log2", "snort_log3", "snort_log4",
        }
        ch_cols = [c for c in df.columns if c not in drop_cols]
        X = df[ch_cols].to_numpy(dtype=np.float32)
        m = df["marker"].to_numpy()
        y3 = np.where(m == "Attack", 2, np.where(m == "Natural", 1, 0)).astype(np.int64)
        y_atk = (y3 == 2).astype(np.int64)
        return X, y_atk, y3, ch_cols

    X_tr_all, _, y3_tr, ch_names = _read_group(tr_ids)
    X_train_raw = X_tr_all[y3_tr == 0]
    X_val_raw, y_val, y3_val, _ = _read_group(va_ids)
    X_test_raw, y_test, y3_test, _ = _read_group(te_ids)

    scaler = _make_scaler(scaler_type)
    scaler.fit(X_train_raw)
    # Apply physical scale floor for steady-state zero-sequence PMU channels (IQR==0 in NoEvents)
    if hasattr(scaler, "scale_"):
        v_scales = [scaler.scale_[i] for i, c in enumerate(ch_names) if c.endswith(":V") and scaler.scale_[i] > 1.0]
        v_floor = float(np.median(v_scales)) if v_scales else 1000.0
        for i, c in enumerate(ch_names):
            if np.all(X_train_raw[:, i] == X_train_raw[0, i]):
                if c.endswith(":V"):
                    scaler.scale_[i] = max(v_floor, 1000.0)
                elif c.endswith(":VH"):
                    scaler.scale_[i] = 180.0
                else:
                    scaler.scale_[i] = 1.0

    X_train = scaler.transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)
    X_tr_all_scaled = scaler.transform(X_tr_all).astype(np.float32)

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "y_channel_test": None,
        "channel_names": ch_names,
        "meta": {
            "dataset": "msu_ornl",
            "mode": mode,
            "sampling_hz": 120.0,
            "scaler_type": scaler_type,
            "scaler": scaler,
            "scaler_fit_on": "X_train_only",
            "train_time_range": (f"scenario_{tr_ids[0]:02d}", f"scenario_{tr_ids[-1]:02d}"),
            "val_time_range": (f"scenario_{va_ids[0]:02d}", f"scenario_{va_ids[-1]:02d}"),
            "test_time_range": (f"scenario_{te_ids[0]:02d}", f"scenario_{te_ids[-1]:02d}"),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "val_anomaly_rate": float(y_val.mean()),
            "test_anomaly_rate": float(y_test.mean()),
            "X_train_3class": X_tr_all_scaled,
            "y_train_3class": y3_tr,
            "y_val_3class": y3_val,
            "y_test_3class": y3_test,
            "class_map": {0: "NoEvents", 1: "NaturalFault", 2: "CyberAttack"},
            "notes": "MSU/ORNL HIL PMU benchmark (108 finite continuous channels); supports Attack vs Natural Fault disentanglement.",
        },
    }


# Inclusive hourly intervals in the organizers' Training Dataset 2 event table:
# https://www.batadal.net/images/Attacks_TrainingDataset2.png
BATADAL_DATASET04_INTERVALS = (
    ("2016-09-13 23:00", "2016-09-16 00:00"),
    ("2016-09-26 11:00", "2016-09-27 10:00"),
    ("2016-10-09 09:00", "2016-10-11 20:00"),
    ("2016-10-29 19:00", "2016-11-02 16:00"),
    ("2016-11-26 17:00", "2016-11-29 04:00"),
    ("2016-12-06 07:00", "2016-12-10 04:00"),
    ("2016-12-14 15:00", "2016-12-19 04:00"),
)


def _load_batadal(data_root: str, mode: str, scaler_type: str) -> Dict[str, Any]:
    bat_dir = os.path.join(data_root, "batadal")
    if not os.path.isdir(bat_dir):
        raise FileNotFoundError(f"BATADAL directory not found at {bat_dir}")

    df_tr = pd.read_csv(os.path.join(bat_dir, "BATADAL_dataset03.csv"))
    df_ev = pd.read_csv(os.path.join(bat_dir, "BATADAL_dataset04.csv"))
    df_tr.columns = [c.strip() for c in df_tr.columns]
    df_ev.columns = [c.strip() for c in df_ev.columns]

    channel_names = [c for c in df_tr.columns if c not in ("DATETIME", "ATT_FLAG")]
    if mode == "pilot":
        df_tr = df_tr.iloc[-4000:].reset_index(drop=True)
    elif mode != "full":
        raise ValueError(f"Unsupported mode={mode!r}; use 'pilot' or 'full'.")

    mid = len(df_ev) // 2
    df_val = df_ev.iloc[:mid].reset_index(drop=True)
    df_test = df_ev.iloc[mid:].reset_index(drop=True)
    # ATT_FLAG=-999 is unlabeled. Use the published event times for evaluation.
    hourly = pd.to_datetime(df_ev["DATETIME"], format="%d/%m/%y %H")
    labels = np.zeros(len(hourly), dtype=np.int64)
    for start, stop in BATADAL_DATASET04_INTERVALS:
        labels[hourly.between(pd.Timestamp(start), pd.Timestamp(stop))] = 1

    X_train_raw = df_tr[channel_names].to_numpy(dtype=np.float32)
    X_val_raw = df_val[channel_names].to_numpy(dtype=np.float32)
    y_val = labels[:mid]
    X_test_raw = df_test[channel_names].to_numpy(dtype=np.float32)
    y_test = labels[mid:]

    X_train, X_val, X_test, scaler = _fit_and_transform(
        X_train_raw, X_val_raw, X_test_raw, scaler_type
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "y_channel_test": None,
        "channel_names": channel_names,
        "meta": {
            "dataset": "batadal",
            "mode": mode,
            "sampling_hz": 1.0 / 3600.0,
            "scaler_type": scaler_type,
            "scaler": scaler,
            "scaler_fit_on": "X_train_only",
            "train_time_range": (
                str(pd.to_datetime(df_tr["DATETIME"].iloc[0], format="%d/%m/%y %H")),
                str(pd.to_datetime(df_tr["DATETIME"].iloc[-1], format="%d/%m/%y %H")),
            ),
            "val_time_range": (
                str(pd.to_datetime(df_val["DATETIME"].iloc[0], format="%d/%m/%y %H")),
                str(pd.to_datetime(df_val["DATETIME"].iloc[-1], format="%d/%m/%y %H")),
            ),
            "test_time_range": (
                str(pd.to_datetime(df_test["DATETIME"].iloc[0], format="%d/%m/%y %H")),
                str(pd.to_datetime(df_test["DATETIME"].iloc[-1], format="%d/%m/%y %H")),
            ),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "val_anomaly_rate": float(y_val.mean()),
            "test_anomaly_rate": float(y_test.mean()),
            "y_channel_val": None,
            "notes": "Training on dataset03; validation/test are chronological halves of dataset04. Labels use the published event intervals.",
        },
    }



HAI22_TO_23_RENAME = {
    "P1_B2004": "x1001_05_SETPOINT_OUT",
    "P1_B2016": "x1001_15_ASSIGN_OUT",
    "P1_B3004": "x1002_07_SETPOINT_OUT",
    "P1_B3005": "x1002_08_SETPOINT_OUT",
    "P1_B400B": "x1003_10_SETPOINT_OUT",
    "P1_B4022": "x1003_18_SETPOINT_OUT",
    "P1_B4002": "x1003_24_SUM_OUT",
}


def _load_hai22(data_root: str, mode: str, scaler_type: str) -> Dict[str, Any]:
    hai22_dir = os.path.join(data_root, "hai-22.04")
    if not os.path.isdir(hai22_dir):
        raise FileNotFoundError(f"HAI-22.04 directory not found at {hai22_dir}")

    # Strict chronological order: train1 (Jul 11-12) < test2 (Jul 13-14) < test3 (Jul 14-15) < test4 (Jul 15-17)
    train_df = pd.read_csv(os.path.join(hai22_dir, "train1.csv"))
    channel_names = [c for c in train_df.columns if c not in ("timestamp", "Attack")]
    val_df = pd.read_csv(os.path.join(hai22_dir, "test2.csv"))
    if mode == "pilot":
        train_df = train_df.iloc[-60000:].reset_index(drop=True)
        test_df = pd.read_csv(os.path.join(hai22_dir, "test3.csv"))
    elif mode == "full":
        test_df = pd.concat(
            [
                pd.read_csv(os.path.join(hai22_dir, "test3.csv")),
                pd.read_csv(os.path.join(hai22_dir, "test4.csv")),
            ],
            ignore_index=True,
        )
    else:
        raise ValueError(f"Unsupported mode={mode!r}; use 'pilot' or 'full'.")

    X_train_raw = train_df[channel_names].to_numpy(dtype=np.float32)
    X_val_raw = val_df[channel_names].to_numpy(dtype=np.float32)
    y_val = val_df["Attack"].to_numpy(dtype=np.int64)
    X_test_raw = test_df[channel_names].to_numpy(dtype=np.float32)
    y_test = test_df["Attack"].to_numpy(dtype=np.int64)

    X_train, X_val, X_test, scaler = _fit_and_transform(
        X_train_raw, X_val_raw, X_test_raw, scaler_type
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "y_channel_test": None,
        "channel_names": channel_names,
        "meta": {
            "dataset": "hai22",
            "mode": mode,
            "sampling_hz": 1.0,
            "scaler_type": scaler_type,
            "scaler": scaler,
            "scaler_fit_on": "X_train_only",
            "train_time_range": (str(train_df["timestamp"].iloc[0]), str(train_df["timestamp"].iloc[-1])),
            "val_time_range": (str(val_df["timestamp"].iloc[0]), str(val_df["timestamp"].iloc[-1])),
            "test_time_range": (str(test_df["timestamp"].iloc[0]), str(test_df["timestamp"].iloc[-1])),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "val_anomaly_rate": float(y_val.mean()),
            "test_anomaly_rate": float(y_test.mean()),
            "y_channel_val": None,
            "notes": "HAI 22.04 HIL CPS benchmark; strict chronological train1 -> test2 -> test3(+test4).",
        },
    }


def _load_hai22_to_23(data_root: str, mode: str, scaler_type: str) -> Dict[str, Any]:
    """Zero-shot cross-version plant transfer: train/val on HAI 22.04 (2021) -> test on HAI 23.05 (2022)."""
    hai22_dir = os.path.join(data_root, "hai-22.04")
    hai23_dir = os.path.join(data_root, "hai-23.05")
    if not os.path.isdir(hai22_dir) or not os.path.isdir(hai23_dir):
        raise FileNotFoundError("Both hai-22.04 and hai-23.05 directories are required for hai22_to_23")

    if mode == "pilot":
        train_df = pd.read_csv(os.path.join(hai22_dir, "train1.csv"))
        val_df = pd.read_csv(os.path.join(hai22_dir, "test2.csv"))
        test_df = pd.read_csv(os.path.join(hai23_dir, "hai-test1.csv"))
        y_test = pd.read_csv(os.path.join(hai23_dir, "label-test1.csv"))["label"].to_numpy(dtype=np.int64)
    elif mode == "full":
        train_df = pd.concat(
            [pd.read_csv(os.path.join(hai22_dir, f"train{i}.csv")) for i in [1, 2, 3]],
            ignore_index=True,
        )
        val_df = pd.concat(
            [pd.read_csv(os.path.join(hai22_dir, f"test{i}.csv")) for i in [2, 3, 4]],
            ignore_index=True,
        )
        test_df = pd.concat(
            [
                pd.read_csv(os.path.join(hai23_dir, "hai-test1.csv")),
                pd.read_csv(os.path.join(hai23_dir, "hai-test2.csv")),
            ],
            ignore_index=True,
        )
        y_test = np.concatenate([
            pd.read_csv(os.path.join(hai23_dir, "label-test1.csv"))["label"].to_numpy(dtype=np.int64),
            pd.read_csv(os.path.join(hai23_dir, "label-test2.csv"))["label"].to_numpy(dtype=np.int64),
        ])
    else:
        raise ValueError(f"Unsupported mode={mode!r}; use 'pilot' or 'full'.")

    train_df = train_df.rename(columns=HAI22_TO_23_RENAME)
    val_df = val_df.rename(columns=HAI22_TO_23_RENAME)

    # Align strictly on the 85 shared physical SCADA channels in HAI-23.05 order
    c22 = set(train_df.columns) - {"timestamp", "Attack"}
    # Exclude 3 OPC-UA status flags re-encoded from 0 (HAI-22.04) to bitmask 524320 (HAI-23.05)
    incompat_flags = {"P1_PIT01_HH", "P1_SOL01D", "P1_SOL03D"}
    channel_names = [c for c in test_df.columns if c != "timestamp" and c in c22 and c not in incompat_flags]

    X_train_raw = train_df[channel_names].to_numpy(dtype=np.float32)
    X_val_raw = val_df[channel_names].to_numpy(dtype=np.float32)
    y_val = val_df["Attack"].to_numpy(dtype=np.int64)
    X_test_raw = test_df[channel_names].to_numpy(dtype=np.float32)

    X_train, X_val, X_test, scaler = _fit_and_transform(
        X_train_raw, X_val_raw, X_test_raw, scaler_type
    )
    y_channel_test = build_channel_mask(test_df["timestamp"], y_test, channel_names)

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "y_channel_test": y_channel_test,
        "channel_names": channel_names,
        "meta": {
            "dataset": "hai22_to_23",
            "mode": mode,
            "sampling_hz": 1.0,
            "scaler_type": scaler_type,
            "scaler": scaler,
            "scaler_fit_on": "X_train_only",
            "train_time_range": (str(train_df["timestamp"].iloc[0]), str(train_df["timestamp"].iloc[-1])),
            "val_time_range": (str(val_df["timestamp"].iloc[0]), str(val_df["timestamp"].iloc[-1])),
            "test_time_range": (str(test_df["timestamp"].iloc[0]), str(test_df["timestamp"].iloc[-1])),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "val_anomaly_rate": float(y_val.mean()),
            "test_anomaly_rate": float(y_test.mean()),
            "y_channel_val": None,
            "notes": "Zero-shot cross-version plant transfer: HAI 22.04 (2021) -> HAI 23.05 (2022), 82 aligned channels (3 re-encoded 524320 flags excluded).",
        },
    }


def load_dataset(
    name: str,
    mode: str = "pilot",
    scaler_type: str = "robust",
    data_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Load a strictly chronological real-world dataset."""
    root = data_root or DEFAULT_DATA_ROOT
    key = name.lower().strip()
    if key == "skab":
        return _load_skab(root, mode=mode, scaler_type=scaler_type)
    if key in ("hai23", "hai", "hai-23.05"):
        return _load_hai23(root, mode=mode, scaler_type=scaler_type)
    if key in ("lead1", "lead"):
        return _load_lead1(root, mode=mode, scaler_type=scaler_type)
    if key in ("msu_ornl", "msu"):
        return _load_msu_ornl(root, mode=mode, scaler_type=scaler_type)
    if key == "batadal":
        return _load_batadal(root, mode=mode, scaler_type=scaler_type)
    if key in ("hai22", "hai-22.04"):
        return _load_hai22(root, mode=mode, scaler_type=scaler_type)
    if key in ("hai22_to_23", "hai22->23"):
        return _load_hai22_to_23(root, mode=mode, scaler_type=scaler_type)
    raise ValueError(f"Unknown dataset {name!r}. Available: {list_datasets()}")
