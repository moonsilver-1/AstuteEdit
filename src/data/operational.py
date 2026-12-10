"""Operational & control-safety impact evaluators (zero synthetic data).

1. `eval_lead1_operational_impact`: Aggregates real commercial smart meters in
   LEAD1.0 into a distribution feeder and evaluates:
   - Feeder Aggregate Peak Demand Error / Distortion (%)
   - Time-of-Use (TOU) Commercial Billing Distortion ($ and %)
   - Downstream 1-step and 24-step Feeder Load Forecasting RMSE (Ridge fit strictly on X_train)
2. `eval_cps_control_impact`: Evaluates real CPS/ICS operator & control safety impact:
   - False-Alarm Operator Fatigue Rate (false alarm events per 24h)
   - Time-to-Detect (TTD in seconds: mean, median, p90, event detection rate)
   - Safety-Envelope Excursion & Control-Loop Deviation (attack reduction vs clean preservation)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


# Standard 3-tier Commercial TOU Tariff ($/kWh): Off-Peak / Mid-Peak / On-Peak
DEFAULT_TOU_RATES = {
    "off_peak": 0.10,  # 00:00-06:59, 22:00-23:59 (and weekends)
    "mid_peak": 0.16,  # 07:00-11:59, 18:00-21:59 weekdays
    "on_peak": 0.28,   # 12:00-17:59 weekdays
}


def _build_tou_rate_vector(start_ts: str, n_hours: int, rates: Dict[str, float]) -> np.ndarray:
    ts = pd.date_range(pd.Timestamp(start_ts), periods=n_hours, freq="1h")
    hours = ts.hour.to_numpy()
    dow = ts.dayofweek.to_numpy()  # 0=Mon .. 6=Sun
    is_wkday = dow < 5
    r = np.full(n_hours, rates["off_peak"], dtype=np.float64)
    mid_mask = is_wkday & (((hours >= 7) & (hours < 12)) | ((hours >= 18) & (hours < 22)))
    peak_mask = is_wkday & (hours >= 12) & (hours < 18)
    r[mid_mask] = rates["mid_peak"]
    r[peak_mask] = rates["on_peak"]
    return r


def _fit_feeder_forecaster(
    feeder_train: np.ndarray,
    start_ts: str,
    horizon: int,
    lags: int = 24,
) -> Ridge:
    """Fit a causal linear/Ridge feeder load forecaster strictly on X_train."""
    n = len(feeder_train)
    ts = pd.date_range(pd.Timestamp(start_ts), periods=n, freq="1h")
    hrs = ts.hour.to_numpy()
    sin_h = np.sin(2 * np.pi * hrs / 24.0)
    cos_h = np.cos(2 * np.pi * hrs / 24.0)

    X_rows, y_rows = [], []
    for t in range(lags, n - horizon):
        feats = np.concatenate([
            feeder_train[t - lags : t],
            [sin_h[t + horizon], cos_h[t + horizon]],
        ])
        X_rows.append(feats)
        y_rows.append(feeder_train[t + horizon])
    X_mat = np.asarray(X_rows, dtype=np.float64)
    y_vec = np.asarray(y_rows, dtype=np.float64)
    model = Ridge(alpha=10.0)
    model.fit(X_mat, y_vec)
    return model


def _forecast_feeder(
    model: Ridge,
    feeder_series: np.ndarray,
    start_ts: str,
    horizon: int,
    lags: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (predictions, target_indices) strictly causally."""
    n = len(feeder_series)
    ts = pd.date_range(pd.Timestamp(start_ts), periods=n, freq="1h")
    hrs = ts.hour.to_numpy()
    sin_h = np.sin(2 * np.pi * hrs / 24.0)
    cos_h = np.cos(2 * np.pi * hrs / 24.0)

    X_rows, tgt_idx = [], []
    for t in range(lags, n - horizon):
        feats = np.concatenate([
            feeder_series[t - lags : t],
            [sin_h[t + horizon], cos_h[t + horizon]],
        ])
        X_rows.append(feats)
        tgt_idx.append(t + horizon)
    preds = model.predict(np.asarray(X_rows, dtype=np.float64))
    return preds, np.asarray(tgt_idx, dtype=np.int64)


def eval_lead1_operational_impact(
    dataset_dict: Dict[str, Any],
    X_sanitized: np.ndarray,
    X_true: Optional[np.ndarray] = None,
    tou_rates: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Evaluate Commercial Feeder Peak, TOU Billing, and Downstream Forecast RMSE on LEAD1.0.

    Args:
        dataset_dict: Output of `load_dataset("lead1", ...)`.
        X_sanitized: Sanitized test matrix of shape `(N_test, C)` in scaled space.
        X_true: Optional counterfactual clean ground-truth matrix `(N_test, C)` in scaled space.
            If `None`, evaluates clean-hour preservation (`y_test == 0`), anomalous-hour
            peak/billing suppression, and clean-target downstream feeder forecast RMSE (`y_test[t+h]==0`).
        tou_rates: Optional dict with `off_peak`, `mid_peak`, `on_peak` ($/kWh).
    """
    rates = tou_rates or DEFAULT_TOU_RATES
    meta = dataset_dict["meta"]
    scaler = meta["scaler"]
    X_train = dataset_dict["X_train"]
    X_test = dataset_dict["X_test"]
    y_test = dataset_dict["y_test"]

    X_san = np.asarray(X_sanitized, dtype=np.float32)
    if X_san.shape != X_test.shape:
        raise ValueError(f"X_sanitized shape {X_san.shape} != X_test shape {X_test.shape}")

    # Convert to physical kWh (clipped at >= 0 since smart-meter consumption is non-negative)
    tr_kwh = np.clip(scaler.inverse_transform(X_train), 0.0, None)
    te_raw_kwh = np.clip(scaler.inverse_transform(X_test), 0.0, None)
    te_san_kwh = np.clip(scaler.inverse_transform(X_san), 0.0, None)

    F_train = np.sum(tr_kwh, axis=1)
    F_raw = np.sum(te_raw_kwh, axis=1)
    F_san = np.sum(te_san_kwh, axis=1)

    tou_vec = _build_tou_rate_vector(meta["test_time_range"][0], len(F_raw), rates)
    clean_mask = y_test == 0
    anom_mask = y_test == 1

    out: Dict[str, float] = {
        "n_meters": float(X_test.shape[1]),
        "n_hours": float(len(F_raw)),
    }

    # 1. Downstream 1-step & 24-step feeder load forecasting RMSE (strictly train-fitted Ridge)
    for h in (1, 24):
        f_model = _fit_feeder_forecaster(F_train, meta["train_time_range"][0], horizon=h, lags=24)
        pred_raw, idx = _forecast_feeder(f_model, F_raw, meta["test_time_range"][0], horizon=h, lags=24)
        pred_san, _ = _forecast_feeder(f_model, F_san, meta["test_time_range"][0], horizon=h, lags=24)

        if X_true is not None:
            te_true_kwh = np.clip(scaler.inverse_transform(np.asarray(X_true, dtype=np.float32)), 0.0, None)
            F_tgt = np.sum(te_true_kwh, axis=1)[idx]
            eval_sel = np.ones(len(idx), dtype=bool)
        else:
            # Score against verified clean future target hours y_test[idx] == 0
            F_tgt = F_raw[idx]
            eval_sel = clean_mask[idx]
            if not np.any(eval_sel):
                eval_sel = np.ones(len(idx), dtype=bool)

        rmse_raw = float(np.sqrt(np.mean((pred_raw[eval_sel] - F_tgt[eval_sel]) ** 2)))
        rmse_san = float(np.sqrt(np.mean((pred_san[eval_sel] - F_tgt[eval_sel]) ** 2)))
        rel_imp = (rmse_raw - rmse_san) / max(rmse_raw, 1e-8) * 100.0
        out[f"forecast_h{h}_rmse_raw_kwh"] = rmse_raw
        out[f"forecast_h{h}_rmse_san_kwh"] = rmse_san
        out[f"forecast_h{h}_rmse_red_pct"] = float(rel_imp)

    # 2. Feeder Peak Demand Error (%) & TOU Billing Distortion ($ / %)
    if X_true is not None:
        te_true_kwh = np.clip(scaler.inverse_transform(np.asarray(X_true, dtype=np.float32)), 0.0, None)
        F_true = np.sum(te_true_kwh, axis=1)
        peak_true = float(np.max(F_true))
        peak_raw = float(np.max(F_raw))
        peak_san = float(np.max(F_san))
        out["feeder_peak_err_raw_pct"] = abs(peak_raw - peak_true) / max(peak_true, 1e-8) * 100.0
        out["feeder_peak_err_san_pct"] = abs(peak_san - peak_true) / max(peak_true, 1e-8) * 100.0

        bill_true = float(np.sum(F_true * tou_vec))
        bill_raw = float(np.sum(F_raw * tou_vec))
        bill_san = float(np.sum(F_san * tou_vec))
        out["tou_bill_err_raw_usd"] = abs(bill_raw - bill_true)
        out["tou_bill_err_san_usd"] = abs(bill_san - bill_true)
        out["tou_bill_err_raw_pct"] = abs(bill_raw - bill_true) / max(bill_true, 1e-8) * 100.0
        out["tou_bill_err_san_pct"] = abs(bill_san - bill_true) / max(bill_true, 1e-8) * 100.0
    else:
        # Clean-hour non-interference billing/peak drift + anomalous-hour suppression
        if np.any(clean_mask):
            c_peak_raw = float(np.max(F_raw[clean_mask]))
            c_peak_san = float(np.max(F_san[clean_mask]))
            out["clean_feeder_peak_drift_pct"] = abs(c_peak_san - c_peak_raw) / max(c_peak_raw, 1e-8) * 100.0

            c_bill_raw = float(np.sum(F_raw[clean_mask] * tou_vec[clean_mask]))
            c_bill_san = float(np.sum(F_san[clean_mask] * tou_vec[clean_mask]))
            out["clean_tou_bill_drift_usd"] = abs(c_bill_san - c_bill_raw)
            out["clean_tou_bill_drift_pct"] = abs(c_bill_san - c_bill_raw) / max(c_bill_raw, 1e-8) * 100.0
        else:
            out["clean_feeder_peak_drift_pct"] = 0.0
            out["clean_tou_bill_drift_usd"] = 0.0
            out["clean_tou_bill_drift_pct"] = 0.0

        # Hourly TOU billing distortion (abs difference on anomalous hours vs raw)
        if np.any(anom_mask):
            a_bill_raw = float(np.sum(F_raw[anom_mask] * tou_vec[anom_mask]))
            a_bill_san = float(np.sum(F_san[anom_mask] * tou_vec[anom_mask]))
            out["anom_tou_bill_adjustment_usd"] = abs(a_bill_san - a_bill_raw)
            out["anom_tou_bill_adjustment_pct"] = abs(a_bill_san - a_bill_raw) / max(a_bill_raw, 1e-8) * 100.0
            out["anom_feeder_peak_raw_kwh"] = float(np.max(F_raw[anom_mask]))
            out["anom_feeder_peak_san_kwh"] = float(np.max(F_san[anom_mask]))
            out["anom_feeder_peak_delta_pct"] = (
                (out["anom_feeder_peak_san_kwh"] - out["anom_feeder_peak_raw_kwh"])
                / max(out["anom_feeder_peak_raw_kwh"], 1e-8)
                * 100.0
            )
        else:
            out["anom_tou_bill_adjustment_usd"] = 0.0
            out["anom_tou_bill_adjustment_pct"] = 0.0
            out["anom_feeder_peak_raw_kwh"] = 0.0
            out["anom_feeder_peak_san_kwh"] = 0.0
            out["anom_feeder_peak_delta_pct"] = 0.0

    return out


def _extract_segments(binary_arr: np.ndarray) -> List[Tuple[int, int]]:
    """Return inclusive-exclusive [start, end) segments where binary_arr == 1."""
    b = np.asarray(binary_arr, dtype=np.int64).ravel()
    padded = np.concatenate([[0], b, [0]])
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def eval_cps_control_impact(
    dataset_dict: Dict[str, Any],
    preds: np.ndarray,
    X_sanitized: np.ndarray,
    scores: Optional[np.ndarray] = None,
    sampling_hz: Optional[float] = None,
) -> Dict[str, float]:
    """Evaluate CPS operator fatigue, time-to-detect, and safety-envelope / control-loop impact.

    Args:
        dataset_dict: Output of `load_dataset(...)` (e.g., `hai23`, `batadal`, `skab`).
        preds: Binary alarm predictions `(N_test,)` in `{0, 1}`.
        X_sanitized: Sanitized test stream `(N_test, C)` in scaled space.
        scores: Optional continuous anomaly scores `(N_test,)` (reserved for auditing).
        sampling_hz: Override sampling frequency (Hz); defaults to `meta["sampling_hz"]`.
    """
    meta = dataset_dict["meta"]
    hz = float(sampling_hz if sampling_hz is not None else meta.get("sampling_hz", 1.0))
    X_train = np.asarray(dataset_dict["X_train"], dtype=np.float64)
    X_test = np.asarray(dataset_dict["X_test"], dtype=np.float64)
    y_test = np.asarray(dataset_dict["y_test"], dtype=np.int64).ravel()
    y_pred = np.asarray(preds, dtype=np.int64).ravel()
    X_san = np.asarray(X_sanitized, dtype=np.float64)

    if len(y_pred) != len(y_test) or X_san.shape != X_test.shape:
        raise ValueError(f"Shape mismatch: preds={y_pred.shape}, y_test={y_test.shape}, X_san={X_san.shape}")

    # Respect SKAB post-commissioning eval mask if present
    eval_mask = meta.get("test_eval_mask")
    if eval_mask is not None:
        em = np.asarray(eval_mask, dtype=bool)
        y_test = y_test[em]
        y_pred = y_pred[em]
        X_test = X_test[em]
        X_san = X_san[em]

    total_days = max(len(y_test) / (hz * 86400.0), 1e-8)

    # 1. False-Alarm Operator Fatigue Rate (false alarm events / 24h)
    pred_segs = _extract_segments(y_pred)
    false_alarm_events = sum(1 for s, e in pred_segs if np.sum(y_test[s:e]) == 0)
    false_alarm_steps = int(np.sum((y_pred == 1) & (y_test == 0)))
    fa_events_per_24h = float(false_alarm_events / total_days)
    fa_hours_per_24h = float((false_alarm_steps / (hz * 3600.0)) / total_days)

    # 2. Time-to-Detect (TTD in seconds) over true attack events
    true_segs = _extract_segments(y_test)
    ttd_secs: List[float] = []
    detected_events = 0
    for s, e in true_segs:
        hits = np.where(y_pred[s:e] == 1)[0]
        if len(hits) > 0:
            detected_events += 1
            ttd_secs.append(float(hits[0]) / hz)

    event_det_rate = float(detected_events / max(len(true_segs), 1))
    mean_ttd = float(np.mean(ttd_secs)) if ttd_secs else float("inf")
    median_ttd = float(np.median(ttd_secs)) if ttd_secs else float("inf")
    p90_ttd = float(np.percentile(ttd_secs, 90)) if ttd_secs else float("inf")

    # 3. Safety-Envelope Excursion (fitted strictly on clean X_train [0.5%, 99.5%] + 0.1 margin)
    q_lo = np.percentile(X_train, 0.5, axis=0) - 0.1
    q_hi = np.percentile(X_train, 99.5, axis=0) + 0.1

    def _excursion(X_arr: np.ndarray, row_mask: np.ndarray) -> Tuple[float, float]:
        if not np.any(row_mask):
            return 0.0, 0.0
        sub = X_arr[row_mask]
        excess = np.maximum(0.0, q_lo - sub) + np.maximum(0.0, sub - q_hi)
        step_exc_rate = float(np.mean(np.any(excess > 0.0, axis=1)))
        mean_exc_mag = float(np.mean(excess))
        return step_exc_rate, mean_exc_mag

    atk_mask = y_test == 1
    cln_mask = y_test == 0
    atk_exc_raw, atk_mag_raw = _excursion(X_test, atk_mask)
    atk_exc_san, atk_mag_san = _excursion(X_san, atk_mask)
    cln_exc_raw, cln_mag_raw = _excursion(X_test, cln_mask)
    cln_exc_san, cln_mag_san = _excursion(X_san, cln_mask)

    # 4. Control-Loop Physical Deviation (train-fitted cross-sensor Ridge predictor, zero self-leakage)
    # Fit lightweight Ridge predictor per active channel (up to first 40 active channels for speed)
    ch_std = np.std(X_train, axis=0)
    active = np.where(ch_std > 1e-6)[0]
    if len(active) > 40:
        # evenly spaced 40 active channels for fast deterministic evaluation
        active = active[np.linspace(0, len(active) - 1, 40, dtype=int)]

    X_tr_sub = X_train
    if len(X_tr_sub) > 20000:
        idx_sub = np.linspace(0, len(X_tr_sub) - 1, 20000, dtype=int)
        X_tr_sub = X_tr_sub[idx_sub]

    # Closed-form multi-output Ridge on active channels with leave-one-channel-out projection
    # Fit W: X_tr_sub[:, active] -> X_tr_sub[:, active] with zero diagonal via per-target Ridge
    res_raw_list, res_san_list = [], []
    if len(active) >= 2:
        X_tr_a = X_tr_sub[:, active]
        X_te_a = X_test[:, active]
        X_sa_a = X_san[:, active]
        # Gram matrix ridge with zero diagonal approximated fast by column-wise solve
        C_a = len(active)
        G = X_tr_a.T @ X_tr_a + 10.0 * np.eye(C_a)
        res_raw_mat = np.zeros_like(X_te_a)
        res_san_mat = np.zeros_like(X_sa_a)
        for j in range(C_a):
            idx_other = [k for k in range(C_a) if k != j]
            w_j = np.linalg.solve(G[np.ix_(idx_other, idx_other)], (X_tr_a[:, idx_other].T @ X_tr_a[:, j]))
            res_raw_mat[:, j] = X_te_a[:, j] - X_te_a[:, idx_other] @ w_j
            res_san_mat[:, j] = X_sa_a[:, j] - X_sa_a[:, idx_other] @ w_j
        dev_raw_step = np.sqrt(np.mean(res_raw_mat ** 2, axis=1))
        dev_san_step = np.sqrt(np.mean(res_san_mat ** 2, axis=1))
        atk_dev_raw = float(np.mean(dev_raw_step[atk_mask])) if np.any(atk_mask) else 0.0
        atk_dev_san = float(np.mean(dev_san_step[atk_mask])) if np.any(atk_mask) else 0.0
        cln_dev_raw = float(np.mean(dev_raw_step[cln_mask])) if np.any(cln_mask) else 0.0
        cln_dev_san = float(np.mean(dev_san_step[cln_mask])) if np.any(cln_mask) else 0.0
    else:
        atk_dev_raw = atk_dev_san = cln_dev_raw = cln_dev_san = 0.0

    atk_dev_red_pct = (atk_dev_raw - atk_dev_san) / max(atk_dev_raw, 1e-8) * 100.0
    atk_mag_red_pct = (atk_mag_raw - atk_mag_san) / max(atk_mag_raw, 1e-8) * 100.0

    return {
        "n_true_events": float(len(true_segs)),
        "detected_events": float(detected_events),
        "event_detection_rate": event_det_rate,
        "false_alarm_events": float(false_alarm_events),
        "false_alarms_per_24h": fa_events_per_24h,
        "false_alarm_hours_per_24h": fa_hours_per_24h,
        "ttd_mean_sec": mean_ttd,
        "ttd_median_sec": median_ttd,
        "ttd_p90_sec": p90_ttd,
        "safety_exc_rate_atk_raw": atk_exc_raw,
        "safety_exc_rate_atk_san": atk_exc_san,
        "safety_exc_mag_atk_raw": atk_mag_raw,
        "safety_exc_mag_atk_san": atk_mag_san,
        "safety_exc_mag_red_pct": float(atk_mag_red_pct),
        "safety_exc_mag_clean_raw": cln_mag_raw,
        "safety_exc_mag_clean_san": cln_mag_san,
        "control_dev_atk_raw": atk_dev_raw,
        "control_dev_atk_san": atk_dev_san,
        "control_dev_atk_red_pct": float(atk_dev_red_pct),
        "control_dev_clean_raw": cln_dev_raw,
        "control_dev_clean_san": cln_dev_san,
        "control_dev_clean_delta": float(cln_dev_san - cln_dev_raw),
    }
