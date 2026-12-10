"""Deterministic masked-window counterfactual recovery benchmark on authentic clean spans.

Zero synthetic attacks: takes verified anomaly-free (`y_test == 0` / clean-channel)
windows from real datasets (`hai23`, `batadal`, `lead1`) and masks contiguous spans
(lengths 4, 16, 32 on 1-3 target channels) so all models can be scored on exact
counterfactual physical recovery (MAE, Ramp RMSE, Peak Error).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def get_clean_counterfactual_spans(
    dataset_dict: Dict[str, Any],
    span_lengths: Tuple[int, ...] = (4, 16, 32),
    window_len: int = 64,
    n_windows: int = 200,
    n_target_channels: Tuple[int, int] = (1, 3),
    seed: int = 42,
) -> Dict[str, Any]:
    """Extract authentic clean test windows and construct deterministic masked spans."""
    X_test = dataset_dict["X_test"]
    y_test = dataset_dict["y_test"]
    y_ch = dataset_dict.get("y_channel_test")
    ch_names = dataset_dict["channel_names"]
    meta = dataset_dict["meta"]
    N, C = X_test.shape

    max_span = max(span_lengths)
    if window_len < max_span + 28:
        raise ValueError(f"window_len={window_len} too small for max span {max_span}; need >= {max_span + 28}")

    rng = np.random.default_rng(seed)

    # Identify active (non-constant) channels from X_train
    X_train = dataset_dict["X_train"]
    ch_std = np.std(X_train, axis=0)
    active_chs = np.where(ch_std > 1e-6)[0]
    if len(active_chs) == 0:
        active_chs = np.arange(C)

    # Stride through X_test to collect clean window start positions
    stride = max(4, window_len // 4)
    strict_starts: List[int] = []
    per_ch_starts: List[Tuple[int, np.ndarray]] = []

    for s in range(0, N - window_len + 1, stride):
        e = s + window_len
        if np.all(y_test[s:e] == 0):
            strict_starts.append(s)
        elif y_ch is not None:
            clean_chs = active_chs[np.sum(y_ch[s:e, active_chs], axis=0) == 0]
            peer_anom_frac = float(np.mean(y_ch[s:e]))
            if len(clean_chs) >= n_target_channels[1] and peer_anom_frac < 0.03:
                per_ch_starts.append((s, clean_chs))

    candidates: List[Tuple[int, np.ndarray]] = [(s, active_chs) for s in strict_starts]
    if len(candidates) < n_windows and len(per_ch_starts) > 0:
        candidates.extend(per_ch_starts)

    # If still fewer than n_windows (e.g., short batadal), decrease stride to 1 on clean spans
    if len(candidates) < n_windows:
        seen = {s for s, _ in candidates}
        for s in range(0, N - window_len + 1):
            if s in seen:
                continue
            e = s + window_len
            if np.all(y_test[s:e] == 0):
                candidates.append((s, active_chs))
                seen.add(s)
            elif y_ch is not None:
                clean_chs = active_chs[np.sum(y_ch[s:e, active_chs], axis=0) == 0]
                if len(clean_chs) >= n_target_channels[1] and float(np.mean(y_ch[s:e])) < 0.03:
                    candidates.append((s, clean_chs))
                    seen.add(s)

    if len(candidates) == 0:
        raise RuntimeError(f"No clean windows of length {window_len} found in {meta.get('dataset')}")

    # Deterministic even coverage across the timeline
    if len(candidates) >= n_windows:
        pick_idx = np.linspace(0, len(candidates) - 1, n_windows, dtype=int)
    else:
        pick_idx = np.arange(len(candidates), dtype=int)

    M = len(pick_idx)
    windows_clean = np.zeros((M, window_len, C), dtype=np.float32)
    masks = np.zeros((M, window_len, C), dtype=bool)
    span_len_arr = np.zeros((M,), dtype=np.int64)
    span_bounds = np.zeros((M, 2), dtype=np.int64)
    target_channels: List[List[int]] = []
    window_starts = np.zeros((M,), dtype=np.int64)

    for i, ci in enumerate(pick_idx):
        s, avail_chs = candidates[int(ci)]
        windows_clean[i] = X_test[s : s + window_len]
        window_starts[i] = s

        sl = int(span_lengths[i % len(span_lengths)])
        # Leave >= 24 causal context steps before span and >= 4 clean steps after
        lo = 24
        hi = window_len - 4 - sl
        span_start = int(rng.integers(lo, hi + 1)) if hi > lo else lo
        span_end = span_start + sl
        span_len_arr[i] = sl
        span_bounds[i] = [span_start, span_end]

        k_min, k_max = n_target_channels
        k = int(rng.integers(k_min, min(k_max, len(avail_chs)) + 1))
        chosen = sorted(rng.choice(avail_chs, size=k, replace=False).tolist())
        target_channels.append(chosen)
        for ch in chosen:
            masks[i, span_start:span_end, ch] = True

    return {
        "windows_clean": windows_clean,
        "masks": masks,
        "span_lengths": span_len_arr,
        "span_bounds": span_bounds,
        "target_channels": target_channels,
        "window_starts": window_starts,
        "channel_names": ch_names,
        "scaler": meta.get("scaler"),
        "dataset": meta.get("dataset"),
        "mode": meta.get("mode"),
    }


def _compute_recovery_block(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    masks: np.ndarray,
) -> Dict[str, float]:
    """Compute MAE, Ramp RMSE, and Peak Error on masked (window, span, channel) entries."""
    err = np.abs(y_pred - y_true)
    masked_mae = float(np.mean(err[masks]))

    # Ramp error: first temporal difference touching at least one masked step
    diff_true = y_true[:, 1:, :] - y_true[:, :-1, :]
    diff_pred = y_pred[:, 1:, :] - y_pred[:, :-1, :]
    ramp_mask = masks[:, 1:, :] | masks[:, :-1, :]
    ramp_rmse = float(np.sqrt(np.mean((diff_pred[ramp_mask] - diff_true[ramp_mask]) ** 2)))

    # Peak error per masked (window, channel) trace
    peak_errs: List[float] = []
    N, _, C = masks.shape
    for i in range(N):
        chs = np.where(np.any(masks[i], axis=0))[0]
        for ch in chs:
            m = masks[i, :, ch]
            peak_true = float(np.max(np.abs(y_true[i, m, ch])))
            peak_pred = float(np.max(np.abs(y_pred[i, m, ch])))
            peak_errs.append(abs(peak_true - peak_pred))
    peak_error = float(np.mean(peak_errs)) if peak_errs else 0.0
    return {
        "masked_mae": masked_mae,
        "ramp_rmse": ramp_rmse,
        "peak_error": peak_error,
    }


def evaluate_counterfactual_recovery(
    windows_clean: np.ndarray,
    windows_pred: np.ndarray,
    masks: np.ndarray,
    span_lengths: Optional[np.ndarray] = None,
    scaler: Any = None,
) -> Dict[str, Any]:
    """Score counterfactual masked-span infilling in normalized and physical units."""
    y_true = np.asarray(windows_clean, dtype=np.float64)
    y_pred = np.asarray(windows_pred, dtype=np.float64)
    m = np.asarray(masks, dtype=bool)
    if y_true.shape != y_pred.shape or y_true.shape != m.shape:
        raise ValueError(f"Shape mismatch: true={y_true.shape}, pred={y_pred.shape}, mask={m.shape}")

    out: Dict[str, Any] = {
        "norm": _compute_recovery_block(y_true, y_pred, m),
        "n_windows": int(y_true.shape[0]),
        "n_masked_points": int(np.sum(m)),
    }

    if span_lengths is not None:
        by_len = {}
        for sl in sorted(set(int(x) for x in span_lengths)):
            sel = np.asarray(span_lengths) == sl
            by_len[f"len_{sl}"] = _compute_recovery_block(y_true[sel], y_pred[sel], m[sel])
        out["norm_by_span"] = by_len

    if scaler is not None and hasattr(scaler, "inverse_transform"):
        N, L, C = y_true.shape
        y_true_p = scaler.inverse_transform(y_true.reshape(-1, C)).reshape(N, L, C)
        y_pred_p = scaler.inverse_transform(y_pred.reshape(-1, C)).reshape(N, L, C)
        out["phys"] = _compute_recovery_block(y_true_p, y_pred_p, m)
        if span_lengths is not None:
            by_len_p = {}
            for sl in sorted(set(int(x) for x in span_lengths)):
                sel = np.asarray(span_lengths) == sl
                by_len_p[f"len_{sl}"] = _compute_recovery_block(y_true_p[sel], y_pred_p[sel], m[sel])
            out["phys_by_span"] = by_len_p

    return out
