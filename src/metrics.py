"""Non-cheating evaluation metrics and compute profiling for IEEE IoT-J AMI/CPS benchmarks.

Implements modern 2024-2026 time-series anomaly detection, localization, and
sanitization metrics (strictly NO inflated point-adjusted F1):
- VUS-PR & VUS-ROC (Paparrizos et al., VLDB 2022 / NeurIPS 2024 TSB-AD)
- eTaPR-style Event F1 & Tatbul Range-F1
- AUROC, AUPRC, Validation-tuned Point F1 (zero test leakage), Oracle Best Point F1
- Per-channel Top-k sensor localization accuracy (Top-1 / Top-3 / Top-5)
- Clean-Reading False Intervention Rate (Clean-FIR) & Clean-Drift MAE
- Cross-sensor Physics Invariant Residual (Ridge + PCA null-space)
- Compute profiler: Params, FLOPs (thop), CPU B=1 edge latency, GPU B=256 throughput
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def _as_1d_binary(y: np.ndarray) -> np.ndarray:
    arr = np.asarray(y).reshape(-1)
    return (arr > 0).astype(np.int64)


def _as_1d_float(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    return np.nan_to_num(arr, nan=0.0, posinf=1e12, neginf=-1e12)


def _extract_segments(y_bin: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return inclusive (starts, ends) of contiguous positive segments in a 1D binary array."""
    y = _as_1d_binary(y_bin)
    if y.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    padded = np.concatenate(([0], y, [0]))
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1
    return starts, ends


def _range_auc_single_buffer(
    y_bin: np.ndarray,
    order: np.ndarray,
    rank: np.ndarray,
    uniq_mask: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    buffer_len: int,
) -> Tuple[float, float]:
    """Compute exact (Range-AUC-PR, Range-AUC-ROC) for a single buffer width."""
    n = y_bin.size
    n_events = starts.size
    y_sloped = y_bin.astype(np.float64).copy()

    rad = int(math.ceil(buffer_len / 2.0)) if buffer_len > 0 else 0
    if rad > 0:
        half_scale = buffer_len / 2.0 + 0.5
        for s, e in zip(starts, ends):
            for d in range(1, rad + 1):
                w = max(0.0, 1.0 - d / half_scale)
                if w <= 0.0:
                    continue
                if s - d >= 0 and y_sloped[s - d] < w:
                    y_sloped[s - d] = w
                if e + d < n and y_sloped[e + d] < w:
                    y_sloped[e + d] = w

    p_sloped = float(y_sloped.sum())
    n_sloped = float(n) - p_sloped
    if p_sloped <= 0.0 or n_sloped <= 0.0:
        return 0.0, 0.5

    # First sorted rank at which each buffered anomaly segment is hit.
    first_hits = np.empty(n_events, dtype=np.int64)
    for idx, (s, e) in enumerate(zip(starts, ends)):
        sb = max(0, int(s) - rad)
        eb = min(n - 1, int(e) + rad)
        first_hits[idx] = int(rank[sb : eb + 1].min())

    hit_counts = np.bincount(first_hits, minlength=n)
    existence_all = np.cumsum(hit_counts, dtype=np.float64) / float(n_events)

    y_ord = y_sloped[order]
    tp_all = np.cumsum(y_ord)
    fp_all = np.cumsum(1.0 - y_ord)

    tp = tp_all[uniq_mask]
    fp = fp_all[uniq_mask]
    existence = existence_all[uniq_mask]

    tpr = (tp / p_sloped) * existence
    fpr = fp / n_sloped
    prec = tp / np.maximum(tp + fp, 1e-12)

    tpr_roc = np.concatenate(([0.0], tpr, [1.0]))
    fpr_roc = np.concatenate(([0.0], fpr, [1.0]))
    auc_roc = float(np.trapz(tpr_roc, fpr_roc))

    rec_pr = np.concatenate(([0.0], tpr))
    prec_pr = np.concatenate(([1.0], prec))
    auc_pr = float(np.trapz(prec_pr, rec_pr))
    return auc_pr, auc_roc


def compute_vus(
    y_true: np.ndarray,
    scores: np.ndarray,
    l: int = 10,
    num_buffers: Optional[int] = None,
) -> Dict[str, float]:
    """Compute vectorized VUS-PR and VUS-ROC (TSB-AD / Paparrizos et al. VLDB 2022).

    Args:
        y_true: 1D binary ground-truth labels.
        scores: 1D continuous anomaly scores (higher = more anomalous).
        l: Maximum buffer/slope window length.
        num_buffers: Number of buffer levels in [0, l]. Defaults to l + 1 if l <= 20 else 11.
    """
    y_bin = _as_1d_binary(y_true)
    sc = _as_1d_float(scores)
    if y_bin.size == 0 or np.all(y_bin == 0) or np.all(y_bin == 1):
        return {"vus_pr": 0.0, "vus_roc": 0.5}

    starts, ends = _extract_segments(y_bin)
    if starts.size == 0:
        return {"vus_pr": 0.0, "vus_roc": 0.5}

    n = sc.size
    order = np.argsort(-sc, kind="mergesort")
    sc_sorted = sc[order]
    uniq_mask = np.empty(n, dtype=bool)
    uniq_mask[:-1] = sc_sorted[:-1] != sc_sorted[1:]
    uniq_mask[-1] = True

    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n, dtype=np.int64)

    l = max(0, int(l))
    if num_buffers is None:
        buffers = list(range(0, l + 1)) if l <= 20 else np.unique(np.linspace(0, l, 11, dtype=int)).tolist()
    else:
        buffers = np.unique(np.linspace(0, l, max(2, int(num_buffers)), dtype=int)).tolist()

    prs, rocs = [], []
    for b in buffers:
        pr_b, roc_b = _range_auc_single_buffer(y_bin, order, rank, uniq_mask, starts, ends, int(b))
        prs.append(pr_b)
        rocs.append(roc_b)

    return {
        "vus_pr": float(np.mean(prs)),
        "vus_roc": float(np.mean(rocs)),
    }


def vus_pr(y_true: np.ndarray, scores: np.ndarray, l: int = 10, num_buffers: Optional[int] = None) -> float:
    return compute_vus(y_true, scores, l=l, num_buffers=num_buffers)["vus_pr"]


def vus_roc(y_true: np.ndarray, scores: np.ndarray, l: int = 10, num_buffers: Optional[int] = None) -> float:
    return compute_vus(y_true, scores, l=l, num_buffers=num_buffers)["vus_roc"]


def event_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    theta_p: float = 0.5,
    theta_r: float = 0.1,
) -> Dict[str, float]:
    """eTaPR-style segment/event detection Precision, Recall, and F1.

    Combines segment detection rate (a ground-truth event is detected if covered >= theta_r;
    a predicted segment is correct if >= theta_p overlaps ground truth) with overlap portion.
    """
    yt = _as_1d_binary(y_true)
    yp = _as_1d_binary(y_pred)
    gt_s, gt_e = _extract_segments(yt)
    pr_s, pr_e = _extract_segments(yp)

    if gt_s.size == 0 and pr_s.size == 0:
        return {"event_precision": 1.0, "event_recall": 1.0, "event_f1": 1.0}
    if gt_s.size == 0 or pr_s.size == 0:
        return {"event_precision": 0.0, "event_recall": 0.0, "event_f1": 0.0}

    # Recall over ground-truth events: 0.5 * detection + 0.5 * overlap portion
    rec_scores = []
    for s, e in zip(gt_s, gt_e):
        seg_len = float(e - s + 1)
        overlap = float(yp[s : e + 1].sum()) / seg_len
        detected = 1.0 if overlap >= theta_r else 0.0
        rec_scores.append(0.5 * detected + 0.5 * overlap * detected)
    recall = float(np.mean(rec_scores))

    # Precision over predicted segments: 0.5 * detection + 0.5 * overlap portion
    prec_scores = []
    for s, e in zip(pr_s, pr_e):
        seg_len = float(e - s + 1)
        overlap = float(yt[s : e + 1].sum()) / seg_len
        correct = 1.0 if overlap >= theta_p else 0.0
        prec_scores.append(0.5 * correct + 0.5 * overlap * correct)
    precision = float(np.mean(prec_scores))

    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": float(f1),
    }


def range_f1(y_true: np.ndarray, y_pred: np.ndarray, alpha: float = 0.0) -> Dict[str, float]:
    """Tatbul et al. (NeurIPS 2018) Range-based Precision, Recall, and F1 (flat cardinality)."""
    yt = _as_1d_binary(y_true)
    yp = _as_1d_binary(y_pred)
    gt_s, gt_e = _extract_segments(yt)
    pr_s, pr_e = _extract_segments(yp)

    if gt_s.size == 0 and pr_s.size == 0:
        return {"range_precision": 1.0, "range_recall": 1.0, "range_f1": 1.0}
    if gt_s.size == 0 or pr_s.size == 0:
        return {"range_precision": 0.0, "range_recall": 0.0, "range_f1": 0.0}

    rec_vals = []
    for s, e in zip(gt_s, gt_e):
        overlap = float(yp[s : e + 1].sum()) / float(e - s + 1)
        exist = 1.0 if overlap > 0.0 else 0.0
        rec_vals.append(alpha * exist + (1.0 - alpha) * overlap)
    recall = float(np.mean(rec_vals))

    prec_vals = []
    for s, e in zip(pr_s, pr_e):
        overlap = float(yt[s : e + 1].sum()) / float(e - s + 1)
        prec_vals.append(overlap)
    precision = float(np.mean(prec_vals))

    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "range_precision": precision,
        "range_recall": recall,
        "range_f1": float(f1),
    }


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    yt = _as_1d_binary(y_true)
    sc = _as_1d_float(scores)
    if np.unique(yt).size < 2:
        return 0.5
    return float(roc_auc_score(yt, sc))


def auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    yt = _as_1d_binary(y_true)
    sc = _as_1d_float(scores)
    if np.unique(yt).size < 2:
        return 0.0
    return float(average_precision_score(yt, sc))


def tune_val_threshold(
    val_scores: np.ndarray,
    y_val: Optional[np.ndarray] = None,
    false_alarm_target: float = 0.02,
    n_grid: int = 200,
) -> float:
    """Select decision threshold STRICTLY from validation/calibration scores (zero test leakage).

    If `y_val` contains positive anomaly labels, chooses the threshold maximizing point F1
    on `(y_val, val_scores)`. If `y_val` is None or all-normal (clean calibration split),
    chooses the `(1 - false_alarm_target)` empirical quantile of `val_scores`.
    """
    sc = _as_1d_float(val_scores)
    if sc.size == 0:
        return 0.0
    if y_val is not None:
        yv = _as_1d_binary(y_val)
        if np.any(yv > 0) and np.any(yv == 0):
            qs = np.linspace(0.01, 0.995, n_grid)
            cands = np.unique(np.quantile(sc, qs))
            best_f1, best_th = -1.0, float(cands[0])
            for th in cands:
                yp = (sc >= th).astype(np.int64)
                tp = float(np.sum((yp == 1) & (yv == 1)))
                fp = float(np.sum((yp == 1) & (yv == 0)))
                fn = float(np.sum((yp == 0) & (yv == 1)))
                denom = 2.0 * tp + fp + fn
                f1 = (2.0 * tp / denom) if denom > 0 else 0.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_th = float(th)
            return best_th
    q = min(max(1.0 - float(false_alarm_target), 0.5), 0.9999)
    return float(np.quantile(sc, q))


def point_f1_val_thresh(
    y_test: np.ndarray,
    test_scores: np.ndarray,
    val_scores: np.ndarray,
    y_val: Optional[np.ndarray] = None,
    false_alarm_target: float = 0.02,
) -> Dict[str, float]:
    """Compute non-leaking point precision/recall/F1 using threshold tuned ONLY on validation."""
    yt = _as_1d_binary(y_test)
    sc = _as_1d_float(test_scores)
    th = tune_val_threshold(val_scores, y_val=y_val, false_alarm_target=false_alarm_target)
    yp = (sc >= th).astype(np.int64)
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
    return {
        "point_f1_val": float(f1),
        "point_prec_val": float(p),
        "point_rec_val": float(r),
        "val_threshold": float(th),
    }


def best_point_f1_oracle(y_test: np.ndarray, test_scores: np.ndarray) -> Dict[str, float]:
    """Oracle upper-bound best point F1 over test thresholds (NOT a deployable metric)."""
    yt = _as_1d_binary(y_test)
    sc = _as_1d_float(test_scores)
    if yt.size == 0 or np.all(yt == 0) or np.all(yt == 1):
        return {"best_point_f1_oracle": 0.0, "oracle_threshold": 0.0}

    order = np.argsort(-sc, kind="mergesort")
    sc_sorted = sc[order]
    yt_sorted = yt[order]
    uniq_mask = np.empty(sc.size, dtype=bool)
    uniq_mask[:-1] = sc_sorted[:-1] != sc_sorted[1:]
    uniq_mask[-1] = True

    tp = np.cumsum(yt_sorted)[uniq_mask].astype(np.float64)
    fp = np.cumsum(1 - yt_sorted)[uniq_mask].astype(np.float64)
    total_pos = float(yt.sum())
    fn = total_pos - tp
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1e-12), 0.0)
    best_idx = int(np.argmax(f1s))
    best_th = float(sc_sorted[uniq_mask][best_idx])
    return {
        "best_point_f1_oracle": float(f1s[best_idx]),
        "oracle_threshold": best_th,
    }


def channel_topk_acc(
    channel_scores: np.ndarray,
    y_channel_test: Optional[np.ndarray],
    ks: Sequence[int] = (1, 3, 5),
) -> Optional[Dict[str, float]]:
    """Evaluate Top-k target sensor localization on per-channel ground truth `(N, C)`."""
    if y_channel_test is None:
        return None
    scores = np.asarray(channel_scores, dtype=np.float64)
    gt = (np.asarray(y_channel_test) > 0)
    if scores.ndim != 2 or gt.shape != scores.shape:
        raise ValueError(f"Shape mismatch: scores {scores.shape} vs y_channel_test {gt.shape}")

    active = gt.sum(axis=1) > 0
    if not np.any(active):
        out = {f"top{k}": 0.0 for k in ks}
        out["n_eval_steps"] = 0
        return out

    sc_act = scores[active]
    gt_act = gt[active]
    n_c = scores.shape[1]
    order = np.argsort(-sc_act, axis=1)

    res: Dict[str, float] = {"n_eval_steps": int(active.sum())}
    for k in ks:
        k_eff = min(int(k), n_c)
        topk_idx = order[:, :k_eff]
        hits = np.take_along_axis(gt_act, topk_idx, axis=1).any(axis=1)
        res[f"top{k}"] = float(hits.mean())
    return res


def clean_fir(y_true: np.ndarray, y_pred_mask: np.ndarray) -> float:
    """Clean-Reading False Intervention Rate: fraction of true normal steps flagged as anomalous."""
    yt = _as_1d_binary(y_true)
    yp = _as_1d_binary(y_pred_mask)
    clean = yt == 0
    if not np.any(clean):
        return 0.0
    return float(yp[clean].mean())


def clean_drift_mae(y_true: np.ndarray, x_orig: np.ndarray, x_sanitized: np.ndarray) -> float:
    """Mean Absolute Error between sanitized and original readings on true normal timestamps."""
    yt = _as_1d_binary(y_true)
    xo = np.asarray(x_orig, dtype=np.float64)
    xs = np.asarray(x_sanitized, dtype=np.float64)
    clean = yt == 0
    if not np.any(clean):
        return 0.0
    return float(np.mean(np.abs(xs[clean] - xo[clean])))


class PhysicsInvariantChecker:
    """Fits cross-sensor physical invariant relations strictly on clean `X_train`.

    Combines:
    1) Leave-one-channel-out Ridge regression residuals across sensors.
    2) PCA minor-subspace (null-space) projection residuals.
    """

    def __init__(self, ridge_alpha: float = 1.0, pca_var: float = 0.95) -> None:
        self.ridge_alpha = float(ridge_alpha)
        self.pca_var = float(pca_var)
        self.ridge_weights: Optional[np.ndarray] = None  # (C, C) predicting col j from others
        self.ridge_bias: Optional[np.ndarray] = None     # (C,)
        self.pca_mean: Optional[np.ndarray] = None
        self.minor_basis: Optional[np.ndarray] = None    # (C, C_minor)
        self.n_channels: int = 0

    def fit(self, x_train: np.ndarray) -> "PhysicsInvariantChecker":
        x = np.asarray(x_train, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D array (N, C), got {x.shape}")
        _, c = x.shape
        self.n_channels = c

        if c >= 2:
            w_mat = np.zeros((c, c), dtype=np.float64)
            b_vec = np.zeros(c, dtype=np.float64)
            all_cols = np.arange(c)
            for j in range(c):
                other = all_cols[all_cols != j]
                reg = Ridge(alpha=self.ridge_alpha, random_state=0)
                reg.fit(x[:, other], x[:, j])
                w_mat[other, j] = reg.coef_
                b_vec[j] = float(reg.intercept_)
            self.ridge_weights = w_mat
            self.ridge_bias = b_vec

            pca = PCA(n_components=c, random_state=0)
            pca.fit(x)
            cum_var = np.cumsum(pca.explained_variance_ratio_)
            k_major = int(np.searchsorted(cum_var, self.pca_var) + 1)
            k_major = min(max(1, k_major), c - 1)
            self.pca_mean = pca.mean_.copy()
            self.minor_basis = pca.components_[k_major:].T.copy()  # (C, C - k_major)
        else:
            self.ridge_weights = np.zeros((1, 1), dtype=np.float64)
            self.ridge_bias = np.array([float(x.mean())], dtype=np.float64)
            self.pca_mean = np.array([float(x.mean())], dtype=np.float64)
            self.minor_basis = np.zeros((1, 0), dtype=np.float64)
        return self

    def residuals(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64)
        if self.ridge_weights is None or self.ridge_bias is None:
            raise RuntimeError("PhysicsInvariantChecker must be fit before calling residuals().")
        if self.n_channels >= 2:
            pred = arr @ self.ridge_weights + self.ridge_bias
            ridge_res = np.mean(np.abs(arr - pred), axis=1)
        else:
            ridge_res = np.abs(arr[:, 0] - self.ridge_bias[0])

        if self.minor_basis is not None and self.minor_basis.shape[1] > 0 and self.pca_mean is not None:
            centered = arr - self.pca_mean
            proj = centered @ self.minor_basis
            pca_res = np.sqrt(np.mean(proj ** 2, axis=1))
        else:
            pca_res = np.zeros(arr.shape[0], dtype=np.float64)
        return {"ridge": ridge_res, "pca": pca_res}

    def evaluate(
        self,
        x_orig: np.ndarray,
        x_sanitized: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, float]:
        yt = _as_1d_binary(y_test)
        r_orig = self.residuals(x_orig)
        r_san = self.residuals(x_sanitized)

        atk = yt == 1
        norm = yt == 0

        def _summary(key: str) -> Dict[str, float]:
            o_atk = float(r_orig[key][atk].mean()) if np.any(atk) else 0.0
            s_atk = float(r_san[key][atk].mean()) if np.any(atk) else 0.0
            o_norm = float(r_orig[key][norm].mean()) if np.any(norm) else 0.0
            s_norm = float(r_san[key][norm].mean()) if np.any(norm) else 0.0
            red_pct = ((o_atk - s_atk) / max(o_atk, 1e-12)) * 100.0 if np.any(atk) else 0.0
            return {
                f"phys_{key}_orig_atk": o_atk,
                f"phys_{key}_san_atk": s_atk,
                f"phys_{key}_atk_red_pct": float(red_pct),
                f"phys_{key}_orig_norm": o_norm,
                f"phys_{key}_san_norm": s_norm,
                f"phys_{key}_norm_delta": float(s_norm - o_norm),
            }

        out: Dict[str, float] = {}
        out.update(_summary("ridge"))
        out.update(_summary("pca"))
        return out


def physics_invariant_residual(
    x_train: np.ndarray,
    x_orig: np.ndarray,
    x_sanitized: np.ndarray,
    y_test: np.ndarray,
    ridge_alpha: float = 1.0,
    pca_var: float = 0.95,
) -> Dict[str, float]:
    """Fit physical invariant checker on clean `x_train` and score attack reduction & normal preservation."""
    checker = PhysicsInvariantChecker(ridge_alpha=ridge_alpha, pca_var=pca_var).fit(x_train)
    return checker.evaluate(x_orig=x_orig, x_sanitized=x_sanitized, y_test=y_test)


def profile_model(
    model: nn.Module,
    sample_input: torch.Tensor,
    cpu_warmup: int = 100,
    cpu_runs: int = 300,
    gpu_batch: int = 256,
    gpu_warmup: int = 50,
    gpu_runs: int = 200,
    cpu_threads: int = 1,
) -> Dict[str, Any]:
    """Profile exact parameter count, FLOPs (thop), CPU B=1 edge latency, and GPU B=256 throughput.

    Operates on a deepcopy of `model` so buffers added by `thop` or device moves
    never mutate the caller's model.
    """
    from thop import profile as thop_profile

    m_cpu = copy.deepcopy(model).cpu().eval()
    params_total = int(sum(p.numel() for p in m_cpu.parameters()))
    params_trainable = int(sum(p.numel() for p in m_cpu.parameters() if p.requires_grad))

    x_b1 = sample_input[:1].detach().cpu()
    try:
        m_flops = copy.deepcopy(m_cpu)
        with torch.no_grad():
            macs, _ = thop_profile(m_flops, inputs=(x_b1,), verbose=False)
        flops = float(macs * 2.0)
        macs_val = float(macs)
    except Exception:
        flops = float("nan")
        macs_val = float("nan")

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(max(1, int(cpu_threads)))
    try:
        with torch.no_grad():
            for _ in range(cpu_warmup):
                _ = m_cpu(x_b1)
            times_ms = []
            for _ in range(cpu_runs):
                t0 = time.perf_counter()
                _ = m_cpu(x_b1)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        cpu_b1_ms = float(np.mean(times_ms))
        cpu_b1_p95_ms = float(np.percentile(times_ms, 95))
    finally:
        torch.set_num_threads(prev_threads)

    gpu_b256_ms: Optional[float] = None
    gpu_per_sample_ms: Optional[float] = None
    if torch.cuda.is_available():
        m_gpu = copy.deepcopy(model).cuda().eval()
        reps = [gpu_batch] + [1] * (x_b1.ndim - 1)
        x_gpu = x_b1.repeat(*reps).cuda()
        with torch.no_grad():
            for _ in range(gpu_warmup):
                _ = m_gpu(x_gpu)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(gpu_runs):
                _ = m_gpu(x_gpu)
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        gpu_b256_ms = float(elapsed_ms / float(gpu_runs))
        gpu_per_sample_ms = float(gpu_b256_ms / float(gpu_batch))

    return {
        "params": params_total,
        "params_trainable": params_trainable,
        "macs": macs_val,
        "flops": flops,
        "cpu_b1_ms": cpu_b1_ms,
        "cpu_b1_p95_ms": cpu_b1_p95_ms,
        "gpu_b256_ms": gpu_b256_ms,
        "gpu_per_sample_ms": gpu_per_sample_ms,
    }


def evaluate_all_metrics(
    y_test: np.ndarray,
    test_scores: np.ndarray,
    val_scores: np.ndarray,
    y_val: Optional[np.ndarray] = None,
    x_train: Optional[np.ndarray] = None,
    x_orig: Optional[np.ndarray] = None,
    x_sanitized: Optional[np.ndarray] = None,
    channel_scores: Optional[np.ndarray] = None,
    y_channel_test: Optional[np.ndarray] = None,
    vus_l: int = 10,
    false_alarm_target: float = 0.02,
    physics_checker: Optional[PhysicsInvariantChecker] = None,
) -> Dict[str, Any]:
    """Unified non-cheating evaluation entry point returning a flat JSON-serializable dict."""
    out: Dict[str, Any] = {}
    out.update(compute_vus(y_test, test_scores, l=vus_l))
    out["auroc"] = auroc(y_test, test_scores)
    out["auprc"] = auprc(y_test, test_scores)

    val_res = point_f1_val_thresh(
        y_test=y_test,
        test_scores=test_scores,
        val_scores=val_scores,
        y_val=y_val,
        false_alarm_target=false_alarm_target,
    )
    out.update(val_res)
    out.update(best_point_f1_oracle(y_test, test_scores))

    y_pred_mask = (_as_1d_float(test_scores) >= val_res["val_threshold"]).astype(np.int64)
    out.update(event_f1(y_test, y_pred_mask))
    out.update(range_f1(y_test, y_pred_mask))
    out["clean_fir"] = clean_fir(y_test, y_pred_mask)

    if x_orig is not None and x_sanitized is not None:
        out["clean_drift_mae"] = clean_drift_mae(y_test, x_orig, x_sanitized)
        if physics_checker is not None:
            out.update(physics_checker.evaluate(x_orig=x_orig, x_sanitized=x_sanitized, y_test=y_test))
        elif x_train is not None:
            out.update(physics_invariant_residual(x_train, x_orig, x_sanitized, y_test))

    if channel_scores is not None and y_channel_test is not None:
        ch_res = channel_topk_acc(channel_scores, y_channel_test)
        if ch_res is not None:
            for k, v in ch_res.items():
                out[f"channel_{k}"] = v

    return out
