import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import (
    auprc,
    auroc,
    best_point_f1_oracle,
    channel_topk_acc,
    clean_drift_mae,
    clean_fir,
    evaluate_all_metrics,
    event_f1,
    physics_invariant_residual,
    point_f1_val_thresh,
    profile_model,
    range_f1,
    vus_pr,
    vus_roc,
)


def test_metrics_suite() -> None:
    rng = np.random.default_rng(42)

    # 1. Synthetic test for detection + VUS + timing on N=100,000
    n = 100_000
    y_test = np.zeros(n, dtype=np.int64)
    y_test[1000:1050] = 1
    y_test[50000:50120] = 1
    scores = rng.normal(0.0, 1.0, size=n)
    scores[1000:1050] += 3.5
    scores[50000:50120] += 3.0
    val_scores = rng.normal(0.0, 1.0, size=10_000)

    t0 = time.perf_counter()
    vp = vus_pr(y_test, scores, l=10)
    vr = vus_roc(y_test, scores, l=10)
    dt = time.perf_counter() - t0
    print(f"N={n} VUS-PR={vp:.4f}, VUS-ROC={vr:.4f}, time={dt:.3f}s")
    ap = auprc(y_test, scores)
    vp0 = vus_pr(y_test, scores, l=0)
    print(f"AUPRC={ap:.4f}, VUS-PR(l=0)={vp0:.4f}")
    assert 0.3 < vp <= 1.0 and 0.9 < vr <= 1.0 and dt < 5.0

    # 2. Validation-tuned F1 vs Oracle F1 + Event F1 + Range F1 + Clean FIR
    p_val = point_f1_val_thresh(y_test, scores, val_scores, y_val=None, false_alarm_target=0.01)
    p_ora = best_point_f1_oracle(y_test, scores)
    y_pred = (scores >= p_val["val_threshold"]).astype(np.int64)
    ef = event_f1(y_test, y_pred)
    rf = range_f1(y_test, y_pred)
    fir = clean_fir(y_test, y_pred)
    print("Val F1:", p_val, "Oracle:", p_ora, "Event:", ef, "Range:", rf, "Clean-FIR:", round(fir, 4))
    assert p_ora["best_point_f1_oracle"] >= p_val["point_f1_val"] - 1e-9
    assert 0.0 <= fir <= 0.05

    # 3. Channel Top-k & Physics Invariant Residual
    c = 10
    w_proj = rng.normal(0, 1, size=(3, c))
    x_train = rng.normal(0, 1, size=(2000, 3)) @ w_proj + rng.normal(0, 0.05, size=(2000, c))
    x_orig = rng.normal(0, 1, size=(500, 3)) @ w_proj + rng.normal(0, 0.05, size=(500, c))
    y_t = np.zeros(500, dtype=np.int64)
    y_ch = np.zeros((500, c), dtype=np.int64)
    y_t[100:130] = 1
    y_ch[100:130, 2] = 1
    x_san = x_orig.copy()
    x_orig[100:130, 2] += 5.0
    ch_scores = np.abs(x_orig - x_san) + 0.01 * rng.random((500, c))
    topk = channel_topk_acc(ch_scores, y_ch)
    phys = physics_invariant_residual(x_train, x_orig, x_san, y_t)
    drift = clean_drift_mae(y_t, x_orig, x_san)
    print("Top-k:", topk, "Phys:", {k: round(v, 4) for k, v in phys.items()}, "Drift:", drift)
    assert topk["top1"] == 1.0 and phys["phys_ridge_atk_red_pct"] > 80.0 and drift == 0.0

    # 4. Profile model
    toy = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))
    prof = profile_model(toy, torch.randn(4, 16), cpu_warmup=10, cpu_runs=30, gpu_warmup=5, gpu_runs=20)
    print("Profile:", prof)
    assert prof["params"] == 16 * 32 + 32 + 32 * 16 + 16 and prof["cpu_b1_ms"] > 0
    print("ALL METRIC TESTS PASSED!")


if __name__ == "__main__":
    test_metrics_suite()
