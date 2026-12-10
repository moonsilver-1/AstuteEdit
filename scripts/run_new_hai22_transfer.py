"""Cross-year HAI-22.04 -> HAI-23.05 transfer evaluation for the 5 new baselines.

Matches Table V(b) / `run_v4_rigor.py` Wound 3 100% identically:
  - Train on HAI-22.04 (epochs=8, stride=8, L=32, seed=42).
  - Target-year 5,000-tick unlabeled commissioning scaler refresh on hai-test2[0:5000].
  - causal_center_win=512, causal_center_q=0.20 + ConformalKeepEditGate(alpha=0.05, eta=0.05).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid  # NumPy 2.x compatibility
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v4_rigor import run_baseline_with_online_crc, score_sanitized
from src.baselines import build_baseline
from src.baselines.base import set_seed
from src.data.datasets import load_dataset
from src.metrics import PhysicsInvariantChecker

NEW_BASELINES = ["ModAAKR", "DyEdgeGAT", "CATCH", "MambaDiff", "CLAF"]


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Table V(b) Cross-Year HAI-22.04 -> HAI-23.05 (device={device}) ===", flush=True)
    d22 = load_dataset("hai22_to_23", mode="full", scaler_type="robust")
    x_tr, x_va, y_va = d22["X_train"], d22["X_val"], d22["y_val"]
    x_te_all, y_te_all = d22["X_test"], d22["y_test"]

    comm_len = 5000
    x_comm_raw = x_te_all[:comm_len]
    x_rem_raw = x_te_all[comm_len:]
    y_rem = y_te_all[comm_len:]

    med_c = np.median(x_comm_raw, axis=0)
    q75 = np.percentile(x_comm_raw, 75, axis=0)
    q25 = np.percentile(x_comm_raw, 25, axis=0)
    iqr_c = q75 - q25
    std_c = np.std(x_comm_raw, axis=0)
    sc_c = np.where(iqr_c > 0.15, iqr_c, np.where(std_c > 0.15, std_c, 1.0))
    sc_c = np.clip(sc_c, 0.25, 4.0)
    x_comm = ((x_comm_raw - med_c) / sc_c).astype(np.float32)
    x_rem = ((x_rem_raw - med_c) / sc_c).astype(np.float32)

    phys_target = PhysicsInvariantChecker(ridge_alpha=1.0, pca_var=0.95).fit(x_comm)
    out: Dict[str, Any] = {"models": {}}
    out_path = ROOT / "results_q1" / "new_2025_2026_hai22_transfer.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for bname in NEW_BASELINES:
        t0 = time.perf_counter()
        set_seed(42)
        bs = 128 if bname == "CATCH" else 256
        bm = build_baseline(
            bname,
            n_channels=x_tr.shape[1],
            window_size=32,
            epochs=8,
            batch_size=bs,
            seed=42,
            device=str(device),
            train_stride=8,
        )
        bm.fit(x_tr, x_val=x_va, y_val=y_va)
        cb = bm.predict(x_comm)
        tb = bm.predict(x_rem)
        crc_b = run_baseline_with_online_crc(
            cb["scores"],
            tb["scores"],
            x_rem,
            tb["recon"],
            cb["channel_scores"],
            tb["channel_scores"],
            y_val=None,
            alpha=0.05,
            eta=0.05,
            center_win=512,
            center_q=0.20,
        )
        mb = score_sanitized(y_rem, crc_b["scores_used"], crc_b["stream_gate"], x_rem, crc_b["x_san"], phys_target)
        out["models"][f"{bname}+ScalerRefresh+CRC"] = mb
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(
            f"  [HAI22->23 | {bname:10s}] AUPRC={mb['auprc']:.3f} EvRec={mb['event_recall']:.3f} "
            f"CFIR={mb['clean_fir']:.3f} PIRR={mb['pirr']:+.1f}% ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    print(f"SAVED -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
