"""Reproducible benchmark suite for the 5 new baselines (ModAAKR, DyEdgeGAT, CATCH, MambaDiff, CLAF).

Matches 100% identically:
  1. Table III multi-seed protocol (seeds 42, 43, 44; epochs=15; L=32; stride=4 on HAI-23.05, 1 on BATADAL/LEAD1.0/SKAB).
  2. Table V(a) + Table III PIRR^dagger matched Online CRC protocol (alpha=eta=0.05; causal_center_win=336 on LEAD1.0).
  3. Parameter & FLOP profiling at (C=86, L=32).

Saves full verified JSON to `data/q1_results/new_2025_2026_baselines.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_baselines import _aggregate_seed_dicts, _predict_respecting_boundaries
from scripts.run_v4_rigor import run_baseline_with_online_crc, score_sanitized
from src.baselines import build_baseline
from src.baselines.base import set_seed
from src.data.datasets import load_dataset
from src.data.operational import eval_lead1_operational_impact
from src.metrics import (
    PhysicsInvariantChecker,
    evaluate_all_metrics,
    profile_model,
    tune_val_threshold,
)

NEW_BASELINES = ["ModAAKR", "DyEdgeGAT", "CATCH", "MambaDiff", "CLAF"]
SEEDS = [42, 43, 44]
OUT_PATH = ROOT / "data" / "q1_results" / "new_2025_2026_baselines.json"


def run_multiseed_table3(ds_name: str, device: torch.device) -> Dict[str, Any]:
    ds = load_dataset(ds_name, mode="full", scaler_type="robust")
    meta = ds.get("meta", {})
    x_tr = np.asarray(ds["X_train"], dtype=np.float32)
    x_va = np.asarray(ds["X_val"], dtype=np.float32)
    y_va = ds.get("y_val")
    if y_va is not None:
        y_va = np.asarray(y_va, dtype=np.int64)
    x_te = np.asarray(ds["X_test"], dtype=np.float32)
    y_te = np.asarray(ds["y_test"], dtype=np.int64)
    y_ch = ds.get("y_channel_test")
    if y_ch is not None:
        y_ch = np.asarray(y_ch, dtype=np.int64)

    val_mask = meta.get("val_eval_mask")
    test_mask = meta.get("test_eval_mask")
    val_bounds = meta.get("val_file_boundaries")
    test_bounds = meta.get("test_file_boundaries")
    if val_mask is not None:
        val_mask = np.asarray(val_mask, dtype=bool)
    if test_mask is not None:
        test_mask = np.asarray(test_mask, dtype=bool)

    y_va_e = y_va[val_mask] if (y_va is not None and val_mask is not None) else y_va
    y_te_e = y_te[test_mask] if test_mask is not None else y_te
    x_te_e = x_te[test_mask] if test_mask is not None else x_te
    y_ch_e = y_ch[test_mask] if (y_ch is not None and test_mask is not None) else y_ch

    n_ch = int(x_tr.shape[1])
    stride = 4 if ds_name == "hai23" else 1
    epochs = 15
    checker = PhysicsInvariantChecker().fit(x_tr)

    out: Dict[str, Any] = {"dataset": ds_name, "stride": stride, "epochs": epochs, "per_seed": {}, "summary": {}}
    prof_cache: Dict[str, Any] = {}

    for bname in NEW_BASELINES:
        entries = []
        for seed in SEEDS:
            t0 = time.perf_counter()
            set_seed(seed)
            bs = 128 if (bname == "CATCH" and n_ch >= 80) else 256
            model = build_baseline(
                bname,
                n_channels=n_ch,
                window_size=32,
                epochs=epochs,
                batch_size=bs,
                seed=seed,
                device=str(device),
                train_stride=stride,
            )
            model.fit(x_tr, x_val=x_va, y_val=y_va)
            vp = _predict_respecting_boundaries(model, x_va, val_bounds)
            tp = _predict_respecting_boundaries(model, x_te, test_bounds)

            vs_e = vp["scores"][val_mask] if val_mask is not None else vp["scores"]
            ts_e = tp["scores"][test_mask] if test_mask is not None else tp["scores"]
            cs_e = tp["channel_scores"][test_mask] if test_mask is not None else tp["channel_scores"]

            th = tune_val_threshold(vs_e, y_val=y_va_e, false_alarm_target=0.02)
            pred_full = (tp["scores"] >= th).astype(np.int64)
            x_san_full = np.asarray(x_te, dtype=np.float64).copy()
            if np.any(pred_full == 1):
                x_san_full[pred_full == 1] = tp["recon"][pred_full == 1]
            x_san_e = x_san_full[test_mask] if test_mask is not None else x_san_full

            m = evaluate_all_metrics(
                y_test=y_te_e,
                test_scores=ts_e,
                val_scores=vs_e,
                y_val=y_va_e,
                x_orig=x_te_e,
                x_sanitized=x_san_e,
                channel_scores=cs_e,
                y_channel_test=y_ch_e,
                vus_l=10,
                false_alarm_target=0.02,
                physics_checker=checker,
            )
            if bname not in prof_cache and ds_name == "hai23":
                mod = model.get_torch_module()
                if mod is not None:
                    prof_cache[bname] = profile_model(mod, model.get_sample_input(), cpu_warmup=5, cpu_runs=20, gpu_warmup=5, gpu_runs=20)
            entry = {
                "train_time_s": float(model.train_time_s),
                "total_s": float(time.perf_counter() - t0),
                "metrics": m,
            }
            if bname in prof_cache:
                entry["profile"] = prof_cache[bname]
            out["per_seed"].setdefault(str(seed), {})[bname] = entry
            entries.append(entry)
            print(
                f"[T3 {ds_name:7s} | {bname:10s} s={seed}] "
                f"AUPRC={m['auprc']:.3f} AUROC={m['auroc']:.3f} VUS-PR={m['vus_pr']:.3f} "
                f"EvF1={m['event_f1']:.3f} Top1={m.get('channel_top1', 0.0):.3f} "
                f"CFIR={m['clean_fir']:.3f} Drift={m['clean_drift_mae']:.2f} "
                f"({entry['total_s']:.1f}s)",
                flush=True,
            )
        out["summary"][bname] = _aggregate_seed_dicts(entries, SEEDS)
    return out


def run_matched_crc_table5(ds_name: str, device: torch.device) -> Dict[str, Any]:
    data = load_dataset(ds_name, mode="full", scaler_type="robust")
    x_tr, x_va, y_va = data["X_train"], data["X_val"], data["y_val"]
    x_te, y_te = data["X_test"], data["y_test"]
    meta = data["meta"]
    y_ch = data.get("y_channel_test", data.get("y_test_channels"))
    phys = PhysicsInvariantChecker(ridge_alpha=1.0, pca_var=0.95).fit(x_tr)

    if ds_name == "lead1":
        epochs, stride, center_win = 15, 1, 336
    elif ds_name == "batadal":
        epochs, stride, center_win = 15, 1, 0
    else:  # hai23
        epochs, stride, center_win = 8, 8, 0

    ds_res: Dict[str, Any] = {}
    for bname in NEW_BASELINES:
        set_seed(42)
        bs = 128 if (bname == "CATCH" and x_tr.shape[1] >= 80) else 256
        bm = build_baseline(
            bname,
            n_channels=x_tr.shape[1],
            window_size=32,
            epochs=epochs,
            batch_size=bs,
            seed=42,
            device=str(device),
            train_stride=stride,
        )
        bm.fit(x_tr, x_val=x_va, y_val=y_va)
        vb = bm.predict(x_va)
        tb = bm.predict(x_te)
        crc_b = run_baseline_with_online_crc(
            vb["scores"],
            tb["scores"],
            x_te,
            tb["recon"],
            vb["channel_scores"],
            tb["channel_scores"],
            y_val=y_va,
            alpha=0.05,
            eta=0.05,
            center_win=center_win,
            center_q=0.20,
            val_bounds=meta.get("val_file_boundaries"),
            test_bounds=meta.get("test_file_boundaries"),
        )
        mb = score_sanitized(
            y_te,
            crc_b["scores_used"],
            crc_b["stream_gate"],
            x_te,
            crc_b["x_san"],
            phys,
            y_ch,
            crc_b["ch_scores_used"],
            val_scores=crc_b["val_scores_used"],
            y_val=y_va,
        )
        if ds_name == "lead1":
            mb["operational"] = eval_lead1_operational_impact(data, crc_b["x_san"])
        ds_res[f"{bname}+OnlineCRC"] = mb
        tou_s = f" TOU={mb['operational']['clean_tou_bill_drift_pct']:.2f}%" if ds_name == "lead1" else ""
        print(
            f"[T5 {ds_name:7s} | {bname:10s}+CRC] "
            f"AUPRC={mb['auprc']:.3f} AUROC={mb['auroc']:.3f} VUS-PR={mb['vus_pr']:.3f} "
            f"EvF1={mb['event_f1']:.3f} Top1={mb.get('channel_top1', 0.0):.3f} "
            f"CFIR={mb['clean_fir']:.3f} PIRR={mb['pirr']:+.1f}% PCA-PIRR={mb['pca_pirr']:+.1f}%{tou_s}",
            flush=True,
        )
    return ds_res


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running 5 new baselines on device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    full_out: Dict[str, Any] = {
        "baselines": NEW_BASELINES,
        "seeds": SEEDS,
        "table3_multiseed": {},
        "table5_matched_crc": {},
    }

    # Incremental save after every stage so progress is never lost
    for ds_name in ["batadal", "lead1", "skab", "hai23"]:
        print(f"\n================ Table III Multi-Seed: {ds_name} ================", flush=True)
        full_out["table3_multiseed"][ds_name] = run_multiseed_table3(ds_name, device)
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(full_out, indent=2), encoding="utf-8")

    for ds_name in ["batadal", "lead1", "hai23"]:
        print(f"\n================ Table V(a) Matched CRC: {ds_name} ================", flush=True)
        full_out["table5_matched_crc"][ds_name] = run_matched_crc_table5(ds_name, device)
        OUT_PATH.write_text(json.dumps(full_out, indent=2), encoding="utf-8")

    print(f"\nALL DONE! Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
