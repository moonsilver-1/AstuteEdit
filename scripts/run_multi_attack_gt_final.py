"""Unified Multi-Attack Ground-Truth Whole-Packet Sanitization Suite (q=99.9% clean calibration).

Evaluates Step Bias, Slow Ramp Drift, and Coordinated Multi-Sensor Spoofing across BOTH:
  - Independent Official BATADAL Test (2,089 h, C=43, 120 clean windows)
  - HAI-23.05 Test (C=86, 120 clean windows)

All defense policies (Peer PCA, Zero-Diag Peer Ridge, Mod-AAKR, and AstuteEdit Dual-View Gate)
are calibrated strictly on clean validation data at the identical 99.9th per-channel quantile
with zero ground-truth channel leakage. Reports Attacked MAE, Healthy MAE, Whole-Packet MAE,
% reduction vs. Direct Forwarding, and 2,000-resample paired 95% bootstrap CIs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge_deploy.edge_runtime import AstuteEdgeDeployer
from scripts.evaluate_multi_attack_gt import (
    bootstrap_ci_pct,
    extract_clean_windows,
    inject_attack,
    select_active_channels,
)
from scripts.evaluate_water_external import fit_peer_pca, fit_peer_ridge, official_data
from src.baselines.mod_aakr import ModAAKRBaseline
from src.data.datasets import load_dataset


def eval_unified(ds_key: str, q_clean: float = 0.999) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if ds_key == "batadal_official":
        data = load_dataset("batadal", mode="full", scaler_type="robust")
        eval_data = official_data(data, ROOT / "data" / "batadal" / "BATADAL_official_test.csv")
        ckpt = ROOT / "checkpoints" / "astute_edit_batadal.pt"
        min_gap = 10
        cal_cap = 2088
    elif ds_key == "hai23":
        data = load_dataset("hai23", mode="full", scaler_type="robust")
        eval_data = data
        ckpt = ROOT / "checkpoints" / "astute_edit_hai23.pt"
        min_gap = 400
        cal_cap = 8000
    else:
        raise ValueError(ds_key)

    x_tr = np.asarray(data["X_train"], dtype=np.float32)
    x_va = np.asarray(data["X_val"], dtype=np.float32)
    y_va = np.asarray(data["y_val"], dtype=np.int64)
    x_te = np.asarray(eval_data["X_test"], dtype=np.float32)
    y_te = np.asarray(eval_data["y_test"], dtype=np.int64)
    clean_val = x_va[y_va == 0]
    ch_std = np.clip(np.std(x_tr, axis=0), 0.25, 10.0).astype(np.float32)
    active_ch = select_active_channels(x_tr)

    w_ridge, b_ridge = fit_peer_ridge(x_tr)
    thr_ridge = np.quantile(np.abs(clean_val - (clean_val @ w_ridge.T + b_ridge)), q_clean, axis=0)
    w_pca, b_pca, _ = fit_peer_pca(x_tr)
    thr_pca = np.quantile(np.abs(clean_val - (clean_val @ w_pca.T + b_pca)), q_clean, axis=0)
    aakr = ModAAKRBaseline(n_channels=x_tr.shape[1], memory_size=512, seed=42, device="cpu").fit(
        x_tr, x_val=x_va, y_val=y_va
    )
    thr_aakr = np.quantile(np.abs(clean_val - aakr.predict(clean_val)["recon"]), q_clean, axis=0)

    nom = ckpt.with_stem(ckpt.stem + "_nom_jit")
    wcet = ckpt.with_stem(ckpt.stem + "_wcet_jit")
    gw = AstuteEdgeDeployer(ckpt, nom, wcet, num_threads=1)
    gw.reset_state()

    cal_sub = clean_val[: min(cal_cap, len(clean_val))]
    cal_p = np.empty((len(cal_sub), x_tr.shape[1]), dtype=np.float32)
    cal_t = np.empty((len(cal_sub), x_tr.shape[1]), dtype=np.float32)
    pm, ps = gw.ch_stats["phys"]
    tm, ts = gw.ch_stats["temp_mh"]
    with torch.inference_mode():
        for i, row in enumerate(cal_sub):
            x_t = torch.from_numpy(row[None, :])
            qt = torch.tensor([[float(i + 1000)]], dtype=torch.float32)
            _, xp, xt, nh, nh0, ncb0, nh1, ncb1 = gw.nom_fn(x_t, gw.prev_h, gw.h0, gw.cb0, gw.h1, gw.cb1, qt)
            gw.prev_h, gw.h0, gw.cb0, gw.h1, gw.cb1 = nh, nh0, ncb0, nh1, ncb1
            cal_p[i] = np.maximum(0.0, (np.abs(row - xp.numpy()[0]) - pm) / ps)
            cal_t[i] = np.maximum(0.0, (np.abs(row - xt.numpy()[0]) - tm) / ts)
    q_phys = np.quantile(cal_p[32:], q_clean, axis=0)
    q_temp = np.quantile(cal_t[32:], q_clean, axis=0)

    windows = extract_clean_windows(x_te, y_te, win_len=64, max_windows=120, min_gap=min_gap, seed=42)
    methods = ("forward", "pca", "ridge", "mod_aakr", "astute_edit")
    ds_out: Dict[str, Any] = {
        "q_clean": q_clean,
        "n_channels": int(x_tr.shape[1]),
        "n_windows": len(windows),
        "attacks": {},
    }

    print(f"\n=== [{ds_key}] Unified q_clean={q_clean} (C={x_tr.shape[1]}, W={len(windows)}) ===", flush=True)
    for atk in ("step", "ramp", "coordinated"):
        rng = np.random.default_rng(42 + ("freeze", "step", "ramp", "coordinated").index(atk) * 100)
        tot = {m: [0.0, 0.0] for m in methods}
        win_w = {m: [] for m in methods}
        ca, ch = 0, 0
        for _, cw in windows:
            xa, msk, st, sp = inject_attack(cw, atk, ch_std, active_ch, rng, warmup=32)
            ar = aakr.predict(xa[st:sp])["recon"]
            gw.reset_state()
            wa = {m: 0.0 for m in methods}
            for t in range(sp):
                row = xa[t]
                x_t = torch.from_numpy(row[None, :])
                qt = torch.tensor([[float(t + 1000)]], dtype=torch.float32)
                with torch.inference_mode():
                    _, xp, xt, nh, nh0, ncb0, nh1, ncb1 = gw.nom_fn(
                        x_t, gw.prev_h, gw.h0, gw.cb0, gw.h1, gw.cb1, qt
                    )
                pn = np.maximum(0.0, (np.abs(row - xp.numpy()[0]) - pm) / ps)
                tn = np.maximum(0.0, (np.abs(row - xt.numpy()[0]) - tm) / ts)
                sel_bool = (pn > q_phys) & (tn > q_temp)
                if np.any(sel_bool):
                    sel = sel_bool.astype(np.float32)
                    if sel.sum() > gw.k_cap:
                        keep_top = np.argsort(pn + tn)[-gw.k_cap :]
                        sel_new = np.zeros_like(sel)
                        sel_new[keep_top] = sel[keep_top]
                        sel = sel_new
                    km = torch.from_numpy((1.0 - sel)[None, :])
                    with torch.inference_mode():
                        xs, nh, nh0, ncb0, nh1, ncb1 = gw.wcet_fn(
                            x_t, km, gw.prev_h, gw.h0, gw.cb0, gw.h1, gw.cb1, qt
                        )
                    po = xs.numpy()[0]
                else:
                    po = row
                gw.prev_h, gw.h0, gw.cb0, gw.h1, gw.cb1 = nh, nh0, ncb0, nh1, ncb1
                if t < st:
                    continue
                truth = cw[t]
                held = msk[t]
                pr = (w_ridge @ row + b_ridge).astype(np.float32)
                pp = (w_pca @ row + b_pca).astype(np.float32)
                pa = ar[t - st].astype(np.float32)
                outs = {
                    "forward": row,
                    "pca": np.where(np.abs(row - pp) > thr_pca, pp, row),
                    "ridge": np.where(np.abs(row - pr) > thr_ridge, pr, row),
                    "mod_aakr": np.where(np.abs(row - pa) > thr_aakr, pa, row),
                    "astute_edit": po,
                }
                ca += int(held.sum())
                ch += int((~held).sum())
                for k, ov in outs.items():
                    ae = np.abs(ov - truth)
                    tot[k][0] += float(ae[held].sum())
                    tot[k][1] += float(ae[~held].sum())
                    wa[k] += float(ae.sum())
            for k in methods:
                win_w[k].append(wa[k])

        fwd_w = np.asarray(win_w["forward"])
        ast_w = np.asarray(win_w["astute_edit"])
        ci_f = bootstrap_ci_pct(fwd_w, ast_w)
        ci_a = bootstrap_ci_pct(np.asarray(win_w["mod_aakr"]), ast_w)
        ci_r = bootstrap_ci_pct(np.asarray(win_w["ridge"]), ast_w)
        ci_p = bootstrap_ci_pct(np.asarray(win_w["pca"]), ast_w)
        print(
            f"  {atk:11s} | vs Fwd: {ci_f[0]:+.1f}% [{ci_f[1]:+.1f}%, {ci_f[2]:+.1f}%] "
            f"| vs AAKR: {ci_a[0]:+.1f}% [{ci_a[1]:+.1f}%, {ci_a[2]:+.1f}%] "
            f"| vs PCA: {ci_p[0]:+.1f}% | vs Ridge: {ci_r[0]:+.1f}%",
            flush=True,
        )
        atk_d: Dict[str, Any] = {
            "attacked_cells": int(ca),
            "healthy_cells": int(ch),
            "vs_fwd_ci95": {"point": ci_f[0], "lo": ci_f[1], "hi": ci_f[2]},
            "vs_aakr_ci95": {"point": ci_a[0], "lo": ci_a[1], "hi": ci_a[2]},
            "vs_pca_ci95": {"point": ci_p[0], "lo": ci_p[1], "hi": ci_p[2]},
            "vs_ridge_ci95": {"point": ci_r[0], "lo": ci_r[1], "hi": ci_r[2]},
            "methods": {},
        }
        for k in methods:
            am = tot[k][0] / ca
            hm = tot[k][1] / ch
            wm = (tot[k][0] + tot[k][1]) / (ca + ch)
            vsf = (1.0 - (tot[k][0] + tot[k][1]) / (tot["forward"][0] + tot["forward"][1])) * 100.0
            atk_d["methods"][k] = {"atk_mae": am, "hlth_mae": hm, "whole_mae": wm, "vs_fwd_pct": vsf}
            print(f"    {k:12s}: Atk={am:.3f} | Hlth={hm:.4f} | Whole={wm:.5f} | vs.Fwd={vsf:+.1f}%", flush=True)
        ds_out["attacks"][atk] = atk_d

    ds_out["elapsed_s"] = float(time.perf_counter() - t0)
    return ds_out


def main() -> None:
    out = {k: eval_unified(k, q_clean=0.999) for k in ("batadal_official", "hai23")}
    out_p = ROOT / "data" / "q1_results" / "multi_attack_gt_unified_q999.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSAVED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
