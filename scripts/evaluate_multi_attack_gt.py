"""Multi-attack ground-truth whole-packet sanitization evaluation on BATADAL Official Test and HAI-23.05.

Evaluates ALL FOUR threat-model attack families from Section III-B with known ground-truth x*:
  1. Frozen-Value Replay (1-3 sensors held constant for 16 ticks)
  2. Stealthy Step Bias (1-2 active sensors shifted by +/-2.5 sigma for 16 ticks)
  3. Slow Ramp Drift (1-2 active sensors ramped linearly 0 -> +/-3.5 sigma over 24 ticks)
  4. Coordinated Multi-Sensor Spoofing (3 active sensors perturbed simultaneously by +/-2.5 sigma for 16 ticks)

All gateways run strictly causally and unassisted (deciding both WHEN and WHERE to edit without
ground-truth channel masks). Reports Attacked MAE, Healthy MAE, Whole-packet MAE, % reduction vs.
Direct Forwarding, and paired 95% bootstrap confidence intervals (2,000 window resamples).

Saves verified JSON -> `data/q1_results/multi_attack_gt_sanitization.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge_deploy.edge_runtime import AstuteEdgeDeployer
from scripts.evaluate_water_external import fit_peer_pca, fit_peer_ridge, official_data
from src.baselines.mod_aakr import ModAAKRBaseline
from src.data.datasets import load_dataset


def extract_clean_windows(
    x: np.ndarray,
    y: np.ndarray,
    win_len: int = 64,
    max_windows: int = 120,
    min_gap: int = 16,
    seed: int = 42,
) -> List[Tuple[int, np.ndarray]]:
    """Extract clean windows (all y==0) with spread across the full test timeline."""
    n = len(y)
    # Find all valid start positions where y[s:s+win_len] == 0
    bad = np.cumsum(np.concatenate([[0], (y != 0).astype(np.int64)]))
    valid_starts = [s for s in range(0, n - win_len) if (bad[s + win_len] - bad[s]) == 0]
    # Subsample with min_gap spacing
    spaced = []
    last = -10**9
    for s in valid_starts:
        if s - last >= min_gap:
            spaced.append(s)
            last = s
    if len(spaced) > max_windows:
        idx = np.linspace(0, len(spaced) - 1, max_windows, dtype=int)
        spaced = [spaced[i] for i in idx]
    return [(int(s), x[s : s + win_len].astype(np.float32).copy()) for s in spaced]


def select_active_channels(x_train: np.ndarray) -> np.ndarray:
    """Identify continuous non-degenerate sensor channels (nonzero IQR and std > 0.15)."""
    std = np.std(x_train, axis=0)
    iqr = np.percentile(x_train, 75, axis=0) - np.percentile(x_train, 25, axis=0)
    active = np.flatnonzero((std > 0.15) & (iqr > 0.10))
    if active.size < 4:
        active = np.flatnonzero(std > 1e-3)
    return active


def inject_attack(
    clean_win: np.ndarray,
    attack_type: str,
    ch_std: np.ndarray,
    active_ch: np.ndarray,
    rng: np.random.Generator,
    warmup: int = 32,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Inject attack strictly after `warmup` ticks. Returns (x_atk, mask, start, stop)."""
    win_len, n_ch = clean_win.shape
    x_atk = clean_win.copy()
    mask = np.zeros((win_len, n_ch), dtype=bool)
    start = warmup

    if attack_type == "freeze":
        dur = 16
        stop = min(win_len, start + dur)
        k = int(rng.integers(1, 4))  # 1-3 sensors
        # Prefer channels that actually move during [start:stop]
        motion = np.max(np.abs(clean_win[start:stop] - clean_win[start - 1]), axis=0)
        movers = [c for c in active_ch if motion[c] > 0.25 * ch_std[c]]
        pool = np.array(movers) if len(movers) >= k else active_ch
        chans = rng.choice(pool, size=min(k, len(pool)), replace=False)
        for c in chans:
            x_atk[start:stop, c] = clean_win[start - 1, c]
            mask[start:stop, c] = True

    elif attack_type == "step":
        dur = 16
        stop = min(win_len, start + dur)
        k = int(rng.integers(1, 3))  # 1-2 sensors
        chans = rng.choice(active_ch, size=min(k, len(active_ch)), replace=False)
        for c in chans:
            sign = float(rng.choice([-1.0, 1.0]))
            mag = float(rng.uniform(2.5, 3.5)) * float(ch_std[c])
            x_atk[start:stop, c] = clean_win[start:stop, c] + sign * mag
            mask[start:stop, c] = True

    elif attack_type == "ramp":
        dur = 24
        stop = min(win_len, start + dur)
        actual_dur = stop - start
        k = int(rng.integers(1, 3))  # 1-2 sensors
        chans = rng.choice(active_ch, size=min(k, len(active_ch)), replace=False)
        ramp = np.linspace(0.2, 1.0, actual_dur, dtype=np.float32)
        for c in chans:
            sign = float(rng.choice([-1.0, 1.0]))
            mag = float(rng.uniform(3.0, 4.0)) * float(ch_std[c])
            x_atk[start:stop, c] = clean_win[start:stop, c] + sign * mag * ramp
            mask[start:stop, c] = True

    elif attack_type == "coordinated":
        dur = 16
        stop = min(win_len, start + dur)
        k = 3  # 3 sensors simultaneously spoofed
        chans = rng.choice(active_ch, size=min(k, len(active_ch)), replace=False)
        for c in chans:
            sign = float(rng.choice([-1.0, 1.0]))
            mag = float(rng.uniform(2.5, 3.5)) * float(ch_std[c])
            x_atk[start:stop, c] = clean_win[start:stop, c] + sign * mag
            mask[start:stop, c] = True
    else:
        raise ValueError(attack_type)

    return x_atk, mask, start, stop


def bootstrap_ci_pct(
    base_err: np.ndarray,
    prop_err: np.ndarray,
    n_boot: int = 2000,
    seed: int = 123,
) -> Tuple[float, float, float]:
    """Paired bootstrap 95% CI on whole-packet error reduction % = (1 - sum(prop)/sum(base))*100."""
    rng = np.random.default_rng(seed)
    n = len(base_err)
    point = float((1.0 - np.sum(prop_err) / max(np.sum(base_err), 1e-12)) * 100.0)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_sum = base_err[idx].sum(axis=1)
    p_sum = prop_err[idx].sum(axis=1)
    pct = (1.0 - p_sum / np.maximum(b_sum, 1e-12)) * 100.0
    lo, hi = np.percentile(pct, [2.5, 97.5])
    return point, float(lo), float(hi)


def eval_dataset(ds_key: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if ds_key == "batadal_official":
        data = load_dataset("batadal", mode="full", scaler_type="robust")
        eval_data = official_data(data, ROOT / "data" / "batadal" / "BATADAL_official_test.csv")
        ckpt = ROOT / "checkpoints" / "astute_edit_batadal.pt"
        max_windows = 120
        min_gap = 10
    elif ds_key == "hai23":
        data = load_dataset("hai23", mode="full", scaler_type="robust")
        eval_data = data
        ckpt = ROOT / "checkpoints" / "astute_edit_hai23.pt"
        max_windows = 120
        min_gap = 400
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

    # Fit peer baselines strictly on clean train & calibrate thresholds on clean val (99th percentile for low clean damage)
    w_ridge, b_ridge = fit_peer_ridge(x_tr)
    res_ridge_val = np.abs(clean_val - (clean_val @ w_ridge.T + b_ridge))
    thr_ridge = np.quantile(res_ridge_val, 0.99, axis=0)

    w_pca, b_pca, _ = fit_peer_pca(x_tr)
    res_pca_val = np.abs(clean_val - (clean_val @ w_pca.T + b_pca))
    thr_pca = np.quantile(res_pca_val, 0.99, axis=0)

    aakr = ModAAKRBaseline(n_channels=x_tr.shape[1], memory_size=512, seed=42, device="cpu")
    aakr.fit(x_tr, x_val=x_va, y_val=y_va)
    aakr_val_rec = aakr.predict(clean_val)["recon"]
    thr_aakr = np.quantile(np.abs(clean_val - aakr_val_rec), 0.99, axis=0)

    nom = ckpt.with_stem(ckpt.stem + "_nom_jit")
    wcet = ckpt.with_stem(ckpt.stem + "_wcet_jit")
    gateway = AstuteEdgeDeployer(ckpt, nom, wcet, num_threads=1)

    windows = extract_clean_windows(x_te, y_te, win_len=64, max_windows=max_windows, min_gap=min_gap, seed=42)
    print(f"\n=== [{ds_key}] C={x_tr.shape[1]}, active_ch={len(active_ch)}, windows={len(windows)} ===", flush=True)

    methods = ("forward", "pca", "ridge", "mod_aakr", "astute_edit")
    attack_types = ("freeze", "step", "ramp", "coordinated")
    ds_out: Dict[str, Any] = {"n_channels": int(x_tr.shape[1]), "n_windows": len(windows), "attacks": {}}

    for atk in attack_types:
        rng = np.random.default_rng(42 + attack_types.index(atk) * 100)
        win_atk_err = {m: [] for m in methods}
        win_hlth_err = {m: [] for m in methods}
        win_whole_err = {m: [] for m in methods}
        atk_cells_tot = 0
        hlth_cells_tot = 0

        for _, clean_w in windows:
            x_atk, mask, start, stop = inject_attack(clean_w, atk, ch_std, active_ch, rng, warmup=32)
            # Precompute ModAAKR reconstructions for the attack segment in one vectorized call
            aakr_rec_seg = aakr.predict(x_atk[start:stop])["recon"]

            gateway.reset_state()
            run = np.zeros(x_tr.shape[1], dtype=int)
            prev = x_atk[0]

            acc_atk = {m: 0.0 for m in methods}
            acc_hlth = {m: 0.0 for m in methods}
            n_a, n_h = 0, 0

            for t in range(stop):
                row = x_atk[t]
                run = np.where(row == prev, run + 1, 1) if t > 0 else np.ones_like(run)
                prev = row
                step = gateway.step(row)
                if t < start:
                    continue

                truth = clean_w[t]
                held = mask[t]
                seg_idx = t - start

                # Predictions
                p_ridge = (w_ridge @ row + b_ridge).astype(np.float32)
                p_pca = (w_pca @ row + b_pca).astype(np.float32)
                p_aakr = aakr_rec_seg[seg_idx].astype(np.float32)
                p_ast = step["x_sanitized"].astype(np.float32)
                g_ast = step["channel_gate"].astype(bool)

                if atk == "freeze":
                    # Freeze-replay repeat-confirmation policy (matching Table IV protocol)
                    rep = run >= 3
                    g_r = rep & (np.abs(row - p_ridge) > thr_ridge)
                    g_p = rep & (np.abs(row - p_pca) > thr_pca)
                    g_a = rep & (np.abs(row - p_aakr) > thr_aakr)
                    g_o = rep & g_ast
                else:
                    # Purely residual-driven online gating (zero freeze assumption!)
                    g_r = np.abs(row - p_ridge) > thr_ridge
                    g_p = np.abs(row - p_pca) > thr_pca
                    g_a = np.abs(row - p_aakr) > thr_aakr
                    g_o = g_ast

                outs = {
                    "forward": row,
                    "pca": np.where(g_p, p_pca, row),
                    "ridge": np.where(g_r, p_ridge, row),
                    "mod_aakr": np.where(g_a, p_aakr, row),
                    "astute_edit": np.where(g_o, p_ast, row),
                }
                n_a += int(held.sum())
                n_h += int((~held).sum())
                for m_name, out_vec in outs.items():
                    ae = np.abs(out_vec - truth)
                    acc_atk[m_name] += float(ae[held].sum())
                    acc_hlth[m_name] += float(ae[~held].sum())

            atk_cells_tot += n_a
            hlth_cells_tot += n_h
            for m_name in methods:
                win_atk_err[m_name].append(acc_atk[m_name])
                win_hlth_err[m_name].append(acc_hlth[m_name])
                win_whole_err[m_name].append(acc_atk[m_name] + acc_hlth[m_name])

        tot_cells = atk_cells_tot + hlth_cells_tot
        fwd_w = np.asarray(win_whole_err["forward"], dtype=np.float64)
        ridge_w = np.asarray(win_whole_err["ridge"], dtype=np.float64)
        aakr_w = np.asarray(win_whole_err["mod_aakr"], dtype=np.float64)
        ast_w = np.asarray(win_whole_err["astute_edit"], dtype=np.float64)

        ci_fwd = bootstrap_ci_pct(fwd_w, ast_w)
        ci_ridge = bootstrap_ci_pct(ridge_w, ast_w)
        ci_aakr = bootstrap_ci_pct(aakr_w, ast_w)

        atk_res: Dict[str, Any] = {
            "attacked_cells": int(atk_cells_tot),
            "healthy_cells": int(hlth_cells_tot),
            "methods": {},
            "astute_vs_forward_pct_ci95": {"point": ci_fwd[0], "lo": ci_fwd[1], "hi": ci_fwd[2]},
            "astute_vs_ridge_pct_ci95": {"point": ci_ridge[0], "lo": ci_ridge[1], "hi": ci_ridge[2]},
            "astute_vs_modaakr_pct_ci95": {"point": ci_aakr[0], "lo": ci_aakr[1], "hi": ci_aakr[2]},
        }
        print(f"  -- Attack: {atk:11s} (atk_cells={atk_cells_tot}, hlth_cells={hlth_cells_tot}) --", flush=True)
        for m_name in methods:
            am = float(np.sum(win_atk_err[m_name]) / max(atk_cells_tot, 1))
            hm = float(np.sum(win_hlth_err[m_name]) / max(hlth_cells_tot, 1))
            wm = float(np.sum(win_whole_err[m_name]) / max(tot_cells, 1))
            vs_f = float((1.0 - np.sum(win_whole_err[m_name]) / max(np.sum(fwd_w), 1e-12)) * 100.0)
            atk_res["methods"][m_name] = {
                "attacked_mae": am,
                "healthy_mae": hm,
                "whole_mae": wm,
                "vs_forward_pct": vs_f,
            }
            print(
                f"     {m_name:12s}: Attacked={am:.4f} | Healthy={hm:.4f} | Whole={wm:.5f} | vs.Fwd={vs_f:+.1f}%",
                flush=True,
            )
        print(
            f"     95% Paired CI (AstuteEdit vs Fwd): {ci_fwd[0]:+.1f}% [{ci_fwd[1]:+.1f}%, {ci_fwd[2]:+.1f}%] | "
            f"vs Ridge: {ci_ridge[0]:+.1f}% [{ci_ridge[1]:+.1f}%, {ci_ridge[2]:+.1f}%]",
            flush=True,
        )
        ds_out["attacks"][atk] = atk_res

    ds_out["elapsed_s"] = float(time.perf_counter() - t0)
    return ds_out


def main() -> None:
    out: Dict[str, Any] = {}
    for ds_key in ("batadal_official", "hai23"):
        out[ds_key] = eval_dataset(ds_key)
    out_path = ROOT / "data" / "q1_results" / "multi_attack_gt_sanitization.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSAVED -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
