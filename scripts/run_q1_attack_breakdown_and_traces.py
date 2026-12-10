"""Q1 Attack Breakdown (Multi-Channel & Duration Stratification + Eq. 4-5 Verification)
and Real Physical Waveform Sanitization Case Study Export (HAI-23.05 & BATADAL).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_pilots_v3 import eval_single_model, set_seed, train_model_v3
from src.baselines import build_baseline
from src.data import load_dataset
from src.data.hai_targets import HAI23_ATTACKS
from src.metrics import PhysicsInvariantChecker, tune_val_threshold
from src.models import ConformalKeepEditGate, make_causal_windows


def _replay_freeze_flags(
    scores: np.ndarray,
    phys_scores: np.ndarray,
    val_scores: np.ndarray,
    val_phys_res: np.ndarray,
    gates_ref: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    eta: float = 0.10,
    phys_quantile: float = 0.99,
) -> Dict[str, np.ndarray]:
    """Replay exact ConformalKeepEditGate to record freeze_flag (severe_atk) and lambda_t."""
    gate_ctrl = ConformalKeepEditGate(alpha=alpha, eta=eta)
    gate_ctrl.calibrate(val_scores)
    tau_phys = float(np.quantile(val_phys_res, phys_quantile))
    base_scale = getattr(gate_ctrl, "lambda_init", max(gate_ctrl.lambda_t, 0.25))

    n = len(scores)
    gates = np.zeros(n, dtype=np.int64)
    lambdas = np.zeros(n, dtype=np.float32)
    freeze_flags = np.zeros(n, dtype=np.int64)
    consec = 0
    for t in range(n):
        sc_t = float(scores[t])
        phys_ok = float(phys_scores[t]) <= tau_phys
        lam_used = gate_ctrl.lambda_t
        g_t = int(gates_ref[t]) if gates_ref is not None else (1 if sc_t > lam_used else 0)
        consec = (consec + 1) if g_t == 1 else 0
        severe_atk = (
            (g_t == 1)
            and (not phys_ok)
            and (sc_t > 1.8 * base_scale)
            and (consec <= 200)
        )
        gate_ctrl.step(sc_t, phys_clean_proxy=phys_ok, update_crc=True)
        gates[t] = g_t
        lambdas[t] = lam_used
        freeze_flags[t] = 1 if severe_atk else 0
    return {"gates": gates, "lambdas": lambdas, "freeze_flags": freeze_flags}


def verify_eq4_5_jacobian(model: torch.nn.Module, x_sample: np.ndarray, device: torch.device) -> Dict[str, Any]:
    """Verify exact self-channel & masked-peer gradient invariance: d x_phys[c] / d x[j] == 0."""
    model.eval()
    c_dim = x_sample.shape[1]
    res: Dict[str, Any] = {}
    x_t = torch.from_numpy(x_sample[:1].astype(np.float32)).to(device).unsqueeze(1)  # (1, 1, C)

    # 1. Self-channel gradient invariance across all channels (random subset or all)
    max_self_grad = 0.0
    check_cols = list(range(min(c_dim, 20)))
    for c in check_cols:
        x_in = x_t.clone().detach().requires_grad_(True)
        _, xp = model.backbone.cross_channel_physical(x_in)
        xp[0, 0, c].backward()
        g_self = float(x_in.grad[0, 0, c].abs().item())
        if g_self > max_self_grad:
            max_self_grad = g_self
    res["max_self_grad_inf"] = max_self_grad

    # 2. Multi-channel dynamic column masking invariance for k = 1, 2, 3, 4 masked channels
    res["masked_peer_grad_by_k"] = {}
    for k in [1, 2, 3, 4]:
        if k >= c_dim - 1:
            continue
        masked_idx = list(range(k))
        keep = torch.ones((1, 1, c_dim), device=device)
        keep[0, 0, masked_idx] = 0.0
        target_c = k  # unmasked sensor
        x_in = x_t.clone().detach().requires_grad_(True)
        _, xp = model.backbone.cross_channel_physical(x_in, keep_mask=keep, x_fill=None)
        xp[0, 0, target_c].backward()
        g_masked = float(x_in.grad[0, 0, masked_idx].abs().max().item())
        res["masked_peer_grad_by_k"][str(k)] = g_masked
    return res


def _score_stratum(
    name: str,
    episodes: List[Tuple[int, int]],
    y_test: np.ndarray,
    scores: np.ndarray,
    gates: np.ndarray,
    x_test: np.ndarray,
    x_san: np.ndarray,
    checker: PhysicsInvariantChecker,
    ch_scores: Optional[np.ndarray] = None,
    y_ch_test: Optional[np.ndarray] = None,
    dt_sec: float = 1.0,
) -> Dict[str, Any]:
    if not episodes:
        return {"n_episodes": 0}
    clean_idx = np.flatnonzero(y_test == 0)
    ep_mask = np.zeros(len(y_test), dtype=bool)
    ev_hits = 0
    ttds = []
    pt_recs = []
    for s, e in episodes:
        ep_mask[s:e] = True
        g_ep = gates[s:e]
        pt_recs.append(float(np.mean(g_ep)))
        pos = np.flatnonzero(g_ep > 0)
        if pos.size > 0:
            ev_hits += 1
            ttds.append(float(pos[0]) * dt_sec)

    atk_idx = np.flatnonzero(ep_mask)
    sel_idx = np.concatenate([clean_idx, atk_idx])
    y_sub = np.concatenate([np.zeros(clean_idx.size, dtype=np.int64), np.ones(atk_idx.size, dtype=np.int64)])
    sc_sub = np.concatenate([scores[clean_idx], scores[atk_idx]])
    auroc_s = float(roc_auc_score(y_sub, sc_sub)) if len(np.unique(y_sub)) == 2 else 0.5
    auprc_s = float(average_precision_score(y_sub, sc_sub)) if len(np.unique(y_sub)) == 2 else 0.0

    phys = checker.evaluate(x_orig=x_test[sel_idx], x_sanitized=x_san[sel_idx], y_test=y_sub)

    out: Dict[str, Any] = {
        "stratum": name,
        "n_episodes": len(episodes),
        "n_attack_steps": int(atk_idx.size),
        "event_recall": float(ev_hits / len(episodes)),
        "point_recall": float(np.mean(gates[atk_idx])),
        "ttd_median_sec": float(np.median(ttds)) if ttds else None,
        "ttd_mean_sec": float(np.mean(ttds)) if ttds else None,
        "stratum_auroc": auroc_s,
        "stratum_auprc": auprc_s,
        "pirr_pct": float(phys.get("phys_ridge_atk_red_pct", 0.0)),
    }

    if ch_scores is not None and y_ch_test is not None:
        top1_hits, top3_hits, n_ch_eval = 0, 0, 0
        for idx in atk_idx:
            gt = np.flatnonzero(y_ch_test[idx] > 0)
            if gt.size == 0:
                continue
            order = np.argsort(-ch_scores[idx])
            n_ch_eval += 1
            if int(order[0]) in gt:
                top1_hits += 1
            if any(int(c) in gt for c in order[:3]):
                top3_hits += 1
        out["channel_top1"] = float(top1_hits / max(1, n_ch_eval))
        out["channel_top3"] = float(top3_hits / max(1, n_ch_eval))
    return out


def run_hai23_and_batadal(out_dir: Path, seed: int = 42) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    breakdown_all: Dict[str, Any] = {"seed": seed, "datasets": {}}

    # ---------------- 1. HAI-23.05 ----------------
    print("\n=== Q1 Attack Breakdown & Waveform Export: HAI-23.05 (full) ===", flush=True)
    hai_data = load_dataset("hai23", mode="full", scaler_type="robust")
    x_tr, x_val, y_val = hai_data["X_train"], hai_data["X_val"], hai_data["y_val"]
    x_test, y_test = hai_data["X_test"], hai_data["y_test"]
    y_ch_test = hai_data["y_channel_test"]
    meta = hai_data["meta"]
    scaler = meta["scaler"]
    ch_names = hai_data["channel_names"]
    checker_hai = PhysicsInvariantChecker(ridge_alpha=1.0, pca_var=0.95).fit(x_tr)

    # Read test2 timestamps for exact HAI23_ATTACKS mapping
    hai_dir = os.path.join(REPO_ROOT, "data", "hai-23.05")
    t2_ts = pd.to_datetime(pd.read_csv(os.path.join(hai_dir, "hai-test2.csv"), usecols=["timestamp"])["timestamp"])

    hai_episodes_meta = []
    for aid, t_s, t_e, tgts in HAI23_ATTACKS:
        if not aid.startswith("A2"):
            continue
        m = (t2_ts >= pd.Timestamp(t_s)) & (t2_ts <= pd.Timestamp(t_e)) & (y_test == 1)
        idx = np.flatnonzero(m)
        if idx.size == 0:
            continue
        hai_episodes_meta.append({
            "id": aid,
            "start": int(idx[0]),
            "end": int(idx[-1]) + 1,
            "len_s": int(idx[-1] - idx[0] + 1),
            "n_targets": len([t for t in tgts if t in ch_names]),
            "targets": [t for t in tgts if t in ch_names],
            "t_start": t_s,
            "t_end": t_e,
        })

    # Train ours + top baselines
    res_ast = train_model_v3(
        "AstuteEditMamba_v3", x_tr, x_val, y_val, meta,
        d_joint=24, window_len=32, train_stride=4, epochs=12, batch_size=128, lr=1e-3, device=device, seed=seed,
    )
    ast_m = res_ast["model"]
    met_ast, san_ast = eval_single_model("AstuteEditMamba_v3", ast_m, hai_data, res_ast["val_all_wins"], checker_hai, window_len=32, alpha=0.05)

    res_cl = train_model_v3(
        "ConformalLevMamba_v3", x_tr, x_val, y_val, meta,
        d_joint=24, window_len=32, train_stride=4, epochs=12, batch_size=128, lr=1e-3, device=device, seed=seed,
    )
    _, san_cl = eval_single_model("ConformalLevMamba_v3", res_cl["model"], hai_data, res_cl["val_all_wins"], checker_hai, window_len=32, alpha=0.05)

    # Compute val_phys_res for freeze flag replay
    val_out_ast = ast_m.predict_windows(res_ast["val_all_wins"], batch_size=256)
    x_win_hai = make_causal_windows(x_test, window_len=32)
    p1_hai = ast_m.predict_windows(x_win_hai, batch_size=256)
    replay_hai = _replay_freeze_flags(
        san_ast["stream_scores"], p1_hai["phys_scores"],
        val_out_ast["stream_scores"], val_out_ast["phys_scores"],
        gates_ref=san_ast["gates"], alpha=0.05, eta=0.10,
    )

    # Eq 4-5 Autograd Jacobian verification
    eq_check = verify_eq4_5_jacobian(ast_m, x_test[100:105], device)
    print("  Eq.(4)-(5) Jacobian check (HAI23):", eq_check, flush=True)

    # Empirical multi-channel dynamic column masking ablation on >=2 ch episodes
    multi_eps = [(ep["start"], ep["end"]) for ep in hai_episodes_meta if ep["n_targets"] >= 2]
    # Unmasked peer recovery at AstuteEdit EDIT steps (keep_mask=None in cross_channel_physical)
    x_san_unmasked = san_ast["x_sanitized"].copy()
    edit_idx = np.flatnonzero(san_ast["gates"] > 0)
    if edit_idx.size > 0:
        cg_e = san_ast["channel_gates"][edit_idx].astype(np.float32)
        x_e = x_test[edit_idx].astype(np.float32)
        xp_nomask = np.empty_like(x_e)
        with torch.no_grad():
            for i in range(0, edit_idx.size, 256):
                xb_t = torch.from_numpy(x_e[i : i + 256]).to(device).unsqueeze(1)
                _, xp_b = ast_m.backbone.cross_channel_physical(xb_t, keep_mask=None)
                xp_nomask[i : i + 256] = xp_b.squeeze(1).cpu().numpy()
        x_san_unmasked[edit_idx] = (1.0 - cg_e) * x_e + cg_e * xp_nomask

    # Top baselines on HAI-23
    hai_models: Dict[str, Dict[str, Any]] = {
        "AstuteEditMamba_v3": {
            "scores": san_ast["stream_scores"], "gates": san_ast["gates"],
            "x_san": san_ast["x_sanitized"], "ch_scores": san_ast["channel_scores"],
        },
        "AstuteEdit_NoColMask": {
            "scores": san_ast["stream_scores"], "gates": san_ast["gates"],
            "x_san": x_san_unmasked, "ch_scores": san_ast["channel_scores"],
        },
        "ConformalLevMamba_v3": {
            "scores": san_cl["stream_scores"], "gates": san_cl["gates"],
            "x_san": san_cl["x_sanitized"], "ch_scores": san_cl["channel_scores"],
        },
    }
    for bname in ["AnomalyTransformer", "SAITS", "ModernTCN", "TranAD", "NaiveOnlineTTA"]:
        print(f"  Training baseline {bname} on HAI-23...", flush=True)
        bm = build_baseline(bname, n_channels=x_tr.shape[1], window_size=32, seed=seed, train_stride=4, epochs=15, batch_size=256)
        bm.fit(x_tr, x_val=x_val, y_val=y_val)
        vp = bm.predict(x_val)
        tp = bm.predict(x_test)
        th = tune_val_threshold(vp["scores"], y_val=y_val, false_alarm_target=0.02)
        xs, _, _ = bm.sanitize(x_test, threshold=th, pred=tp)
        hai_models[bname] = {
            "scores": tp["scores"],
            "gates": (tp["scores"] >= th).astype(np.int64),
            "x_san": xs,
            "recon": tp["recon"],
            "ch_scores": tp["channel_scores"],
        }

    # Stratify HAI-23
    strata_hai = {
        "SingleChannel_1ch": [(e["start"], e["end"]) for e in hai_episodes_meta if e["n_targets"] == 1],
        "MultiChannel_ge2ch": [(e["start"], e["end"]) for e in hai_episodes_meta if e["n_targets"] >= 2],
        "MultiChannel_2ch": [(e["start"], e["end"]) for e in hai_episodes_meta if e["n_targets"] == 2],
        "MultiChannel_3_4ch": [(e["start"], e["end"]) for e in hai_episodes_meta if e["n_targets"] >= 3],
        "Duration_Short_le120s": [(e["start"], e["end"]) for e in hai_episodes_meta if e["len_s"] <= 120],
        "Duration_Med_121_250s": [(e["start"], e["end"]) for e in hai_episodes_meta if 121 <= e["len_s"] <= 250],
        "Duration_Sustained_gt250s": [(e["start"], e["end"]) for e in hai_episodes_meta if e["len_s"] > 250],
    }
    hai_bd: Dict[str, Any] = {"eq4_5_verification": eq_check, "strata": {}}
    for sname, eps in strata_hai.items():
        hai_bd["strata"][sname] = {}
        for mname, md in hai_models.items():
            if mname == "AstuteEdit_NoColMask" and "MultiChannel" not in sname:
                continue
            hai_bd["strata"][sname][mname] = _score_stratum(
                sname, eps, y_test, md["scores"], md["gates"], x_test, md["x_san"],
                checker_hai, ch_scores=md["ch_scores"], y_ch_test=y_ch_test, dt_sec=1.0,
            )
    breakdown_all["datasets"]["hai23"] = hai_bd

    # Export HAI-23 waveform trace (pick best multi-channel episode where AstuteEdit flags & localizes target)
    best_ep = None
    best_score_rank = -1.0
    for ep in hai_episodes_meta:
        if ep["n_targets"] >= 2 and 90 <= ep["len_s"] <= 300:
            s, e = ep["start"], ep["end"]
            g_rate = float(san_ast["gates"][s:e].mean())
            if g_rate > 0.5:
                # check physical excursion on target channels
                for tname in ep["targets"]:
                    cidx = ch_names.index(tname)
                    exc = float(np.max(np.abs(x_test[s:e, cidx] - p1_hai["x_hat"][s:e, cidx])))
                    rank = g_rate * exc
                    if rank > best_score_rank:
                        best_score_rank = rank
                        best_ep = (ep, tname, cidx)
    if best_ep is None:
        ep = [e for e in hai_episodes_meta if e["n_targets"] >= 1][0]
        tname = ep["targets"][0]
        best_ep = (ep, tname, ch_names.index(tname))

    ep_h, tgt_name_h, tgt_idx_h = best_ep
    lo_h = max(0, ep_h["start"] - 90)
    hi_h = min(len(x_test), ep_h["end"] + 90)
    sl_h = slice(lo_h, hi_h)

    # Pure Branch-B peer physical expectation on slice
    with torch.no_grad():
        xc_slice = torch.from_numpy(x_test[sl_h]).to(device).unsqueeze(1)
        km_slice = torch.from_numpy(1.0 - san_ast["channel_gates"][sl_h]).to(device).unsqueeze(1)
        _, xp_slice = ast_m.backbone.cross_channel_physical(xc_slice, keep_mask=km_slice, x_fill=torch.from_numpy(p1_hai["x_temp"][sl_h]).to(device).unsqueeze(1))
        x_phys_expect_norm = xp_slice.squeeze(1).cpu().numpy()[:, tgt_idx_h]

    def _inv_col(arr_1d: np.ndarray, col_idx: int) -> np.ndarray:
        tmp = np.zeros((len(arr_1d), len(ch_names)), dtype=np.float32)
        tmp[:, col_idx] = arr_1d
        return scaler.inverse_transform(tmp)[:, col_idx].astype(np.float64)

    raw_n = x_test[sl_h, tgt_idx_h]
    at_san_n = hai_models["AnomalyTransformer"]["x_san"][sl_h, tgt_idx_h]
    at_rec_n = hai_models["AnomalyTransformer"]["recon"][sl_h, tgt_idx_h]
    sa_san_n = hai_models["SAITS"]["x_san"][sl_h, tgt_idx_h]
    sa_rec_n = hai_models["SAITS"]["recon"][sl_h, tgt_idx_h]
    ae_san_n = san_ast["x_sanitized"][sl_h, tgt_idx_h]
    ae_hat_n = san_ast["x_hat"][sl_h, tgt_idx_h]

    wf_hai = {
        "dataset": "hai23",
        "episode_id": ep_h["id"],
        "t_start": ep_h["t_start"],
        "t_end": ep_h["t_end"],
        "all_target_channels": ep_h["targets"],
        "attacked_channel_name": tgt_name_h,
        "attacked_channel_idx": int(tgt_idx_h),
        "step_idx": np.arange(lo_h, hi_h).tolist(),
        "timestamps": [str(t) for t in t2_ts.iloc[sl_h]],
        "y_test": y_test[sl_h].tolist(),
        "raw_norm": raw_n.tolist(),
        "raw_phys": _inv_col(raw_n, tgt_idx_h).tolist(),
        "clean_phys_expect_norm": x_phys_expect_norm.tolist(),
        "clean_phys_expect_phys": _inv_col(x_phys_expect_norm, tgt_idx_h).tolist(),
        "at_san_norm": at_san_n.tolist(),
        "at_san_phys": _inv_col(at_san_n, tgt_idx_h).tolist(),
        "at_recon_norm": at_rec_n.tolist(),
        "at_recon_phys": _inv_col(at_rec_n, tgt_idx_h).tolist(),
        "saits_san_norm": sa_san_n.tolist(),
        "saits_san_phys": _inv_col(sa_san_n, tgt_idx_h).tolist(),
        "saits_recon_norm": sa_rec_n.tolist(),
        "saits_recon_phys": _inv_col(sa_rec_n, tgt_idx_h).tolist(),
        "astute_san_norm": ae_san_n.tolist(),
        "astute_san_phys": _inv_col(ae_san_n, tgt_idx_h).tolist(),
        "astute_x_hat_norm": ae_hat_n.tolist(),
        "astute_x_hat_phys": _inv_col(ae_hat_n, tgt_idx_h).tolist(),
        "score_s_t": san_ast["stream_scores"][sl_h].tolist(),
        "lambda_t": san_ast["lambdas"][sl_h].tolist(),
        "freeze_flag": replay_hai["freeze_flags"][sl_h].tolist(),
        "gate_keep_edit": san_ast["gates"][sl_h].tolist(),
        "channel_gate": san_ast["channel_gates"][sl_h, tgt_idx_h].tolist(),
    }
    with open(out_dir / "waveform_hai23.json", "w") as f:
        json.dump(wf_hai, f, indent=2)
    np.savez(out_dir / "waveform_hai23.npz", **{k: np.asarray(v) for k, v in wf_hai.items() if isinstance(v, list) and k != "timestamps" and k != "all_target_channels"})
    print(f"  Exported HAI-23 waveform trace ({ep_h['id']}, ch={tgt_name_h}, len={hi_h-lo_h})", flush=True)

    # ---------------- 2. BATADAL ----------------
    print("\n=== Q1 Attack Breakdown & Waveform Export: BATADAL (full) ===", flush=True)
    bat_data = load_dataset("batadal", mode="full", scaler_type="robust")
    xb_tr, xb_val, yb_val = bat_data["X_train"], bat_data["X_val"], bat_data["y_val"]
    xb_test, yb_test = bat_data["X_test"], bat_data["y_test"]
    meta_b = bat_data["meta"]
    scaler_b = meta_b["scaler"]
    ch_names_b = bat_data["channel_names"]
    checker_bat = PhysicsInvariantChecker(ridge_alpha=1.0, pca_var=0.95).fit(xb_tr)

    dy_b = np.diff(np.concatenate([[0], yb_test, [0]]))
    b_starts = np.where(dy_b == 1)[0]
    b_ends = np.where(dy_b == -1)[0]
    bat_eps = [(int(s), int(e)) for s, e in zip(b_starts, b_ends)]

    res_ast_b = train_model_v3(
        "AstuteEditMamba_v3", xb_tr, xb_val, yb_val, meta_b,
        d_joint=24, window_len=32, train_stride=1, epochs=15, batch_size=128, lr=1e-3, device=device, seed=seed,
    )
    ast_mb = res_ast_b["model"]
    _, san_ast_b = eval_single_model("AstuteEditMamba_v3", ast_mb, bat_data, res_ast_b["val_all_wins"], checker_bat, window_len=32, alpha=0.05)

    res_cl_b = train_model_v3(
        "ConformalLevMamba_v3", xb_tr, xb_val, yb_val, meta_b,
        d_joint=24, window_len=32, train_stride=1, epochs=15, batch_size=128, lr=1e-3, device=device, seed=seed,
    )
    _, san_cl_b = eval_single_model("ConformalLevMamba_v3", res_cl_b["model"], bat_data, res_cl_b["val_all_wins"], checker_bat, window_len=32, alpha=0.05)

    val_out_b = ast_mb.predict_windows(res_ast_b["val_all_wins"], batch_size=256)
    p1_b = ast_mb.predict_windows(make_causal_windows(xb_test, window_len=32), batch_size=256)
    replay_bat = _replay_freeze_flags(
        san_ast_b["stream_scores"], p1_b["phys_scores"],
        val_out_b["stream_scores"], val_out_b["phys_scores"],
        gates_ref=san_ast_b["gates"], alpha=0.05, eta=0.10,
    )

    eq_check_b = verify_eq4_5_jacobian(ast_mb, xb_test[:5], device)
    print("  Eq.(4)-(5) Jacobian check (BATADAL):", eq_check_b, flush=True)

    bat_models: Dict[str, Dict[str, Any]] = {
        "AstuteEditMamba_v3": {"scores": san_ast_b["stream_scores"], "gates": san_ast_b["gates"], "x_san": san_ast_b["x_sanitized"]},
        "ConformalLevMamba_v3": {"scores": san_cl_b["stream_scores"], "gates": san_cl_b["gates"], "x_san": san_cl_b["x_sanitized"]},
    }
    for bname in ["AnomalyTransformer", "SAITS", "ModernTCN", "TranAD", "NaiveOnlineTTA"]:
        bm = build_baseline(bname, n_channels=xb_tr.shape[1], window_size=32, seed=seed, train_stride=1, epochs=15, batch_size=256)
        bm.fit(xb_tr, x_val=xb_val, y_val=yb_val)
        vp = bm.predict(xb_val)
        tp = bm.predict(xb_test)
        th = tune_val_threshold(vp["scores"], y_val=yb_val, false_alarm_target=0.02)
        xs, _, _ = bm.sanitize(xb_test, threshold=th, pred=tp)
        bat_models[bname] = {"scores": tp["scores"], "gates": (tp["scores"] >= th).astype(np.int64), "x_san": xs, "recon": tp["recon"]}

    strata_bat = {
        "Duration_Short_le12h": [ep for ep in bat_eps if (ep[1] - ep[0]) <= 12],
        "Duration_Med_13_48h": [ep for ep in bat_eps if 13 <= (ep[1] - ep[0]) <= 48],
        "Duration_Sustained_gt48h": [ep for ep in bat_eps if (ep[1] - ep[0]) > 48],
    }
    for i, ep in enumerate(bat_eps):
        # Count channels with mean |z| > 2.5 in episode
        n_exc = int(np.sum(np.mean(np.abs(xb_test[ep[0]:ep[1]]), axis=0) > 2.5))
        strata_bat[f"Ep{i+1}_len{ep[1]-ep[0]}h_exc{n_exc}ch"] = [ep]

    bat_bd: Dict[str, Any] = {"eq4_5_verification": eq_check_b, "strata": {}}
    for sname, eps in strata_bat.items():
        bat_bd["strata"][sname] = {}
        for mname, md in bat_models.items():
            bat_bd["strata"][sname][mname] = _score_stratum(
                sname, eps, yb_test, md["scores"], md["gates"], xb_test, md["x_san"],
                checker_bat, dt_sec=3600.0,
            )
    breakdown_all["datasets"]["batadal"] = bat_bd

    with open(out_dir / "attack_breakdown.json", "w") as f:
        json.dump(breakdown_all, f, indent=2)
    print(f"Saved attack breakdown -> {out_dir / 'attack_breakdown.json'}", flush=True)

    # Export BATADAL waveform trace (pick longest sustained episode with strongest channel residual)
    ep_b = max(bat_eps, key=lambda ep: (ep[1] - ep[0]) * float(san_ast_b["gates"][ep[0]:ep[1]].mean() + 0.05))
    sb, eb = ep_b
    # Pick sensor with highest mean channel score during [sb, eb]
    tgt_idx_b = int(np.argmax(np.mean(san_ast_b["channel_scores"][sb:eb], axis=0)))
    tgt_name_b = ch_names_b[tgt_idx_b]
    lo_b = max(0, sb - 30)
    hi_b = min(len(xb_test), eb + 30)
    sl_b = slice(lo_b, hi_b)

    bat_dir = os.path.join(REPO_ROOT, "data", "batadal")
    df_ev_b = pd.read_csv(os.path.join(bat_dir, "BATADAL_dataset04.csv"))
    df_ev_b.columns = [c.strip() for c in df_ev_b.columns]
    ts_b = pd.to_datetime(df_ev_b["DATETIME"].iloc[len(df_ev_b) // 2 :].reset_index(drop=True), format="%d/%m/%y %H")

    with torch.no_grad():
        xc_b = torch.from_numpy(xb_test[sl_b]).to(device).unsqueeze(1)
        km_b = torch.from_numpy(1.0 - san_ast_b["channel_gates"][sl_b]).to(device).unsqueeze(1)
        _, xp_b = ast_mb.backbone.cross_channel_physical(xc_b, keep_mask=km_b, x_fill=torch.from_numpy(p1_b["x_temp"][sl_b]).to(device).unsqueeze(1))
        x_phys_expect_b = xp_b.squeeze(1).cpu().numpy()[:, tgt_idx_b]

    def _inv_col_b(arr_1d: np.ndarray, col_idx: int) -> np.ndarray:
        tmp = np.zeros((len(arr_1d), len(ch_names_b)), dtype=np.float32)
        tmp[:, col_idx] = arr_1d
        return scaler_b.inverse_transform(tmp)[:, col_idx].astype(np.float64)

    raw_nb = xb_test[sl_b, tgt_idx_b]
    at_san_nb = bat_models["AnomalyTransformer"]["x_san"][sl_b, tgt_idx_b]
    at_rec_nb = bat_models["AnomalyTransformer"]["recon"][sl_b, tgt_idx_b]
    sa_san_nb = bat_models["SAITS"]["x_san"][sl_b, tgt_idx_b]
    sa_rec_nb = bat_models["SAITS"]["recon"][sl_b, tgt_idx_b]
    ae_san_nb = san_ast_b["x_sanitized"][sl_b, tgt_idx_b]
    ae_hat_nb = san_ast_b["x_hat"][sl_b, tgt_idx_b]

    wf_bat = {
        "dataset": "batadal",
        "episode_bounds": [sb, eb],
        "attacked_channel_name": tgt_name_b,
        "attacked_channel_idx": int(tgt_idx_b),
        "step_idx": np.arange(lo_b, hi_b).tolist(),
        "timestamps": [str(t) for t in ts_b.iloc[sl_b]],
        "y_test": yb_test[sl_b].tolist(),
        "raw_norm": raw_nb.tolist(),
        "raw_phys": _inv_col_b(raw_nb, tgt_idx_b).tolist(),
        "clean_phys_expect_norm": x_phys_expect_b.tolist(),
        "clean_phys_expect_phys": _inv_col_b(x_phys_expect_b, tgt_idx_b).tolist(),
        "at_san_norm": at_san_nb.tolist(),
        "at_san_phys": _inv_col_b(at_san_nb, tgt_idx_b).tolist(),
        "at_recon_norm": at_rec_nb.tolist(),
        "at_recon_phys": _inv_col_b(at_rec_nb, tgt_idx_b).tolist(),
        "saits_san_norm": sa_san_nb.tolist(),
        "saits_san_phys": _inv_col_b(sa_san_nb, tgt_idx_b).tolist(),
        "saits_recon_norm": sa_rec_nb.tolist(),
        "saits_recon_phys": _inv_col_b(sa_rec_nb, tgt_idx_b).tolist(),
        "astute_san_norm": ae_san_nb.tolist(),
        "astute_san_phys": _inv_col_b(ae_san_nb, tgt_idx_b).tolist(),
        "astute_x_hat_norm": ae_hat_nb.tolist(),
        "astute_x_hat_phys": _inv_col_b(ae_hat_nb, tgt_idx_b).tolist(),
        "score_s_t": san_ast_b["stream_scores"][sl_b].tolist(),
        "lambda_t": san_ast_b["lambdas"][sl_b].tolist(),
        "freeze_flag": replay_bat["freeze_flags"][sl_b].tolist(),
        "gate_keep_edit": san_ast_b["gates"][sl_b].tolist(),
        "channel_gate": san_ast_b["channel_gates"][sl_b, tgt_idx_b].tolist(),
    }
    with open(out_dir / "waveform_batadal.json", "w") as f:
        json.dump(wf_bat, f, indent=2)
    np.savez(out_dir / "waveform_batadal.npz", **{k: np.asarray(v) for k, v in wf_bat.items() if isinstance(v, list) and k != "timestamps"})
    print(f"  Exported BATADAL waveform trace (ch={tgt_name_b}, len={hi_b-lo_b})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="results/q1")
    args = p.parse_args()
    run_hai23_and_batadal(Path(args.out_dir), seed=args.seed)


if __name__ == "__main__":
    main()
