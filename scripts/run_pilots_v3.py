"""Pilot v3 Runner: Unified Joint-Plant Mamba + Zero-Self Physical + Astute-RAG +
Online CRC + ELECTRA RTD + Counterfactual Recovery + Operational Impact + MSU/ORNL.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import (
    evaluate_counterfactual_recovery,
    eval_cps_control_impact,
    eval_lead1_operational_impact,
    get_clean_counterfactual_spans,
    load_dataset,
)
from src.metrics import (
    PhysicsInvariantChecker,
    clean_drift_mae,
    clean_fir,
    evaluate_all_metrics,
    event_f1,
    profile_model,
    range_f1,
)
from src.models import build_model_v3, make_causal_windows


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_strided_windows(
    x: np.ndarray,
    window_len: int,
    stride: int,
    file_boundaries: Optional[List[Tuple[int, int]]] = None,
) -> torch.Tensor:
    bounds = file_boundaries or [(0, x.shape[0])]
    chunks = []
    for s, e in bounds:
        seg = x[s:e].astype(np.float32)
        if seg.shape[0] < window_len:
            chunks.append(make_causal_windows(seg, window_len)[::stride])
        else:
            win = np.lib.stride_tricks.sliding_window_view(seg, window_len, axis=0)
            chunks.append(torch.from_numpy(np.transpose(win, (0, 2, 1))[::stride].copy()))
    return torch.cat(chunks, dim=0)


def profile_edge_step(model: torch.nn.Module, n_channels: int, warmup: int = 50, runs: int = 200) -> float:
    m_cpu = copy.deepcopy(model).cpu().eval()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        x_t = torch.randn(1, n_channels)
        prev_h, states = None, None
        with torch.no_grad():
            for _ in range(warmup):
                _, prev_h, states = m_cpu.backbone.step_edge(x_t, prev_h=prev_h, ssm_states=states)
            times = []
            for _ in range(runs):
                t0 = time.perf_counter()
                _, prev_h, states = m_cpu.backbone.step_edge(x_t, prev_h=prev_h, ssm_states=states)
                times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(times))
    finally:
        torch.set_num_threads(prev_threads)


def train_model_v3(
    model_name: str,
    x_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    meta: Dict[str, Any],
    d_joint: int,
    window_len: int,
    train_stride: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    n_ch = x_train.shape[1]
    model = build_model_v3(model_name, n_channels=n_ch, d_joint=d_joint, n_layers=2).to(device)
    model.backbone.init_linear_invariant(x_train, ridge_alpha=1.0)

    tr_bounds = meta.get("train_file_boundaries")
    train_wins = make_strided_windows(
        x_train, window_len=window_len, stride=train_stride, file_boundaries=tr_bounds
    )

    val_bounds = meta.get("val_file_boundaries")
    val_all_wins = make_causal_windows(x_val, window_len=window_len, file_boundaries=val_bounds)
    val_eval_mask = meta.get("val_eval_mask")
    clean_mask = np.asarray(y_val).reshape(-1) == 0
    if val_eval_mask is not None:
        clean_mask = clean_mask & np.asarray(val_eval_mask, dtype=bool).reshape(-1)
    val_clean_wins = val_all_wins[clean_mask]
    if val_clean_wins.shape[0] < 32:
        val_clean_wins = val_all_wins

    train_loader = DataLoader(TensorDataset(train_wins), batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_steps = 0
        for (xb,) in train_loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            loss, _ = model.compute_loss(xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(loss.item())
            n_steps += 1
        scheduler.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            step_v = max(1, val_clean_wins.shape[0] // 2048)
            vb_sub = val_clean_wins[::step_v][:2048]
            for i in range(0, vb_sub.shape[0], batch_size):
                vb = vb_sub[i : i + batch_size].to(device)
                out = model.backbone(vb, last_step_only=True)
                vl = F.mse_loss(out["x_joint_rec"], vb[:, -1:, :]) + F.smooth_l1_loss(out["x_phys"], vb[:, -1:, :], beta=0.5)
                val_losses.append(float(vl.item()))
        mean_val = float(np.mean(val_losses)) if val_losses else tr_loss / max(1, n_steps)
        if mean_val < best_val:
            best_val = mean_val
            best_state = copy.deepcopy(model.state_dict())
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  [{model_name}] ep {ep:02d}/{epochs} loss={tr_loss/max(1,n_steps):.4f} val={mean_val:.4f}",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    if hasattr(model, "build_bank_from_windows"):
        n_bank = model.build_bank_from_windows(train_wins, max_entries=256)
        print(f"  [{model_name}] bank entries: {n_bank}", flush=True)

    model.fit_channel_calibration(val_all_wins, y_cal=y_val, eval_mask=val_eval_mask, batch_size=256)
    return {"model": model, "train_sec": train_sec, "train_wins": train_wins, "val_all_wins": val_all_wins}


def compute_crc_metrics(
    y_test: np.ndarray,
    x_test: np.ndarray,
    gates: np.ndarray,
    x_san: np.ndarray,
    physics_checker: PhysicsInvariantChecker,
) -> Dict[str, float]:
    y_bin = (np.asarray(y_test).reshape(-1) > 0).astype(np.int64)
    tp = int(np.sum((gates == 1) & (y_bin == 1)))
    fp = int(np.sum((gates == 1) & (y_bin == 0)))
    fn = int(np.sum((gates == 0) & (y_bin == 1)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)

    ev = event_f1(y_bin, gates)
    rf = range_f1(y_bin, gates)
    # Fixed key prefix bug from v2 (`phys_ridge_atk_red_pct`, not `ridge_atk_red_pct`!)
    phys = physics_checker.evaluate(x_orig=x_test, x_sanitized=x_san, y_test=y_bin)
    return {
        "crc_clean_fir": clean_fir(y_bin, gates),
        "crc_clean_drift_mae": clean_drift_mae(y_bin, x_test, x_san),
        "crc_point_f1": float(f1),
        "crc_point_prec": float(prec),
        "crc_point_rec": float(rec),
        "crc_event_f1": float(ev["event_f1"]),
        "crc_range_f1": float(rf["range_f1"]),
        "crc_edit_rate": float(np.mean(gates)),
        "crc_ridge_atk_red_pct": float(phys.get("phys_ridge_atk_red_pct", 0.0)),
        "crc_ridge_norm_delta": float(phys.get("phys_ridge_norm_delta", 0.0)),
        "crc_pca_atk_red_pct": float(phys.get("phys_pca_atk_red_pct", 0.0)),
    }


def eval_single_model(
    model_name: str,
    model: torch.nn.Module,
    data: Dict[str, Any],
    val_all_wins: torch.Tensor,
    physics_checker: PhysicsInvariantChecker,
    window_len: int,
    alpha: float = 0.05,
    use_anchor_mask: bool = True,
    update_crc: bool = True,
    precomputed_val_out: Optional[Dict[str, np.ndarray]] = None,
    causal_ema_alpha: float = 0.0,
    causal_center_win: int = 0,
    causal_center_q: float = 0.20,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    meta = data.get("meta", {})
    x_val, y_val = data["X_val"], data["y_val"]
    x_test, y_test = data["X_test"], data["y_test"]
    y_ch_test = data.get("y_channel_test", None)

    val_mask = meta.get("val_eval_mask")
    test_mask = meta.get("test_eval_mask")
    val_bounds = meta.get("val_file_boundaries")
    test_bounds = meta.get("test_file_boundaries")

    val_out = (
        precomputed_val_out
        if precomputed_val_out is not None
        else model.predict_windows(
            val_all_wins,
            batch_size=256,
            causal_center_win=causal_center_win,
            causal_center_q=causal_center_q,
            file_boundaries=val_bounds,
        )
    )
    val_scores_all = val_out["stream_scores"]
    val_phys_all = val_out["phys_scores"]

    if val_mask is not None:
        vm = np.asarray(val_mask, dtype=bool).reshape(-1)
        val_scores_eval = val_scores_all[vm]
        y_val_eval = y_val[vm]
        val_phys_eval = val_phys_all[vm]
    else:
        val_scores_eval = val_scores_all
        y_val_eval = y_val
        val_phys_eval = val_phys_all

    clean_val_scores = val_scores_eval[y_val_eval == 0]
    clean_val_phys = val_phys_eval[y_val_eval == 0]
    if clean_val_scores.size < 20:
        clean_val_scores = val_scores_eval
        clean_val_phys = val_phys_eval

    t0 = time.perf_counter()
    san = model.sanitize_stream(
        x_test,
        val_scores=clean_val_scores,
        val_phys_res=clean_val_phys,
        alpha=alpha,
        eta=0.10,
        use_anchor_mask=use_anchor_mask,
        update_crc=update_crc,
        window_len=window_len,
        batch_size=256,
        file_boundaries=test_bounds,
        causal_ema_alpha=causal_ema_alpha,
        causal_center_win=causal_center_win,
        causal_center_q=causal_center_q,
    )
    eval_sec = time.perf_counter() - t0

    if test_mask is not None:
        tm = np.asarray(test_mask, dtype=bool).reshape(-1)
        y_t = y_test[tm]
        sc_t = san["stream_scores"][tm]
        ch_sc_t = san["channel_scores"][tm]
        x_orig_t = x_test[tm]
        x_san_t = san["x_sanitized"][tm]
        gates_t = san["gates"][tm]
        y_ch_t = None if y_ch_test is None else y_ch_test[tm]
    else:
        y_t = y_test
        sc_t = san["stream_scores"]
        ch_sc_t = san["channel_scores"]
        x_orig_t = x_test
        x_san_t = san["x_sanitized"]
        gates_t = san["gates"]
        y_ch_t = y_ch_test

    metrics = evaluate_all_metrics(
        y_test=y_t,
        test_scores=sc_t,
        val_scores=val_scores_eval,
        y_val=y_val_eval,
        x_orig=x_orig_t,
        x_sanitized=x_san_t,
        channel_scores=ch_sc_t,
        y_channel_test=y_ch_t,
        vus_l=10,
        false_alarm_target=0.02,
        physics_checker=physics_checker,
    )
    metrics.update(compute_crc_metrics(y_t, x_orig_t, gates_t, x_san_t, physics_checker))
    metrics["eval_sec"] = float(eval_sec)

    if y_ch_t is not None and y_ch_t.shape == ch_sc_t.shape:
        y_flat = (y_ch_t > 0).astype(np.int64).ravel()
        s_flat = ch_sc_t.ravel()
        if 0 < y_flat.sum() < y_flat.size:
            metrics["cell_auroc"] = float(roc_auc_score(y_flat, s_flat))
            metrics["cell_auprc"] = float(average_precision_score(y_flat, s_flat))
        cg = san["channel_gates"][np.asarray(test_mask, dtype=bool).reshape(-1)].ravel() if test_mask is not None else san["channel_gates"].ravel()
        if np.any(y_flat == 0):
            metrics["cell_crc_clean_fir"] = float(np.mean(cg[y_flat == 0] > 0.5))

    if "origin_probs" in san:
        op = san["origin_probs"]
        if test_mask is not None:
            op = op[np.asarray(test_mask, dtype=bool).reshape(-1)]
        p_norm = op[..., 0].mean(axis=1)
        p_flt = op[..., 1].max(axis=1)
        p_atk = op[..., 2].max(axis=1)
        y_bin = y_t > 0
        if np.any(y_bin):
            metrics["electra_anom_p_fault_mean"] = float(p_flt[y_bin].mean())
            metrics["electra_anom_p_attack_mean"] = float(p_atk[y_bin].mean())
        if np.any(~y_bin):
            metrics["electra_clean_p_normal_mean"] = float(p_norm[~y_bin].mean())

    return metrics, san


@torch.no_grad()
def eval_counterfactual_v3(
    model: torch.nn.Module,
    data: Dict[str, Any],
    span_lengths: Tuple[int, ...] = (4, 16, 32),
    n_windows: int = 200,
) -> Dict[str, Any]:
    """Evaluates causal anchor-masked infilling on authentic clean spans."""
    model.eval()
    device = next(model.parameters()).device
    cf = get_clean_counterfactual_spans(
        data, span_lengths=span_lengths, window_len=64, n_windows=n_windows, seed=42
    )
    w_clean = cf["windows_clean"]  # (M, 64, C)
    masks = cf["masks"]  # True = masked target span
    keep_masks = (~masks).astype(np.float32)

    preds = w_clean.copy()
    # Every prediction branch, including residual-based arbitration, sees the
    # same withheld input. The original readings are reserved for scoring.
    x_t = torch.from_numpy(np.where(masks, 0.0, w_clean)).to(device)
    km_t = torch.from_numpy(keep_masks).to(device)
    # Run causal backbone with keep_mask zeroing out masked span, plus iterative physical infill
    for i in range(0, w_clean.shape[0], 64):
        xb = x_t[i : i + 64]
        kb = km_t[i : i + 64]
        # Pass 1: physical + temporal masked infill
        raw = model._raw_view_outputs(xb, keep_mask=kb, last_step_only=False)
        x_rec = raw["x_rec"].cpu().numpy()
        m_sub = masks[i : i + 64]
        preds[i : i + 64][m_sub] = x_rec[m_sub]

    return evaluate_counterfactual_recovery(
        windows_clean=w_clean,
        windows_pred=preds,
        masks=masks,
        span_lengths=cf["span_lengths"],
        scaler=data["meta"].get("scaler"),
    )


def eval_msu_ornl_v3(
    d_joint: int, window_len: int, epochs: int, batch_size: int, device: torch.device, seed: int = 42
) -> Dict[str, Any]:
    """Evaluates 3-class Fault-vs-Attack Disentanglement on MSU/ORNL PMU benchmark."""
    print("\n=== MSU/ORNL 3-Class Fault-vs-Attack Disentanglement (v3) ===", flush=True)
    data = load_dataset("msu_ornl", mode="pilot", scaler_type="robust")
    meta = data["meta"]
    # Smoothly compress extreme PMU fault spikes while keeping normal scale linear
    x_tr = np.arcsinh(data["X_train"]).astype(np.float32)
    x_va = np.arcsinh(data["X_val"]).astype(np.float32)
    x_te = np.arcsinh(data["X_test"]).astype(np.float32)
    x_tr3 = np.arcsinh(meta["X_train_3class"]).astype(np.float32)
    y_tr3 = meta["y_train_3class"]
    y_va = meta["y_val_3class"]
    y_te = meta["y_test_3class"]
    n_ch = x_tr.shape[1]

    # 1) Self-supervised AstuteElectraMamba_v3 strictly on clean NoEvents rows (X_train)
    clean_tr = x_tr
    res = train_model_v3(
        "AstuteElectraMamba_v3",
        x_train=clean_tr,
        x_val=x_va,
        y_val=(y_va > 0).astype(np.int64),
        meta={},
        d_joint=d_joint,
        window_len=window_len,
        train_stride=1,
        epochs=epochs,
        batch_size=min(batch_size, max(16, clean_tr.shape[0] // 4)),
        lr=1e-3,
        device=device,
        seed=seed,
    )
    model = res["model"]
    test_wins = make_causal_windows(x_te, window_len=window_len)
    out = model.predict_windows(test_wins, batch_size=256)
    sc = out["stream_scores"]
    op = out["origin_probs"]

    anom = y_te > 0
    y_fa = (y_te[anom] == 2).astype(np.int64)
    p_atk_rel = op[anom, :, 2].mean(axis=1) / np.maximum(1e-6, op[anom, :, 1].mean(axis=1) + op[anom, :, 2].mean(axis=1))
    zs_fa_auc = float(roc_auc_score(y_fa, p_atk_rel)) if len(np.unique(y_fa)) == 2 else 0.5
    zs_det_auc = float(roc_auc_score((y_te > 0).astype(np.int64), sc))

    # 2) End-to-end 3-class Dual-View (z_temp, z_phys) + ELECTRA-RTD fine-tuning on X_train_3class
    tr_wins = make_causal_windows(x_tr3, window_len=window_len)
    val_wins = make_causal_windows(x_va, window_len=window_len)
    tr_lbls = y_tr3

    k_top = min(n_ch, 6)
    # Features: h_joint(D) + rtd_mean(3) + rtd_max(3) + [rp, rm, rj, (rp-rm)](16) + dyn(D)
    dyn_proj = torch.nn.Sequential(
        torch.nn.Linear(n_ch * 3, d_joint),
        torch.nn.LayerNorm(d_joint),
        torch.nn.SiLU(),
    ).to(device)
    head_3 = torch.nn.Sequential(
        torch.nn.Linear(d_joint * 2 + 22, 96),
        torch.nn.LayerNorm(96),
        torch.nn.SiLU(),
        torch.nn.Dropout(0.15),
        torch.nn.Linear(96, 48),
        torch.nn.SiLU(),
        torch.nn.Linear(48, 3),
    ).to(device)

    def _dual_view_logits(xb: torch.Tensor) -> torch.Tensor:
        bo = model.backbone(xb, last_step_only=True)
        x_r = xb[:, -1, :]
        dx = x_r - xb[:, -2, :] if xb.shape[1] > 1 else torch.zeros_like(x_r)
        sd_w = xb.std(dim=1)
        dyn_f = dyn_proj(torch.cat([x_r, dx, sd_w], dim=-1))

        xj = bo["x_joint_rec"][:, -1:, :]
        xp = bo["x_phys"][:, -1:, :]
        xm = bo["x_temp_mh"][:, -1:, :]
        rtd = model.electra(x_r.unsqueeze(1), xj, xp, xm)
        rtd_l = rtd["rtd_logits"][:, -1, :, :]  # (B, C, 3)

        rj = (x_r - xj[:, 0, :]).abs()
        rp = (x_r - xp[:, 0, :]).abs()
        rm = (x_r - xm[:, 0, :]).abs()
        geo = rp - rm
        stats = torch.cat([
            rtd_l.mean(dim=1),
            rtd_l.max(dim=1).values,
            rp.mean(dim=1, keepdim=True),
            rp.std(dim=1, keepdim=True),
            rp.max(dim=1, keepdim=True).values,
            rp.topk(k_top, dim=1).values.mean(dim=1, keepdim=True),
            rm.mean(dim=1, keepdim=True),
            rm.std(dim=1, keepdim=True),
            rm.max(dim=1, keepdim=True).values,
            rm.topk(k_top, dim=1).values.mean(dim=1, keepdim=True),
            rj.mean(dim=1, keepdim=True),
            rj.std(dim=1, keepdim=True),
            rj.max(dim=1, keepdim=True).values,
            geo.mean(dim=1, keepdim=True),
            geo.std(dim=1, keepdim=True),
            geo.max(dim=1, keepdim=True).values,
            geo.min(dim=1, keepdim=True).values,
            (rp / (rm + 0.1)).mean(dim=1, keepdim=True),
        ], dim=-1)
        feats = torch.cat([bo["h_joint"][:, -1, :], dyn_f, stats], dim=-1)
        return head_3(feats)

    params = list(model.backbone.parameters()) + list(model.electra.parameters()) + list(dyn_proj.parameters()) + list(head_3.parameters())
    opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-4)
    n_ep_3 = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep_3)
    counts = np.bincount(tr_lbls, minlength=3).astype(np.float32)
    cw = torch.tensor(np.sqrt(counts.sum() / np.maximum(counts, 1.0)), device=device)
    cw = cw / cw.mean()
    ds_f = DataLoader(TensorDataset(tr_wins, torch.from_numpy(tr_lbls.astype(np.int64))), batch_size=128, shuffle=True)

    best_f1 = -1.0
    best_state = None
    for _ in range(n_ep_3):
        model.train(); dyn_proj.train(); head_3.train()
        for xb, lb in ds_f:
            xb, lb = xb.to(device), lb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(_dual_view_logits(xb), lb, weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()

        model.eval(); dyn_proj.eval(); head_3.eval()
        vp = []
        with torch.no_grad():
            for i in range(0, val_wins.shape[0], 256):
                vp.append(_dual_view_logits(val_wins[i : i + 256].to(device)).argmax(dim=-1).cpu().numpy())
        vf1 = float(f1_score(y_va, np.concatenate(vp), average="macro"))
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = (
                copy.deepcopy(model.state_dict()),
                copy.deepcopy(dyn_proj.state_dict()),
                copy.deepcopy(head_3.state_dict()),
            )

    if best_state is not None:
        model.load_state_dict(best_state[0])
        dyn_proj.load_state_dict(best_state[1])
        head_3.load_state_dict(best_state[2])

    model.eval(); dyn_proj.eval(); head_3.eval()
    probs_l = []
    with torch.no_grad():
        for i in range(0, test_wins.shape[0], 256):
            probs_l.append(torch.softmax(_dual_view_logits(test_wins[i : i + 256].to(device)), dim=-1).cpu().numpy())
    probs_te = np.concatenate(probs_l, axis=0)
    pred_3 = np.argmax(probs_te, axis=1)
    macro_f1 = float(f1_score(y_te, pred_3, average="macro"))
    fa_auc = float(roc_auc_score(y_fa, probs_te[anom, 2] / np.maximum(1e-6, probs_te[anom, 1] + probs_te[anom, 2])))
    atk_vs_all_auc = float(roc_auc_score((y_te == 2).astype(np.int64), probs_te[:, 2]))

    res_msu = {
        "zero_shot_det_auroc": zs_det_auc,
        "zero_shot_fault_vs_attack_auroc": zs_fa_auc,
        "disentangle_3class_macro_f1": macro_f1,
        "disentangle_fault_vs_attack_auroc": fa_auc,
        "attack_vs_rest_auroc": atk_vs_all_auc,
    }
    print("  MSU/ORNL v3 results:", {k: round(v, 4) for k, v in res_msu.items()}, flush=True)
    return res_msu


def run_dataset_v3(
    dataset_name: str,
    mode: str,
    d_joint: int,
    window_len: int,
    train_stride: int,
    epochs: int,
    batch_size: int,
    lr: float,
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
    run_ablations: bool = True,
) -> None:
    print(f"\n=== PILOT v3: {dataset_name} (mode={mode}, d_joint={d_joint}) on {device} ===", flush=True)
    data = load_dataset(dataset_name, mode=mode, scaler_type="robust")
    x_train = data["X_train"]
    meta = data.get("meta", {})
    n_ch = x_train.shape[1]
    print(
        f"Shapes: train={x_train.shape}, val={data['X_val'].shape} (pos={data['y_val'].mean():.3f}), "
        f"test={data['X_test'].shape} (pos={data['y_test'].mean():.3f}), ch_gt={data['y_channel_test'] is not None}",
        flush=True,
    )

    physics_checker = PhysicsInvariantChecker(ridge_alpha=1.0, pca_var=0.95).fit(x_train)
    model_names = ["ConformalLevMamba_v3", "AstuteEditMamba_v3", "AstuteElectraMamba_v3"]
    pilot_results: Dict[str, Any] = {"dataset": dataset_name, "mode": mode, "version": "v3", "models": {}}
    trained_models: Dict[str, Any] = {}
    ema_alpha = 0.0
    center_win_map = {"hai22_to_23": 512, "lead1": 336, "skab": 192}
    center_win = center_win_map.get(dataset_name, 0)

    for mname in model_names:
        print(f"\n--- Training {mname} ---", flush=True)
        res = train_model_v3(
            model_name=mname,
            x_train=x_train,
            x_val=data["X_val"],
            y_val=data["y_val"],
            meta=meta,
            d_joint=d_joint,
            window_len=window_len,
            train_stride=train_stride,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            seed=seed,
        )
        model = res["model"]
        trained_models[mname] = res

        metrics, san = eval_single_model(
            mname, model, data, res["val_all_wins"], physics_checker,
            window_len=window_len, alpha=0.05, causal_ema_alpha=ema_alpha,
            causal_center_win=center_win,
        )
        prof = profile_model(
            model, torch.randn(1, window_len, n_ch), cpu_warmup=30, cpu_runs=100, gpu_warmup=20, gpu_runs=60
        )
        prof["cpu_b1_step_ms"] = profile_edge_step(model, n_channels=n_ch)
        metrics["profile"] = prof
        metrics["train_sec"] = float(res["train_sec"])

        # Counterfactual & Operational Impact on supported benchmarks
        if dataset_name in ("hai23", "batadal", "lead1"):
            metrics["counterfactual"] = eval_counterfactual_v3(model, data)
        if dataset_name == "lead1":
            metrics["operational"] = eval_lead1_operational_impact(data, san["x_sanitized"])
        elif dataset_name in ("hai23", "hai22_to_23", "batadal", "skab"):
            y_pred_bin = (san["stream_scores"] >= metrics["val_threshold"]).astype(np.int64)
            metrics["operational"] = eval_cps_control_impact(
                data, y_pred_bin, san["x_sanitized"], scores=san["stream_scores"]
            )

        pilot_results["models"][mname] = metrics
        pirr = metrics.get("phys_ridge_atk_red_pct", 0.0)
        ndelta = metrics.get("phys_ridge_norm_delta", 0.0)
        top1 = metrics.get("channel_top1", -1.0)
        c_auc = metrics.get("cell_auroc", -1.0)
        print(
            f"  >> {mname}: VUS-PR={metrics['vus_pr']:.4f}, AUROC={metrics['auroc']:.4f}, "
            f"AUPRC={metrics['auprc']:.4f}, EvF1={metrics['event_f1']:.4f}, "
            f"CleanFIR={metrics['clean_fir']:.4f}, CRC-FIR={metrics['crc_clean_fir']:.4f}, "
            f"Top1={top1:.4f}, CellAUC={c_auc:.4f}, PIRR={pirr:.2f}% (dN={ndelta:+.4f}), "
            f"CRC-PIRR={metrics['crc_ridge_atk_red_pct']:.2f}%, "
            f"FLOPs={prof['flops']/1e6:.2f}M, CPU={prof['cpu_b1_ms']:.2f}ms (step={prof['cpu_b1_step_ms']:.2f}ms)",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"pilot_v3_{dataset_name}.json", "w") as f:
        json.dump(pilot_results, f, indent=2)

    if not run_ablations:
        return

    ablations: Dict[str, Any] = {"dataset": dataset_name, "mode": mode, "version": "v3"}
    ast_model = trained_models["AstuteEditMamba_v3"]["model"]
    train_wins = trained_models["AstuteEditMamba_v3"]["train_wins"]
    val_wins = trained_models["AstuteEditMamba_v3"]["val_all_wins"]

    print(f"\n--- Ablation 1: Byzantine Memory Poisoning ({dataset_name}) ---", flush=True)
    poison_res: Dict[str, Any] = {}
    for agg in ["static_w", "softmax", "trimmed", "trimmed_reweighted"]:
        poison_res[agg] = {}
        ast_model.memory.aggregation_mode = agg
        ast_model.build_bank_from_windows(train_wins, max_entries=256)
        clean_val_out = ast_model.predict_windows(
            val_wins,
            batch_size=256,
            causal_center_win=center_win,
            file_boundaries=meta.get("val_file_boundaries"),
        )
        for frac in [0.0, 0.2, 0.4]:
            ast_model.build_bank_from_windows(train_wins, max_entries=256)
            if frac > 0.0:
                ast_model.memory.poison_bank_fraction(frac, scale=5.0, seed=42)
            m_res, _ = eval_single_model(
                "AstuteEditMamba_v3", ast_model, data, val_wins, physics_checker,
                window_len=window_len, alpha=0.05, precomputed_val_out=clean_val_out,
                causal_ema_alpha=ema_alpha, causal_center_win=center_win,
            )
            poison_res[agg][str(frac)] = {
                "vus_pr": m_res["vus_pr"], "auroc": m_res["auroc"],
                "clean_drift_mae": m_res["clean_drift_mae"],
                "phys_ridge_atk_red_pct": m_res.get("phys_ridge_atk_red_pct", 0.0),
            }
            print(f"  agg={agg:18s} p={frac:.1f} -> VUS-PR={m_res['vus_pr']:.4f}, AUROC={m_res['auroc']:.4f}, Drift={m_res['clean_drift_mae']:.4f}", flush=True)
    ast_model.memory.aggregation_mode = "trimmed_reweighted"
    ast_model.build_bank_from_windows(train_wins, max_entries=256)
    ablations["byzantine_poisoning"] = poison_res

    print(f"\n--- Ablation 2: KEEP-Anchor Masking ({dataset_name}) ---", flush=True)
    mask_res: Dict[str, Any] = {}
    for mname in ["ConformalLevMamba_v3", "AstuteEditMamba_v3"]:
        m_obj = trained_models[mname]["model"]
        vw = trained_models[mname]["val_all_wins"]
        mask_res[mname] = {}
        for use_m in [False, True]:
            r_m, _ = eval_single_model(
                mname, m_obj, data, vw, physics_checker, window_len=window_len, alpha=0.05,
                use_anchor_mask=use_m, causal_ema_alpha=ema_alpha, causal_center_win=center_win,
            )
            mask_res[mname][f"anchor_mask_{use_m}"] = {
                "vus_pr": r_m["vus_pr"], "crc_range_f1": r_m["crc_range_f1"],
                "phys_ridge_atk_red_pct": r_m.get("phys_ridge_atk_red_pct", 0.0),
            }
            print(f"  {mname:20s} mask={str(use_m):5s} -> VUS-PR={r_m['vus_pr']:.4f}, PIRR={r_m.get('phys_ridge_atk_red_pct',0.0):.2f}%", flush=True)
    ablations["anchor_masking"] = mask_res

    print(f"\n--- Ablation 3: Online CRC Alpha Sweep ({dataset_name}) ---", flush=True)
    crc_res: Dict[str, Any] = {}
    for alpha in [0.01, 0.02, 0.05, 0.10]:
        r_a, _ = eval_single_model(
            "AstuteEditMamba_v3", ast_model, data, val_wins, physics_checker,
            window_len=window_len, alpha=alpha, causal_ema_alpha=ema_alpha, causal_center_win=center_win,
        )
        crc_res[str(alpha)] = {
            "crc_clean_fir": r_a["crc_clean_fir"], "crc_clean_drift_mae": r_a["crc_clean_drift_mae"],
            "crc_event_f1": r_a["crc_event_f1"], "crc_range_f1": r_a["crc_range_f1"],
            "crc_ridge_atk_red_pct": r_a["crc_ridge_atk_red_pct"],
        }
        print(f"  alpha={alpha:.2f} -> CleanFIR={r_a['crc_clean_fir']:.4f}, EvF1={r_a['crc_event_f1']:.4f}, CRC-PIRR={r_a['crc_ridge_atk_red_pct']:.2f}%", flush=True)
    ablations["crc_alpha_sweep"] = crc_res

    with open(out_dir / f"ablations_v3_{dataset_name}.json", "w") as f:
        json.dump(ablations, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="hai23")
    parser.add_argument("--mode", type=str, default="pilot")
    parser.add_argument("--d_joint", type=int, default=36)
    parser.add_argument("--window_len", type=int, default=32)
    parser.add_argument("--train_stride", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_ablations", action="store_true")
    parser.add_argument("--out_dir", type=str, default="results/pilots")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    if args.dataset == "msu_ornl":
        res = eval_msu_ornl_v3(
            d_joint=args.d_joint, window_len=args.window_len, epochs=args.epochs,
            batch_size=args.batch_size, device=device, seed=args.seed,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "pilot_v3_msu_ornl.json", "w") as f:
            json.dump(res, f, indent=2)
        return

    run_dataset_v3(
        dataset_name=args.dataset, mode=args.mode, d_joint=args.d_joint,
        window_len=args.window_len, train_stride=args.train_stride,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        out_dir=out_dir, device=device, seed=args.seed, run_ablations=not args.no_ablations,
    )


if __name__ == "__main__":
    main()
