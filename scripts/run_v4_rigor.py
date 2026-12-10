"""V4 Experimental Rigor & Optimization Suite (Closes All 4 Deep-Review Wounds):
1. Wound 1: 100% Symmetric Preprocessing (causal_center_win=336 on LEAD1.0) +
            100% Symmetric ConformalKeepEditGate (alpha=0.05, eta=0.05) across
            all 6 baselines + AstuteEditMamba_v3 on LEAD1.0, BATADAL, HAI-23.05.
2. Wound 2: Inference-cached & JIT-frozen step_edge Nominal (g_t=0) vs Attack WCET (g_t=1)
            plus symmetric Horizon Scaling L in {32, 64, 128, 256, 512} across all models
            (1-thread CPU FP32, torch.inference_mode + torch.jit.trace/freeze).
3. Wound 3: HAI-22.04 -> HAI-23.05 Zero-Label, Zero-Backprop Closed-Form Commissioning
            (scaler + zero-diagonal Ridge W_lin + memory bank + conformal quantiles)
            vs all 6 baselines given identical target-year scaler refresh + Online CRC.
4. Wound 4: Empirical Delayed-Detection SSM ISS State-Error Purge on real HAI-23.05 Ep. A206.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_pilots_v3 import set_seed, train_model_v3
from src.baselines import build_baseline
from src.data import load_dataset
from src.data.operational import eval_lead1_operational_impact
from src.metrics import (
    PhysicsInvariantChecker,
    auprc,
    auroc,
    channel_topk_acc,
    clean_drift_mae,
    clean_fir,
    event_f1,
    tune_val_threshold,
    vus_pr,
)
from src.models.conformal_edit import ConformalKeepEditGate
from src.models.models_v3 import build_model_v3, causal_rolling_baseline, make_causal_windows


BASE_LIST = ["RobustZ_SubPCA", "GDN", "ModernTCN", "TranAD", "AnomalyTransformer", "SAITS"]


def score_sanitized(
    y_test: np.ndarray,
    scores: np.ndarray,
    gate_stream: np.ndarray,
    x_orig: np.ndarray,
    x_san: np.ndarray,
    phys: PhysicsInvariantChecker,
    y_ch: Any = None,
    ch_scores: Any = None,
    val_scores: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    g = np.asarray(gate_stream, dtype=np.int64).ravel()
    ev = event_f1(y_test, g)
    pirr_d = phys.evaluate(x_orig=x_orig, x_sanitized=x_san, y_test=y_test)
    res: Dict[str, Any] = {
        "vus_pr": float(vus_pr(y_test, scores, l=10)),
        "auroc": float(auroc(y_test, scores)),
        "auprc": float(auprc(y_test, scores)),
        "event_f1": float(ev.get("event_f1", 0.0)),
        "event_recall": float(ev.get("event_recall", 0.0)),
        "event_precision": float(ev.get("event_precision", 0.0)),
        "clean_fir": float(clean_fir(y_test, g)),
        "clean_drift_mae": float(clean_drift_mae(y_test, x_orig, x_san)),
        "pirr": float(pirr_d.get("phys_ridge_atk_red_pct", 0.0)),
        "pca_pirr": float(pirr_d.get("phys_pca_atk_red_pct", 0.0)),
    }
    if val_scores is not None:
        th = tune_val_threshold(val_scores, y_val=y_val, false_alarm_target=0.02)
        ev_vt = event_f1(y_test, (scores >= th).astype(np.int64))
        res["val_thresh_event_f1"] = float(ev_vt.get("event_f1", 0.0))
    if y_ch is not None and ch_scores is not None:
        tk = channel_topk_acc(ch_scores, y_ch)
        if tk is not None:
            res["channel_top1"] = float(tk.get("top1", 0.0))
            res["channel_top3"] = float(tk.get("top3", 0.0))
    return res


def run_baseline_with_online_crc(
    val_scores_raw: np.ndarray,
    test_scores_raw: np.ndarray,
    x_test: np.ndarray,
    x_hat: np.ndarray,
    val_chan_scores_raw: np.ndarray,
    test_chan_scores_raw: np.ndarray,
    y_val: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    eta: float = 0.05,
    center_win: int = 0,
    center_q: float = 0.20,
    val_bounds: Optional[List[Tuple[int, int]]] = None,
    test_bounds: Optional[List[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Bolt IDENTICAL causal rolling centering + ConformalKeepEditGate onto any baseline."""
    t_len, n_ch = x_test.shape
    if center_win > 0:
        v_base = causal_rolling_baseline(val_chan_scores_raw, win=center_win, q=center_q, file_boundaries=val_bounds)
        t_base = causal_rolling_baseline(test_chan_scores_raw, win=center_win, q=center_q, file_boundaries=test_bounds)
        v_c = np.maximum(0.0, val_chan_scores_raw - v_base).astype(np.float32)
        t_c = np.maximum(0.0, test_chan_scores_raw - t_base).astype(np.float32)
        v_s = (0.5 * np.max(v_c, axis=1) + 0.5 * np.mean(v_c, axis=1)).astype(np.float32)
        t_s = (0.5 * np.max(t_c, axis=1) + 0.5 * np.mean(t_c, axis=1)).astype(np.float32)
    else:
        v_c = val_chan_scores_raw
        t_c = test_chan_scores_raw
        v_s = val_scores_raw
        t_s = test_scores_raw

    if y_val is not None and int(np.sum(y_val == 0)) >= 20:
        v_cal_s = v_s[y_val == 0]
        v_cal_c = v_c[y_val == 0]
    else:
        v_cal_s = v_s
        v_cal_c = v_c

    gate = ConformalKeepEditGate(alpha=alpha, eta=eta)
    gate.calibrate(v_cal_s)
    ch_thr = np.quantile(v_cal_c, 0.99, axis=0)
    k_cap = max(5, int(math.ceil(0.25 * n_ch)))
    stream_g = np.zeros(t_len, dtype=np.int64)
    x_san = x_test.copy()
    for t in range(t_len):
        g_t, _, _ = gate.step(float(t_s[t]), phys_clean_proxy=True, update_crc=True)
        stream_g[t] = g_t
        if g_t == 1:
            over = t_c[t] - ch_thr
            cand = np.where(over > 0)[0]
            if cand.size == 0:
                cand = np.array([int(np.argmax(t_c[t]))])
            elif cand.size > k_cap:
                cand = cand[np.argsort(over[cand])[-k_cap:]]
            x_san[t, cand] = x_hat[t, cand]
    return {
        "stream_gate": stream_g,
        "x_san": x_san,
        "scores_used": t_s,
        "ch_scores_used": t_c,
        "val_scores_used": v_s,
    }


def run_wound1_dataset(ds_name: str, device: torch.device) -> Dict[str, Any]:
    print(f"\n=== [Wound 1] 100% Symmetric Parity on {ds_name} (device={device}) ===", flush=True)
    data = load_dataset(ds_name, mode="full", scaler_type="robust")
    x_tr, x_va, y_va = data["X_train"], data["X_val"], data["y_val"]
    x_te, y_te = data["X_test"], data["y_test"]
    meta = data["meta"]
    y_ch = data.get("y_channel_test", data.get("y_test_channels"))
    phys = PhysicsInvariantChecker(ridge_alpha=1.0, pca_var=0.95).fit(x_tr)

    if ds_name == "lead1":
        epochs, stride, ast_bs, center_win = 15, 1, 128, 336
    elif ds_name == "batadal":
        epochs, stride, ast_bs, center_win = 15, 1, 128, 0
    else:  # hai23
        epochs, stride, ast_bs, center_win = 8, 8, 256, 0

    ds_res: Dict[str, Any] = {}
    ours_tr = train_model_v3(
        "AstuteEditMamba_v3", x_tr, x_va, y_va, meta,
        d_joint=24, window_len=32, train_stride=stride, epochs=epochs,
        batch_size=ast_bs, lr=1e-3, device=device, seed=42,
    )
    ours_mod = ours_tr["model"]
    val_wins = make_causal_windows(x_va, 32, meta.get("val_file_boundaries"))
    val_o = ours_mod.predict_windows(
        val_wins, batch_size=256, causal_center_win=center_win, causal_center_q=0.20,
        file_boundaries=meta.get("val_file_boundaries"),
    )
    c_vs = val_o["stream_scores"][y_va == 0] if int(np.sum(y_va == 0)) >= 20 else val_o["stream_scores"]
    c_vp = val_o["phys_scores"][y_va == 0] if int(np.sum(y_va == 0)) >= 20 else val_o["phys_scores"]
    san_o = ours_mod.sanitize_stream(
        x_te, val_scores=c_vs, alpha=0.05, eta=0.05,
        use_anchor_mask=True, update_crc=True, window_len=32, batch_size=256,
        val_phys_res=c_vp, file_boundaries=meta.get("test_file_boundaries"),
        causal_ema_alpha=0.0, causal_center_win=center_win, causal_center_q=0.20,
    )
    g_o = san_o["gates"]
    x_o = san_o["x_sanitized"]
    m_o = score_sanitized(
        y_te, san_o["stream_scores"], g_o, x_te, x_o, phys, y_ch, san_o["channel_scores"],
        val_scores=val_o["stream_scores"], y_val=y_va,
    )
    if ds_name == "lead1":
        m_o["operational"] = eval_lead1_operational_impact(data, x_o)
    ds_res["AstuteEditMamba_v3"] = m_o
    print(
        f"  {ds_name} | AstuteEditMamba_v3: VUS-PR={m_o['vus_pr']:.4f}, AUPRC={m_o['auprc']:.4f}, "
        f"EvF1={m_o['event_f1']:.4f}, CFIR={m_o['clean_fir']:.4f}, Top1={m_o.get('channel_top1', 0.0):.4f}, "
        f"PIRR={m_o['pirr']:.1f}%", flush=True,
    )

    for bname in BASE_LIST:
        set_seed(42)
        kw: Dict[str, Any] = {"window_size": 32, "seed": 42, "train_stride": stride}
        if bname != "RobustZ_SubPCA":
            kw.update({"epochs": epochs, "batch_size": 256, "device": str(device)})
        bm = build_baseline(bname, n_channels=x_tr.shape[1], **kw)
        bm.fit(x_tr, x_val=x_va, y_val=y_va)
        vb = bm.predict(x_va)
        tb = bm.predict(x_te)
        crc_b = run_baseline_with_online_crc(
            vb["scores"], tb["scores"], x_te, tb["recon"],
            vb["channel_scores"], tb["channel_scores"],
            y_val=y_va, alpha=0.05, eta=0.05,
            center_win=center_win, center_q=0.20,
            val_bounds=meta.get("val_file_boundaries"),
            test_bounds=meta.get("test_file_boundaries"),
        )
        mb = score_sanitized(
            y_te, crc_b["scores_used"], crc_b["stream_gate"], x_te, crc_b["x_san"],
            phys, y_ch, crc_b["ch_scores_used"],
            val_scores=crc_b["val_scores_used"], y_val=y_va,
        )
        if ds_name == "lead1":
            mb["operational"] = eval_lead1_operational_impact(data, crc_b["x_san"])
        ds_res[f"{bname}+OnlineCRC"] = mb
        tou_s = f", TOU={mb['operational']['clean_tou_bill_drift_pct']:.2f}% (${mb['operational']['clean_tou_bill_drift_usd']:.0f}), H1={mb['operational']['forecast_h1_rmse_san_kwh']:.1f}" if ds_name == "lead1" else ""
        print(
            f"  {ds_name} | {bname:18s}: VUS-PR={mb['vus_pr']:.4f}, AUPRC={mb['auprc']:.4f}, "
            f"EvF1={mb['event_f1']:.4f}, CFIR={mb['clean_fir']:.4f}, Top1={mb.get('channel_top1', 0.0):.4f}, "
            f"PIRR={mb['pirr']:.1f}%{tou_s}", flush=True,
        )

    return ds_res


# ==================== WOUND 2: Edge Dispatch Optimization & O(1) vs O(L^2) Scaling ====================

class NominalEdgeStep(nn.Module):
    """Inference-cached O(1) nominal step (g_t=0): zero Python overhead, bit-for-bit identical."""

    def __init__(self, mod) -> None:
        super().__init__()
        b = mod.backbone
        self.joint_in = b.joint_in
        self.peer_mlp = b.peer_mlp
        self.phys_dec = b.phys_dec
        self.joint_rec_head = b.joint_rec_head
        self.temp_h1_head = b.temp_h1_head
        self.ssm0 = b.ssm_layers[0]
        self.ssm1 = b.ssm_layers[1]
        self.memory = mod.memory

        with torch.no_grad():
            self.register_buffer("w_eff", (b.lin_inv_weight * b.off_diag_mask).detach().clone())
            self.register_buffer("lin_bias", b.lin_inv_bias.detach().clone())
            logits = (torch.matmul(b.u_graph, b.v_graph.t()) / math.sqrt(b.d_rank)).masked_fill(
                b.off_diag_mask < 0.5, -1e9
            )
            self.register_buffer("a_phys_nom", torch.softmax(logits, dim=-1).detach().clone())
            self.register_buffer("ce_1", b.chan_emb.squeeze(0).squeeze(0).detach().clone())
            self.register_buffer("a_neg_0", (-torch.exp(self.ssm0.a_log)).view(1, -1).detach().clone())
            self.register_buffer("a_neg_1", (-torch.exp(self.ssm1.a_log)).view(1, -1).detach().clone())
            self.register_buffer("d_skip_0", self.ssm0.d_skip.view(1, -1).detach().clone())
            self.register_buffer("d_skip_1", self.ssm1.d_skip.view(1, -1).detach().clone())
            self.register_buffer("cw_0", self.ssm0.conv.conv.weight.squeeze(1).unsqueeze(0).detach().clone())
            self.register_buffer("cb_0", self.ssm0.conv.conv.bias.unsqueeze(0).detach().clone())
            self.register_buffer("cw_1", self.ssm1.conv.conv.weight.squeeze(1).unsqueeze(0).detach().clone())
            self.register_buffer("cb_1", self.ssm1.conv.conv.bias.unsqueeze(0).detach().clone())

    def _ssm_step(self, layer, x_t, h_prev, conv_buf, a_neg, d_skip, cw, conv_b):
        residual = x_t
        x_norm = layer.norm(x_t)
        u_raw, z_gate = layer.in_proj(x_norm).chunk(2, dim=-1)
        win = torch.cat([conv_buf, u_raw.unsqueeze(-1)], dim=-1)
        u_conv = (win * cw).sum(dim=-1) + conv_b
        new_cbuf = win[:, :, 1:]
        u = F.silu(u_conv)
        dt = F.softplus(layer.dt_proj(u)).clamp(min=1e-4, max=5.0)
        a_bar = torch.exp(dt * a_neg)
        b_t = torch.tanh(layer.b_proj(u))
        c_t = layer.c_proj(u)
        h_t = a_bar * h_prev + dt * b_t * u
        y = c_t * h_t + d_skip * u
        y = y * F.silu(z_gate)
        return residual + layer.out_proj(y), h_t, new_cbuf

    def forward(self, x_t, prev_h, h0, cb0, h1, cb1, qt):
        x_lin = F.linear(x_t, self.w_eff, self.lin_bias)
        ce = self.ce_1.unsqueeze(0).expand(x_t.shape[0], -1, -1)
        phi = self.peer_mlp(torch.cat([x_t.unsqueeze(-1), ce], dim=-1))
        ctx = torch.matmul(self.a_phys_nom, phi)
        x_phys = x_lin + self.phys_dec(torch.cat([ctx, ce], dim=-1)).squeeze(-1)

        h = self.joint_in(x_t)
        h, nh0, ncb0 = self._ssm_step(self.ssm0, h, h0, cb0, self.a_neg_0, self.d_skip_0, self.cw_0, self.cb_0)
        h, nh1, ncb1 = self._ssm_step(self.ssm1, h, h1, cb1, self.a_neg_1, self.d_skip_1, self.cw_1, self.cb_1)
        x_joint_rec = self.joint_rec_head(h)
        x_temp = self.temp_h1_head(prev_h)

        x_int = 0.85 * x_phys + 0.15 * x_joint_rec
        phys_res = (x_t - x_phys).abs()
        mem_o = self.memory(h.unsqueeze(1), x_int.unsqueeze(1), phys_res.unsqueeze(1), query_times=qt)
        return mem_o["x_arb"].squeeze(1), x_phys, x_temp, h, nh0, ncb0, nh1, ncb1


class AttackWCETEdgeStep(NominalEdgeStep):
    """Inference-cached O(1) attack-state WCET step (g_t=1):
    pass-1 + memory consensus + 2nd-pass dynamic column-masked peer physics + masked SSM update.
    """

    def __init__(self, mod) -> None:
        super().__init__(mod)
        b = mod.backbone
        with torch.no_grad():
            logits = (torch.matmul(b.u_graph, b.v_graph.t()) / math.sqrt(b.d_rank)).masked_fill(
                b.off_diag_mask < 0.5, -1e9
            )
            self.register_buffer("logits_nom", logits.detach().clone())
            self.register_buffer("off_diag_mask", b.off_diag_mask.detach().clone())

    def _masked_peer_phys(self, x_t: torch.Tensor, mask_atk: torch.Tensor) -> torch.Tensor:
        x_m = x_t * mask_atk
        x_lin = F.linear(x_m, self.w_eff, self.lin_bias)
        ce = self.ce_1.unsqueeze(0).expand(x_t.shape[0], -1, -1)
        phi = self.peer_mlp(torch.cat([x_m.unsqueeze(-1), ce], dim=-1))
        peer_bad = (mask_atk < 0.5).unsqueeze(1)  # (B, 1, C)
        valid_cnt = (mask_atk.unsqueeze(1) * self.off_diag_mask.unsqueeze(0)).sum(dim=-1, keepdim=True)
        safe_mask = (valid_cnt > 0.5) & peer_bad
        logits = self.logits_nom.unsqueeze(0).masked_fill(safe_mask, -1e9)
        a_phys = torch.softmax(logits, dim=-1)
        ctx = torch.matmul(a_phys, phi)
        return x_lin + self.phys_dec(torch.cat([ctx, ce], dim=-1)).squeeze(-1)

    def forward(self, x_t, mask_atk, prev_h, h0, cb0, h1, cb1, qt):
        # Pass 1 (nominal step + memory consensus)
        x_lin1 = F.linear(x_t, self.w_eff, self.lin_bias)
        ce = self.ce_1.unsqueeze(0).expand(x_t.shape[0], -1, -1)
        phi1 = self.peer_mlp(torch.cat([x_t.unsqueeze(-1), ce], dim=-1))
        x_phys1 = x_lin1 + self.phys_dec(torch.cat([torch.matmul(self.a_phys_nom, phi1), ce], dim=-1)).squeeze(-1)
        h_tmp = self.joint_in(x_t)
        h_tmp, _, _ = self._ssm_step(self.ssm0, h_tmp, h0, cb0, self.a_neg_0, self.d_skip_0, self.cw_0, self.cb_0)
        h_tmp, _, _ = self._ssm_step(self.ssm1, h_tmp, h1, cb1, self.a_neg_1, self.d_skip_1, self.cw_1, self.cb_1)
        x_j1 = self.joint_rec_head(h_tmp)
        mem_o = self.memory(
            h_tmp.unsqueeze(1),
            (0.85 * x_phys1 + 0.15 * x_j1).unsqueeze(1),
            (x_t - x_phys1).abs().unsqueeze(1),
            query_times=qt,
        )

        # Pass 2: dynamic column-masked peer physics + masked SSM state update
        x_phys2 = self._masked_peer_phys(x_t, mask_atk)
        x_rec = 0.5 * mem_o["x_ret"].squeeze(1) + 0.5 * x_phys2
        x_san = x_t * mask_atk + x_rec * (1.0 - mask_atk)
        # Note: x_san * mask_atk == x_t * mask_atk, so masked peer physics equals x_phys2!
        x_in2 = x_san * mask_atk + x_phys2 * (1.0 - mask_atk)
        h_out = self.joint_in(x_in2)
        h_out, nh0, ncb0 = self._ssm_step(self.ssm0, h_out, h0, cb0, self.a_neg_0, self.d_skip_0, self.cw_0, self.cb_0)
        h_out, nh1, ncb1 = self._ssm_step(self.ssm1, h_out, h1, cb1, self.a_neg_1, self.d_skip_1, self.cw_1, self.cb_1)
        return x_san, h_out, nh0, ncb0, nh1, ncb1


def _bench_fn(fn, args, warmup: int = 40, runs: int = 200) -> Dict[str, float]:
    for _ in range(warmup):
        _ = fn(*args)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = fn(*args)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def _measure_peak_ram_kb(fn, args) -> float:
    _ = fn(*args)
    tracemalloc.start()
    _ = fn(*args)
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return float(peak_b / 1024.0)


def run_wound2_edge_scaling(n_channels: int = 86) -> Dict[str, Any]:
    from thop import profile as thop_profile

    print("\n=== [Wound 2] CPU Dispatch Optimization & O(1) vs O(L^2) Horizon Scaling ===", flush=True)
    set_seed(42)
    mod = build_model_v3("AstuteEditMamba_v3", n_channels=n_channels, d_joint=24, n_layers=2).cpu().eval()
    x_fake = np.random.randn(400, n_channels).astype(np.float32)
    mod.backbone.init_linear_invariant(x_fake, ridge_alpha=1.0)
    mod.build_bank_from_windows(make_causal_windows(x_fake, 32), max_entries=256)

    nom_wrap = NominalEdgeStep(mod).cpu().eval()
    wcet_wrap = AttackWCETEdgeStep(mod).cpu().eval()
    x_t = torch.randn(1, n_channels)
    mask_atk = torch.ones(1, n_channels)
    mask_atk[0, :4] = 0.0
    prev_h = torch.zeros(1, 24)
    h0 = torch.zeros(1, 48)
    cb0 = torch.zeros(1, 48, 3)
    h1 = torch.zeros(1, 48)
    cb1 = torch.zeros(1, 48, 3)
    qt = torch.tensor([[1000.0]], dtype=torch.float32)

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            # Verify 0.0 numerical difference vs original uncached step_edge + memory
            out1, ph_orig, _ = mod.backbone.step_edge(x_t)
            x_int_orig = 0.85 * out1["x_phys"] + 0.15 * out1["x_joint_rec"]
            mo_orig = mod.memory(ph_orig.unsqueeze(1), x_int_orig.unsqueeze(1), (x_t - out1["x_phys"]).abs().unsqueeze(1), query_times=qt)
            x_arb_w, x_phys_w, _, ph_w, _, _, _, _ = nom_wrap(x_t, prev_h, h0, cb0, h1, cb1, qt)
            max_diff_nom = float(max(
                (x_phys_w - out1["x_phys"]).abs().max().item(),
                (ph_w - ph_orig).abs().max().item(),
                (x_arb_w - mo_orig["x_arb"].squeeze(1)).abs().max().item(),
            ))

            # Verify WCET equivalence
            _, x_phys2_o = mod.backbone.cross_channel_physical(x_t.unsqueeze(1), keep_mask=mask_atk.unsqueeze(1))
            x_rec_o = 0.5 * mo_orig["x_ret"].squeeze(1) + 0.5 * x_phys2_o.squeeze(1)
            x_san_o = x_t * mask_atk + x_rec_o * (1.0 - mask_atk)
            x_san_w, _, _, _, _, _ = wcet_wrap(x_t, mask_atk, prev_h, h0, cb0, h1, cb1, qt)
            max_diff_wcet = float((x_san_w - x_san_o).abs().max().item())
            print(f"  Equivalence check: max_diff_nom={max_diff_nom:.2e}, max_diff_wcet={max_diff_wcet:.2e}", flush=True)

            # Params & FLOPs for AstuteEdit nominal & WCET step
            params_ast = int(sum(p.numel() for p in mod.parameters()))
            macs_nom, _ = thop_profile(copy.deepcopy(nom_wrap), inputs=(x_t, prev_h, h0, cb0, h1, cb1, qt), verbose=False)
            macs_wcet, _ = thop_profile(copy.deepcopy(wcet_wrap), inputs=(x_t, mask_atk, prev_h, h0, cb0, h1, cb1, qt), verbose=False)
            flops_nom = float(macs_nom * 2.0)
            flops_wcet = float(macs_wcet * 2.0)
            bank_kb = float((mod.memory.bank_keys.numel() + mod.memory.bank_vals.numel() + mod.memory.bank_times.numel()) * 4 / 1024.0)

            nom_args = (x_t, prev_h, h0, cb0, h1, cb1, qt)
            wcet_args = (x_t, mask_atk, prev_h, h0, cb0, h1, cb1, qt)

            nom_jit = torch.jit.freeze(torch.jit.trace(nom_wrap, nom_args, check_trace=False))
            wcet_jit = torch.jit.freeze(torch.jit.trace(wcet_wrap, wcet_args, check_trace=False))

            ast_nom_eager = _bench_fn(nom_wrap, nom_args, warmup=40, runs=250)
            ast_nom_jit = _bench_fn(nom_jit, nom_args, warmup=50, runs=300)
            ast_wcet_eager = _bench_fn(wcet_wrap, wcet_args, warmup=40, runs=250)
            ast_wcet_jit = _bench_fn(wcet_jit, wcet_args, warmup=50, runs=300)
            ram_nom_kb = _measure_peak_ram_kb(nom_jit, nom_args)
            ram_wcet_kb = _measure_peak_ram_kb(wcet_jit, wcet_args)

            print(f"  AstuteEdit Nominal: eager={ast_nom_eager['mean_ms']:.3f}ms, JIT={ast_nom_jit['mean_ms']:.3f}ms (p99={ast_nom_jit['p99_ms']:.3f}ms), FLOPs={flops_nom/1e6:.2f}M", flush=True)
            print(f"  AstuteEdit WCET   : eager={ast_wcet_eager['mean_ms']:.3f}ms, JIT={ast_wcet_jit['mean_ms']:.3f}ms (p99={ast_wcet_jit['p99_ms']:.3f}ms), FLOPs={flops_wcet/1e6:.2f}M", flush=True)

            # Horizon scaling across L in [32, 64, 128, 256, 512]
            horizons = [32, 64, 128, 256, 512]
            b_models = ["SAITS", "AnomalyTransformer", "TranAD", "ModernTCN", "GDN"]
            scaling: Dict[str, Any] = {
                "AstuteEdit_Nominal": {},
                "AstuteEdit_WCET": {},
                **{b: {} for b in b_models},
            }
            l32_table: Dict[str, Any] = {
                "AstuteEdit_Nominal": {
                    "params": params_ast, "flops": flops_nom, "bank_ram_kb": bank_kb, "act_ram_kb": ram_nom_kb,
                    "eager": ast_nom_eager, "jit": ast_nom_jit,
                },
                "AstuteEdit_WCET": {
                    "params": params_ast, "flops": flops_wcet, "bank_ram_kb": bank_kb, "act_ram_kb": ram_wcet_kb,
                    "eager": ast_wcet_eager, "jit": ast_wcet_jit,
                },
            }

            for L in horizons:
                scaling["AstuteEdit_Nominal"][str(L)] = {**ast_nom_jit, "flops": flops_nom, "act_ram_kb": ram_nom_kb, "bank_ram_kb": bank_kb}
                scaling["AstuteEdit_WCET"][str(L)] = {**ast_wcet_jit, "flops": flops_wcet, "act_ram_kb": ram_wcet_kb, "bank_ram_kb": bank_kb}
                xb = torch.randn(1, L, n_channels)
                for bname in b_models:
                    bm = build_baseline(bname, n_channels=n_channels, window_size=L, device="cpu").get_torch_module().cpu().eval()
                    p_cnt = int(sum(p.numel() for p in bm.parameters()))
                    try:
                        macs_b, _ = thop_profile(copy.deepcopy(bm), inputs=(xb,), verbose=False)
                        flops_b = float(macs_b * 2.0)
                    except Exception:
                        flops_b = float("nan")
                    tr_b = torch.jit.freeze(torch.jit.trace(bm, (xb,), check_trace=False))
                    runs_l = 200 if L <= 64 else (100 if L <= 256 else 60)
                    jit_res = _bench_fn(tr_b, (xb,), warmup=25, runs=runs_l)
                    ram_b_kb = _measure_peak_ram_kb(tr_b, (xb,))
                    scaling[bname][str(L)] = {**jit_res, "params": p_cnt, "flops": flops_b, "act_ram_kb": ram_b_kb}
                    if L == 32:
                        eager_res = _bench_fn(bm, (xb,), warmup=25, runs=150)
                        l32_table[bname] = {
                            "params": p_cnt, "flops": flops_b, "bank_ram_kb": 0.0, "act_ram_kb": ram_b_kb,
                            "eager": eager_res, "jit": jit_res,
                        }
                    print(f"  [L={L:3d}] {bname:18s}: JIT={jit_res['mean_ms']:.3f}ms (p99={jit_res['p99_ms']:.3f}ms), FLOPs={flops_b/1e6:.2f}M", flush=True)

            cpu_model = subprocess.getoutput("lscpu | grep 'Model name' | head -n 1").split(":")[-1].strip()
            return {
                "cpu_model": cpu_model or platform.processor(),
                "n_channels": n_channels,
                "threads": 1,
                "runtime": "torch.inference_mode + torch.jit.trace + torch.jit.freeze (identical across all models)",
                "equivalence_check": {"max_diff_nom": max_diff_nom, "max_diff_wcet": max_diff_wcet},
                "l32_profile": l32_table,
                "horizon_scaling": scaling,
            }
    finally:
        torch.set_num_threads(prev_threads)


# ==================== WOUND 3: HAI-22 -> HAI-23 Zero-Label Closed-Form Commissioning ====================

def run_wound3_commissioning(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Wound 3] HAI-22->23 Zero-Label Closed-Form Commissioning ===", flush=True)
    d22 = load_dataset("hai22_to_23", mode="full", scaler_type="robust")
    x_tr, x_va, y_va = d22["X_train"], d22["X_val"], d22["y_val"]
    x_te, y_te = d22["X_test"], d22["y_test"]

    # Official hai-test2 stream starts at index 54000; first attack in hai-test2 is at offset 5225!
    t2_start = 54000
    comm_len = 5000
    x_comm_raw = x_te[t2_start : t2_start + comm_len]
    y_comm = y_te[t2_start : t2_start + comm_len]
    x_rem_raw = x_te[t2_start + comm_len :]
    y_rem = y_te[t2_start + comm_len :]
    assert int(np.sum(y_comm)) == 0, f"Leakage in commissioning window: {np.sum(y_comm)}"

    # Zero-label target-year channel alignment (shared symmetrically across ALL models!)
    t_align0 = time.perf_counter()
    med_c = np.median(x_comm_raw, axis=0)
    iqr_c = np.percentile(x_comm_raw, 75, axis=0) - np.percentile(x_comm_raw, 25, axis=0)
    std_c = np.std(x_comm_raw, axis=0)
    sc_c = np.where(iqr_c > 0.1, iqr_c, np.where(std_c > 0.1, std_c, 1.0))
    sc_c = np.clip(sc_c, 0.25, 4.0)
    x_comm = ((x_comm_raw - med_c) / sc_c).astype(np.float32)
    x_rem = ((x_rem_raw - med_c) / sc_c).astype(np.float32)
    t_scaler_s = time.perf_counter() - t_align0

    phys_target = PhysicsInvariantChecker(ridge_alpha=1.0, pca_var=0.95).fit(x_comm)

    # 1. AstuteEditMamba_v3: trained on HAI-22.04, zero-shot vs closed-form commissioning
    m22_tr = train_model_v3(
        "AstuteEditMamba_v3", x_tr, x_va, y_va, d22["meta"],
        d_joint=24, window_len=32, train_stride=8, epochs=8, batch_size=256, lr=1e-3, device=device, seed=42,
    )
    m22_zs = m22_tr["model"]
    v22_wins = make_causal_windows(x_va, 32)
    v22_o = m22_zs.predict_windows(v22_wins, batch_size=256, causal_center_win=512)
    san_zs = m22_zs.sanitize_stream(
        x_rem_raw, val_scores=v22_o["stream_scores"], alpha=0.05, eta=0.05,
        use_anchor_mask=True, update_crc=True, window_len=32, batch_size=256,
        val_phys_res=v22_o["phys_scores"], causal_center_win=512,
    )
    m_zs = score_sanitized(y_rem, san_zs["stream_scores"], san_zs["gates"], x_rem_raw, san_zs["x_sanitized"], phys_target)

    # Closed-form zero-backprop commissioning (on CPU for exact edge commissioning wall-clock timing!)
    m22_cf = copy.deepcopy(m22_zs).cpu().eval()
    t_comm0 = time.perf_counter()
    m22_cf.backbone.init_linear_invariant(x_comm, ridge_alpha=1.0)
    t_ridge_s = time.perf_counter() - t_comm0
    cwins = make_causal_windows(x_comm, 32)
    m22_cf.build_bank_from_windows(cwins, max_entries=256)
    m22_cf.fit_channel_calibration(cwins, batch_size=256)
    co = m22_cf.predict_windows(cwins, batch_size=256, causal_center_win=512)
    t_total_comm_s = (time.perf_counter() - t_comm0) + t_scaler_s

    m22_cf = m22_cf.to(device)
    san_cf = m22_cf.sanitize_stream(
        x_rem, val_scores=co["stream_scores"], val_phys_res=co["phys_scores"],
        alpha=0.05, eta=0.05, use_anchor_mask=True, update_crc=True,
        window_len=32, batch_size=256, causal_center_win=512,
    )
    m_cf = score_sanitized(y_rem, san_cf["stream_scores"], san_cf["gates"], x_rem, san_cf["x_sanitized"], phys_target)
    print(
        f"  AstuteEdit_ZeroShot      : VUS-PR={m_zs['vus_pr']:.4f}, AUROC={m_zs['auroc']:.4f}, AUPRC={m_zs['auprc']:.4f}, EvF1={m_zs['event_f1']:.4f}, EvRec={m_zs['event_recall']:.4f}, CFIR={m_zs['clean_fir']:.4f}, PIRR={m_zs['pirr']:.1f}%",
        flush=True,
    )
    print(
        f"  AstuteEdit_ClosedFormComm: VUS-PR={m_cf['vus_pr']:.4f}, AUROC={m_cf['auroc']:.4f}, AUPRC={m_cf['auprc']:.4f}, EvF1={m_cf['event_f1']:.4f}, EvRec={m_cf['event_recall']:.4f}, CFIR={m_cf['clean_fir']:.4f}, PIRR={m_cf['pirr']:.1f}% (scaler+ridge={t_scaler_s+t_ridge_s:.3f}s, total_cpu={t_total_comm_s:.3f}s)",
        flush=True,
    )

    models_res: Dict[str, Any] = {
        "AstuteEdit_ZeroShot": m_zs,
        "AstuteEdit_ClosedFormComm": m_cf,
    }

    # Baselines with IDENTICAL target-year scaler refresh + causal_center_win=512 + OnlineCRC(0.05, 0.05)
    for bname in BASE_LIST:
        set_seed(42)
        kw: Dict[str, Any] = {"window_size": 32, "seed": 42, "train_stride": 8}
        if bname != "RobustZ_SubPCA":
            kw.update({"epochs": 8, "batch_size": 256, "device": str(device)})
        bm = build_baseline(bname, n_channels=x_tr.shape[1], **kw)
        bm.fit(x_tr, x_val=x_va, y_val=y_va)
        cb = bm.predict(x_comm)
        tb = bm.predict(x_rem)
        crc_b = run_baseline_with_online_crc(
            cb["scores"], tb["scores"], x_rem, tb["recon"],
            cb["channel_scores"], tb["channel_scores"],
            y_val=None, alpha=0.05, eta=0.05, center_win=512, center_q=0.20,
        )
        mb = score_sanitized(y_rem, crc_b["scores_used"], crc_b["stream_gate"], x_rem, crc_b["x_san"], phys_target)
        models_res[f"{bname}+ScalerRefresh+CRC"] = mb
        print(
            f"  {bname:18s}+Ref+CRC: VUS-PR={mb['vus_pr']:.4f}, AUROC={mb['auroc']:.4f}, AUPRC={mb['auprc']:.4f}, "
            f"EvF1={mb['event_f1']:.4f}, EvRec={mb['event_recall']:.4f}, CFIR={mb['clean_fir']:.4f}, PIRR={mb['pirr']:.1f}%",
            flush=True,
        )

    return {
        "commissioning_window": f"hai-test2[0:{comm_len}] (83.3 min)",
        "prefix_ticks": comm_len,
        "prefix_pos_count": int(np.sum(y_comm)),
        "eval_ticks": int(len(y_rem)),
        "eval_pos_count": int(np.sum(y_rem)),
        "cpu_comm_scaler_plus_ridge_sec": float(t_scaler_s + t_ridge_s),
        "cpu_comm_total_sec": float(t_total_comm_s),
        "models": models_res,
    }


# ==================== WOUND 4: Delayed-Detection SSM ISS Purge (HAI-23.05 Ep. A206) ====================

def run_wound4_iss_purge(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Wound 4] Delayed-Detection SSM ISS State-Error Purge (HAI-23.05 Ep. A206) ===", flush=True)
    dhai = load_dataset("hai23", mode="full", scaler_type="robust")
    rhai = train_model_v3(
        "AstuteEditMamba_v3", dhai["X_train"], dhai["X_val"], dhai["y_val"], dhai["meta"],
        d_joint=24, window_len=32, train_stride=6, epochs=10, batch_size=256, lr=1e-3, device=device, seed=42,
    )
    mhai = rhai["model"].eval()
    vw_h = make_causal_windows(dhai["X_val"], 32)
    vo_h = mhai.predict_windows(vw_h, batch_size=256)
    c_vsh = vo_h["stream_scores"][dhai["y_val"] == 0]
    c_vph = vo_h["phys_scores"][dhai["y_val"] == 0]

    lo_ctx, lo_plot, hi_plot = 30600, 30870, 31247
    x_seg = dhai["X_test"][lo_ctx:hi_plot].copy()
    y_seg = dhai["y_test"][lo_ctx:hi_plot].copy()
    ych_seg = dhai["y_channel_test"][lo_ctx:hi_plot].copy()
    off = lo_plot - lo_ctx

    san = mhai.sanitize_stream(
        x_seg, val_scores=c_vsh, val_phys_res=c_vph, alpha=0.05, eta=0.10,
        use_anchor_mask=True, update_crc=True, window_len=32, batch_size=256,
    )

    # Clean counterfactual reference x_star: on attack ticks, restore ONLY the 3 official A206 target channels
    # using strictly peer-clean Branch-B physical prediction (zero target channel input).
    x_star = x_seg.copy()
    with torch.no_grad():
        for t in range(len(x_seg)):
            if y_seg[t] > 0 and np.any(ych_seg[t] > 0):
                xt = torch.from_numpy(x_seg[t : t + 1]).to(device).unsqueeze(1)
                km_gt = torch.from_numpy((1.0 - ych_seg[t : t + 1]).astype(np.float32)).to(device).unsqueeze(1)
                _, xp_gt = mhai.backbone.cross_channel_physical(xt, keep_mask=km_gt)
                cols = ych_seg[t] > 0
                x_star[t, cols] = xp_gt.squeeze(1).squeeze(0).cpu().numpy()[cols]

    # Causal top-3 channel mask when EDIT gate fires (100% causal, zero GT labels)
    m_causal_top3 = np.ones_like(x_seg, dtype=np.float32)
    for t in range(len(x_seg)):
        if san["gates"][t] == 1:
            top3 = np.argsort(-san["channel_scores"][t])[:3]
            m_causal_top3[t, top3] = 0.0

    # Gated target mask (masks the 3 compromised channels once EDIT gate fires after tau_det)
    m_gated_tgt = (1.0 - (san["gates"][:, None] * (ych_seg > 0).astype(np.float32))).astype(np.float32)
    m_full_gate = (1.0 - san["channel_gates"]).astype(np.float32)

    def _trace(x_arr: np.ndarray, keep_mask_arr: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ssm_states, joint_states, abars = [], [], []
        st = None
        with torch.no_grad():
            for t in range(len(x_arr)):
                xt = torch.from_numpy(x_arr[t : t + 1].astype(np.float32)).to(device)
                if keep_mask_arr is not None:
                    km = torch.from_numpy(keep_mask_arr[t : t + 1].astype(np.float32)).to(device)
                    _, xp = mhai.backbone.cross_channel_physical(xt.unsqueeze(1), keep_mask=km.unsqueeze(1))
                    x_in = xt * km + xp.squeeze(1) * (1.0 - km)
                else:
                    x_in = xt
                h = mhai.backbone.joint_in(x_in)
                if st is None:
                    st = [None] * len(mhai.backbone.ssm_layers)
                nst = []
                max_a = 0.0
                for layer, s in zip(mhai.backbone.ssm_layers, st):
                    x_norm = layer.norm(h)
                    u_raw, _ = layer.in_proj(x_norm).chunk(2, dim=-1)
                    u_conv, _ = layer.conv.step(u_raw, None if s is None else s[1])
                    u = F.silu(u_conv)
                    dt = F.softplus(layer.dt_proj(u)).clamp(min=1e-4, max=5.0)
                    ab = torch.exp(dt * (-torch.exp(layer.a_log).view(1, -1)))
                    max_a = max(max_a, float(ab.max().item()))
                    h, ns = layer.step(h, state=s)
                    nst.append(ns)
                st = nst
                s_cat = torch.cat([s[0] for s in st], dim=-1)
                ssm_states.append(s_cat.squeeze(0).cpu().numpy())
                joint_states.append(h.squeeze(0).cpu().numpy())
                abars.append(max_a)
        return np.stack(ssm_states), np.stack(joint_states), np.array(abars, dtype=np.float64)

    s_star, j_star, _ = _trace(x_star, None)
    s_unmk, j_unmk, ab_u = _trace(x_seg, None)
    s_top3, j_top3, ab_t3 = _trace(x_seg, m_causal_top3)
    s_gtgt, j_gtgt, ab_gt = _trace(x_seg, m_gated_tgt)
    s_full, j_full, ab_fl = _trace(x_seg, m_full_gate)

    sl = slice(off, None)
    e_unmk = np.linalg.norm(s_unmk[sl] - s_star[sl], axis=1)
    e_top3 = np.linalg.norm(s_top3[sl] - s_star[sl], axis=1)
    e_gtgt = np.linalg.norm(s_gtgt[sl] - s_star[sl], axis=1)
    e_full = np.linalg.norm(s_full[sl] - s_star[sl], axis=1)

    j_unmk_e = np.linalg.norm(j_unmk[sl] - j_star[sl], axis=1)
    j_top3_e = np.linalg.norm(j_top3[sl] - j_star[sl], axis=1)
    j_gtgt_e = np.linalg.norm(j_gtgt[sl] - j_star[sl], axis=1)

    y_plot = y_seg[sl]
    g_plot = san["gates"][sl]
    atk_idx = np.flatnonzero(y_plot > 0)
    t0_l, t1_l = int(atk_idx[0]), int(atk_idx[-1])
    sustained = np.flatnonzero((g_plot[t0_l : t1_l + 1] == 1))
    # Sustained engagement = first index where >=3 of next 5 ticks are EDIT
    tau_det_sust = int(sustained[0]) if sustained.size > 0 else 0
    for cand in range(t0_l, t1_l - 4):
        if int(np.sum(g_plot[cand : cand + 5])) >= 4:
            tau_det_sust = int(cand - t0_l)
            break

    ab_plot = ab_gt[sl]
    print(
        f"  Ep A206 (len={t1_l-t0_l+1}, tau_det_sust={tau_det_sust}): "
        f"unmasked mid_mean={e_unmk[t0_l+40:t1_l].mean():.4f} (peak={e_unmk[t0_l:t1_l+1].max():.4f}), "
        f"masked_tgt mid_mean={e_gtgt[t0_l+40:t1_l].mean():.4f} (post+20={e_gtgt[t1_l+20]:.5f}), "
        f"masked_top3 mid_mean={e_top3[t0_l+40:t1_l].mean():.4f}, rho_hat_max={ab_plot.max():.4f}",
        flush=True,
    )

    return {
        "episode_id": "A206",
        "step_idx": np.arange(lo_plot, hi_plot).tolist(),
        "t0_local": t0_l,
        "t1_local": t1_l,
        "tau_det_first": int(sustained[0]) if sustained.size > 0 else 0,
        "tau_det_sustained": tau_det_sust,
        "d_conv": 4,
        "t_eng_local": int(t0_l + tau_det_sust + 3),
        "rho_hat_max": float(ab_plot.max()),
        "rho_hat_mean": float(ab_plot.mean()),
        "y_test": y_plot.tolist(),
        "gate_keep_edit": g_plot.tolist(),
        "a_bar_max_t": ab_plot.tolist(),
        "err_ssm_unmasked": e_unmk.tolist(),
        "err_ssm_masked_causal_top3": e_top3.tolist(),
        "err_ssm_masked_detected_tgt": e_gtgt.tolist(),
        "err_ssm_masked_full_gate": e_full.tolist(),
        "err_joint_unmasked": j_unmk_e.tolist(),
        "err_joint_masked_causal_top3": j_top3_e.tolist(),
        "err_joint_masked_detected_tgt": j_gtgt_e.tolist(),
    }


def _part_path(part: str) -> Path:
    p = REPO_ROOT / "results_q1" / "v4_parts" / f"{part}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def merge_parts() -> Dict[str, Any]:
    parts_dir = REPO_ROOT / "results_q1" / "v4_parts"
    w1_lead1 = json.loads((parts_dir / "w1_lead1.json").read_text(encoding="utf-8"))
    w1_batadal = json.loads((parts_dir / "w1_batadal.json").read_text(encoding="utf-8"))
    w1_hai23 = json.loads((parts_dir / "w1_hai23.json").read_text(encoding="utf-8"))
    w2 = json.loads((parts_dir / "w2.json").read_text(encoding="utf-8"))
    w3 = json.loads((parts_dir / "w3.json").read_text(encoding="utf-8"))
    w4 = json.loads((parts_dir / "w4.json").read_text(encoding="utf-8"))

    out = {
        "lead1_centering_ground_truth": {
            "source_files": ["scripts/run_pilots_v3.py", "scripts/run_baselines.py", "scripts/run_rebuttal_rigor.py", "src/models/models_v3.py"],
            "explanation": (
                "All models in MASTER_Q1_RESULTS.json received identical X_train/X_val/X_test from load_dataset('lead1', mode='full', scaler_type='robust'). "
                "However, run_pilots_v3.py (line 585, 611) passed causal_center_win=336, causal_center_q=0.20 to predict_windows() and sanitize_stream() "
                "which subtracts causal_rolling_baseline(win=336, q=0.20) from per-channel scores ch_sc and phys_sc, whereas run_baselines.py did not apply "
                "causal_rolling_baseline nor Online CRC, and run_rebuttal_rigor.py disabled causal_center_win=0 (yielding CFIR=0.2492). "
                "In v4_rigor.json, ALL 6 baselines and AstuteEditMamba_v3 receive 100% identical causal_rolling_baseline(win=336, q=0.20) AND ConformalKeepEditGate(alpha=0.05, eta=0.05)."
            ),
        },
        "wound1_fair_online_crc": {
            "lead1": w1_lead1,
            "batadal": w1_batadal,
            "hai23": w1_hai23,
        },
        "wound2_edge_scaling": w2,
        "wound3_hai22_to_23_commissioning": w3,
        "wound4_iss_purge_a206": w4,
    }
    save_p = REPO_ROOT / "results_q1" / "v4_rigor.json"
    save_p.parent.mkdir(parents=True, exist_ok=True)
    save_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSAVED MERGED V4 RIGOR RESULTS -> {save_p}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        type=str,
        default="all",
        choices=["all", "w1_lead1", "w1_batadal", "w1_hai23", "w2", "w3", "w4", "merge"],
    )
    parser.add_argument("--gpus", type=str, default="4,2,0,1", help="Comma-separated GPU IDs for parallel all mode")
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.part == "w1_lead1":
        res = run_wound1_dataset("lead1", device)
        _part_path("w1_lead1").write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.part == "w1_batadal":
        res = run_wound1_dataset("batadal", device)
        _part_path("w1_batadal").write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.part == "w1_hai23":
        res = run_wound1_dataset("hai23", device)
        _part_path("w1_hai23").write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.part == "w2":
        res = run_wound2_edge_scaling(n_channels=86)
        _part_path("w2").write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.part == "w3":
        res = run_wound3_commissioning(device)
        _part_path("w3").write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.part == "w4":
        res = run_wound4_iss_purge(device)
        _part_path("w4").write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.part == "merge":
        merge_parts()
    elif args.part == "all":
        gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
        while len(gpu_ids) < 4:
            gpu_ids.append(gpu_ids[-1])
        py = sys.executable
        script = str(Path(__file__).resolve())
        log_dir = REPO_ROOT / "results_q1" / "v4_parts"
        log_dir.mkdir(parents=True, exist_ok=True)

        # Wave 1: 4 parallel workers across GPUs (w1_hai23, w1_lead1, w3, w2+w4)
        cmds = [
            (["bash", "-c", f"CUDA_VISIBLE_DEVICES={gpu_ids[0]} {py} -u {script} --part w1_hai23"], log_dir / "w1_hai23.log"),
            (["bash", "-c", f"CUDA_VISIBLE_DEVICES={gpu_ids[1]} {py} -u {script} --part w1_lead1 && CUDA_VISIBLE_DEVICES={gpu_ids[1]} {py} -u {script} --part w1_batadal"], log_dir / "w1_lead1_bat.log"),
            (["bash", "-c", f"CUDA_VISIBLE_DEVICES={gpu_ids[2]} {py} -u {script} --part w3"], log_dir / "w3.log"),
            (["bash", "-c", f"CUDA_VISIBLE_DEVICES={gpu_ids[3]} {py} -u {script} --part w2 && CUDA_VISIBLE_DEVICES={gpu_ids[3]} {py} -u {script} --part w4"], log_dir / "w2_w4.log"),
        ]
        procs = []
        for cmd, lp in cmds:
            f = open(lp, "w", encoding="utf-8")
            procs.append((subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT), f, lp))
        for p, f, lp in procs:
            rc = p.wait()
            f.close()
            if rc != 0:
                raise RuntimeError(f"Worker failed (rc={rc}); check log {lp}")
        merge_parts()


if __name__ == "__main__":
    main()
