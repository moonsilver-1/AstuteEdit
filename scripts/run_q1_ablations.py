"""Q1 Symmetric 7-Variant Component Ablation across all 4 real datasets.

Variants (all evaluated on unified Detection, Recovery, Non-Interference, Localization):
  1. Full_AstuteEdit       (full AstuteEditMambaV3, 0% poison)
  2. wo_PeerPhysics        (Branch B removed: pure Causal SSM + Episodic Memory)
  3. wo_CausalSSM          (Branch A removed: pure Peer Physics + Episodic Memory)
  4. wo_EpisodicMemory     (ConformalLevMambaV3: Branch A + Branch B + CRC)
  5. wo_AstuteConsensus_0p (Softmax aggregation replacing trimmed consensus, 0% poison)
  6. wo_AstuteConsensus_40p(Softmax aggregation replacing trimmed consensus, 40% poison)
  7. Full_AstuteEdit_40p   (Trimmed consensus under 40% memory poisoning)
  8. wo_OnlineCRC          (Static validation quantile threshold, update_crc=False)
  9. wo_KeepAnchorMask     (Disable causal KEEP-anchor state masking, use_anchor_mask=False)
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
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_pilots_v3 import (
    eval_counterfactual_v3,
    eval_single_model,
    make_strided_windows,
    set_seed,
    train_model_v3,
)
from src.data import load_dataset
from src.metrics import PhysicsInvariantChecker
from src.models import AstuteEditMambaV3, ConformalLevMambaV3, make_causal_windows
from src.models.models_v3 import _sample_span_keep_mask


class AstuteNoPeerPhysicsV3(AstuteEditMambaV3):
    """Ablation: Branch B (Zero-Self Peer Physics) completely removed."""

    def __init__(self, n_channels: int, d_joint: int = 24, n_layers: int = 2) -> None:
        super().__init__(n_channels=n_channels, d_joint=d_joint, n_layers=n_layers)
        self.disable_peer_edit_proj = True

    def _view_weights(self) -> Dict[str, float]:
        return {"joint": 0.45, "temp_mh": 0.30, "rag": 0.25}

    def compute_loss(self, x_clean: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        noise = torch.randn_like(x_clean) * 0.15
        drop = (torch.rand_like(x_clean) > 0.15).float()
        out_full = self.backbone(x_clean, corrupt_joint_in=(x_clean + noise) * drop)

        with torch.no_grad():
            self.memory.populate_bank(self.memory.make_key(out_full["h_prev"][:, -1, :]), x_clean[:, -1, :])

        l_joint = F.mse_loss(out_full["x_joint_rec"], x_clean)
        l_temp = F.smooth_l1_loss(out_full["x_temp"], x_clean, beta=0.5)
        mh_lag = min(self.backbone.mh_lag, x_clean.shape[1])
        l_mh = F.smooth_l1_loss(out_full["x_temp_mh"][:, mh_lag:], x_clean[:, mh_lag:], beta=0.5)

        keep_mask = _sample_span_keep_mask(x_clean.shape, x_clean.device)
        out_masked = self.backbone(x_clean, keep_mask=keep_mask)
        s = slice(-4, None)
        x_sub = x_clean[:, s, :]
        # No peer physics: intermediate reconstruction uses temporal/joint branches only
        x_int_sub = 0.65 * out_masked["x_joint_rec"][:, s, :] + 0.35 * out_masked["x_temp"][:, s, :]
        temp_res = (x_sub - x_int_sub).abs()
        mem_out = self.memory(out_masked["h_prev"][:, s, :], x_int_sub, temp_res)

        l_arb = F.smooth_l1_loss(mem_out["x_arb"], x_sub, beta=0.5)
        l_ret = F.smooth_l1_loss(mem_out["x_ret"], x_sub, beta=0.5)
        loss = l_joint + 0.5 * l_temp + 0.5 * l_mh + l_arb + l_ret
        return loss, {"loss": float(loss.item())}

    def _raw_view_outputs(
        self,
        x: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
        query_times: Optional[torch.Tensor] = None,
        last_step_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        out = self.backbone(x, keep_mask=keep_mask, last_step_only=last_step_only)
        x_ref = x[:, -1:, :] if last_step_only else x
        x_int = 0.65 * out["x_joint_rec"] + 0.35 * out["x_temp"]
        temp_res = (x_ref - x_int).abs()
        mem_out = self.memory(out["h_prev"], x_int, temp_res, query_times=query_times)
        err_rag = (x_ref - mem_out["x_ret"]).abs() / (mem_out["donor_mad"] + 0.25)
        assoc_mult = 1.0 + torch.softmax(-out["assoc_kl"] * 25.0, dim=-1)[:, -1:]
        return {
            "err_joint": (x_ref - out["x_joint_rec"]).abs(),
            "err_phys": temp_res,  # proxy for CRC clean check when peer physics removed
            "err_temp_mh": (x_ref - out["x_temp_mh"]).abs(),
            "err_rag": err_rag,
            "x_rec": mem_out["x_arb"],
            "x_temp": out["x_temp"],
            "assoc_mult": assoc_mult,
        }

    @torch.no_grad()
    def sanitize_stream(self, *args, **kwargs) -> Dict[str, np.ndarray]:
        # Run parent sanitize_stream, but temporarily bypass cross_channel_physical edit refinement
        orig_cc = self.backbone.cross_channel_physical
        def _no_phys(x_curr, keep_mask=None, x_fill=None):
            z = torch.zeros_like(x_curr)
            out_x = x_fill if x_fill is not None else x_curr
            return torch.zeros((x_curr.shape[0], x_curr.shape[1], x_curr.shape[2], self.backbone.d_rank), device=x_curr.device), out_x
        self.backbone.cross_channel_physical = _no_phys
        try:
            return super().sanitize_stream(*args, **kwargs)
        finally:
            self.backbone.cross_channel_physical = orig_cc


class AstuteNoCausalSSMV3(AstuteEditMambaV3):
    """Ablation: Branch A (Causal SSM + Local-Prior Assoc + Multi-Horizon) removed."""

    def __init__(self, n_channels: int, d_joint: int = 24, n_layers: int = 2) -> None:
        super().__init__(n_channels=n_channels, d_joint=d_joint, n_layers=n_layers)
        self.inst_key_proj = nn.Sequential(
            nn.Linear(n_channels, d_joint),
            nn.LayerNorm(d_joint),
            nn.SiLU(),
        )

    def _view_weights(self) -> Dict[str, float]:
        return {"phys": 0.75, "rag": 0.25}

    def _inst_forward(
        self, x: torch.Tensor, keep_mask: Optional[torch.Tensor] = None, last_step_only: bool = False
    ) -> Dict[str, torch.Tensor]:
        x_sub = x[:, -1:, :] if last_step_only else x
        km_sub = None if (keep_mask is None or not last_step_only) else keep_mask[:, -1:, :]
        km_full = keep_mask if not last_step_only else km_sub
        x_in = x_sub if km_full is None else (x_sub * km_full)
        h_inst = self.inst_key_proj(x_in)
        _, x_phys = self.backbone.cross_channel_physical(x_sub, keep_mask=km_full, x_fill=None)
        return {"h_inst": h_inst, "x_phys": x_phys}

    def compute_loss(self, x_clean: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        out_full = self._inst_forward(x_clean)
        with torch.no_grad():
            self.memory.populate_bank(self.memory.make_key(out_full["h_inst"][:, -1, :]), x_clean[:, -1, :])

        l_phys = F.mse_loss(out_full["x_phys"], x_clean) + F.smooth_l1_loss(out_full["x_phys"], x_clean, beta=0.25)

        keep_mask = _sample_span_keep_mask(x_clean.shape, x_clean.device)
        out_m = self._inst_forward(x_clean, keep_mask=keep_mask)
        s = slice(-4, None)
        x_sub = x_clean[:, s, :]
        x_phys_sub = out_m["x_phys"][:, s, :]
        res_phys = (x_sub - x_phys_sub).abs()
        mem_out = self.memory(out_m["h_inst"][:, s, :], x_phys_sub, res_phys)
        l_arb = F.smooth_l1_loss(mem_out["x_arb"], x_sub, beta=0.5)
        l_ret = F.smooth_l1_loss(mem_out["x_ret"], x_sub, beta=0.5)

        w_eff = self.backbone.lin_inv_weight * self.backbone.off_diag_mask
        b = self.backbone.lin_inv_bias
        l_inv = F.smooth_l1_loss(F.linear(mem_out["x_arb"], w_eff, b), F.linear(x_sub, w_eff, b).detach(), beta=0.5)
        loss = 2.0 * l_phys + l_arb + l_ret + 0.5 * l_inv
        return loss, {"loss": float(loss.item())}

    @torch.no_grad()
    def build_bank_from_windows(self, x_train_windows: torch.Tensor, max_entries: int = 512) -> int:
        self.eval()
        self.memory.reset_bank()
        device = next(self.parameters()).device
        n = x_train_windows.shape[0]
        if n == 0:
            return 0
        stride = max(1, n // max_entries)
        idx = torch.arange(0, n, stride)[:max_entries]
        sel = x_train_windows[idx].to(device)
        keys_l, vals_l, times_l = [], [], []
        for i in range(0, sel.shape[0], 128):
            xb = sel[i : i + 128]
            out = self._inst_forward(xb, last_step_only=True)
            keys_l.append(self.memory.make_key(out["h_inst"][:, -1, :]))
            vals_l.append(xb[:, -1, :])
            times_l.append(idx[i : i + 128].to(device=device, dtype=torch.float32))
        self.memory.populate_bank(torch.cat(keys_l), torch.cat(vals_l), torch.cat(times_l))
        return int(self.memory.bank_valid.sum().item())

    def _raw_view_outputs(
        self,
        x: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
        query_times: Optional[torch.Tensor] = None,
        last_step_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        out = self._inst_forward(x, keep_mask=keep_mask, last_step_only=last_step_only)
        x_ref = x[:, -1:, :] if last_step_only else x
        res_phys = (x_ref - out["x_phys"]).abs()
        mem_out = self.memory(out["h_inst"], out["x_phys"], res_phys, query_times=query_times)
        err_rag = (x_ref - mem_out["x_ret"]).abs() / (mem_out["donor_mad"] + 0.25)
        return {
            "err_phys": res_phys,
            "err_rag": err_rag,
            "x_rec": mem_out["x_arb"],
            "x_temp": out["x_phys"],
        }


def train_custom_model(
    model: nn.Module,
    name: str,
    x_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    meta: Dict[str, Any],
    window_len: int,
    train_stride: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    model = model.to(device)
    model.backbone.init_linear_invariant(x_train, ridge_alpha=1.0)
    tr_bounds = meta.get("train_file_boundaries")
    train_wins = make_strided_windows(x_train, window_len=window_len, stride=train_stride, file_boundaries=tr_bounds)
    val_bounds = meta.get("val_file_boundaries")
    val_all_wins = make_causal_windows(x_val, window_len=window_len, file_boundaries=val_bounds)
    val_eval_mask = meta.get("val_eval_mask")
    clean_mask = np.asarray(y_val).reshape(-1) == 0
    if val_eval_mask is not None:
        clean_mask = clean_mask & np.asarray(val_eval_mask, dtype=bool).reshape(-1)
    val_clean_wins = val_all_wins[clean_mask]
    if val_clean_wins.shape[0] < 32:
        val_clean_wins = val_all_wins

    from torch.utils.data import DataLoader, TensorDataset
    train_loader = DataLoader(TensorDataset(train_wins), batch_size=batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_steps = 0
        for (xb,) in train_loader:
            xb = xb.to(device)
            opt.zero_grad()
            loss, _ = model.compute_loss(xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            n_steps += 1
        sched.step()
        model.eval()
        vlosses = []
        with torch.no_grad():
            step_v = max(1, val_clean_wins.shape[0] // 2048)
            vb_sub = val_clean_wins[::step_v][:2048]
            for i in range(0, vb_sub.shape[0], batch_size):
                vb = vb_sub[i : i + batch_size].to(device)
                l, _ = model.compute_loss(vb)
                vlosses.append(float(l.item()))
        mv = float(np.mean(vlosses)) if vlosses else tr_loss / max(1, n_steps)
        if mv < best_val:
            best_val = mv
            best_state = copy.deepcopy(model.state_dict())
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [{name}] ep {ep:02d}/{epochs} loss={tr_loss/max(1,n_steps):.4f} val={mv:.4f}", flush=True)
    train_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    if hasattr(model, "build_bank_from_windows"):
        model.build_bank_from_windows(train_wins, max_entries=256)
    model.fit_channel_calibration(val_all_wins, y_cal=y_val, eval_mask=val_eval_mask, batch_size=256)
    return {"model": model, "train_sec": train_sec, "train_wins": train_wins, "val_all_wins": val_all_wins}


def run_ablation_dataset(dataset_name: str, seed: int = 42, out_dir: Path = Path("results/q1")) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d_joint, window_len, batch_size, lr = 24, 32, 128, 1e-3
    train_stride = 4 if dataset_name == "hai23" else 1
    epochs = 12 if dataset_name == "hai23" else 15
    center_win = {"lead1": 336, "skab": 192}.get(dataset_name, 0)

    print(f"\n=== SYMMETRIC Q1 ABLATION: {dataset_name} (full, seed={seed}) on {device} ===", flush=True)
    data = load_dataset(dataset_name, mode="full", scaler_type="robust")
    x_train, x_val, y_val = data["X_train"], data["X_val"], data["y_val"]
    meta = data.get("meta", {})
    n_ch = x_train.shape[1]
    physics_checker = PhysicsInvariantChecker(ridge_alpha=1.0, pca_var=0.95).fit(x_train)

    results: Dict[str, Any] = {
        "dataset": dataset_name,
        "mode": "full",
        "seed": seed,
        "variants": {},
    }

    def _record(vname: str, m_obj: nn.Module, vw: torch.Tensor, use_anchor: bool = True, update_crc: bool = True, pre_val: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Any]:
        met, _ = eval_single_model(
            vname, m_obj, data, vw, physics_checker, window_len=window_len,
            alpha=0.05, use_anchor_mask=use_anchor, update_crc=update_crc,
            precomputed_val_out=pre_val, causal_ema_alpha=0.0, causal_center_win=center_win,
        )
        if dataset_name in ("hai23", "batadal", "lead1"):
            cf = eval_counterfactual_v3(m_obj, data)
            met["cf_masked_mae_norm"] = cf["norm"]["masked_mae"]
            met["cf_ramp_rmse_norm"] = cf["norm"]["ramp_rmse"]
            met["cf_peak_error_norm"] = cf["norm"]["peak_error"]
            if "phys" in cf:
                met["cf_masked_mae_phys"] = cf["phys"]["masked_mae"]
        results["variants"][vname] = met
        print(
            f"  >> {vname:26s}: VUS-PR={met['vus_pr']:.4f} AUPRC={met['auprc']:.4f} "
            f"AUROC={met['auroc']:.4f} PIRR={met['phys_ridge_atk_red_pct']:.2f}% "
            f"CRC-PIRR={met['crc_ridge_atk_red_pct']:.2f}% CFIR={met['clean_fir']:.4f} "
            f"CRC-FIR={met['crc_clean_fir']:.4f} Top1={met.get('channel_top1', 0.0):.4f} "
            f"CF-MAE={met.get('cf_masked_mae_norm', -1.0):.4f}",
            flush=True,
        )
        return met

    # 1. Full AstuteEdit
    res_full = train_model_v3(
        "AstuteEditMamba_v3", x_train, x_val, y_val, meta,
        d_joint=d_joint, window_len=window_len, train_stride=train_stride,
        epochs=epochs, batch_size=batch_size, lr=lr, device=device, seed=seed,
    )
    ast_m = res_full["model"]
    vw_ast = res_full["val_all_wins"]
    tw_ast = res_full["train_wins"]
    _record("Full_AstuteEdit", ast_m, vw_ast)

    # 2. w/o Online CRC Gate (static validation quantile threshold)
    _record("wo_OnlineCRC", ast_m, vw_ast, use_anchor=True, update_crc=False)

    # 3. w/o KEEP-Anchor State Masking
    _record("wo_KeepAnchorMask", ast_m, vw_ast, use_anchor=False, update_crc=True)

    # 4. w/o Astute Consensus (Softmax at 0% & 40% poisoning vs Trimmed at 40%)
    clean_val_out = ast_m.predict_windows(vw_ast, batch_size=256, causal_center_win=center_win, file_boundaries=meta.get("val_file_boundaries"))
    ast_m.memory.aggregation_mode = "softmax"
    ast_m.build_bank_from_windows(tw_ast, max_entries=256)
    _record("wo_AstuteConsensus_0pct", ast_m, vw_ast, pre_val=clean_val_out)

    ast_m.memory.poison_bank_fraction(0.40, scale=5.0, seed=42)
    _record("wo_AstuteConsensus_40pct", ast_m, vw_ast, pre_val=clean_val_out)

    ast_m.memory.aggregation_mode = "trimmed_reweighted"
    ast_m.build_bank_from_windows(tw_ast, max_entries=256)
    ast_m.memory.poison_bank_fraction(0.40, scale=5.0, seed=42)
    _record("Full_AstuteEdit_40pct", ast_m, vw_ast, pre_val=clean_val_out)

    # 5. w/o Episodic Memory (ConformalLevMamba_v3)
    res_cl = train_model_v3(
        "ConformalLevMamba_v3", x_train, x_val, y_val, meta,
        d_joint=d_joint, window_len=window_len, train_stride=train_stride,
        epochs=epochs, batch_size=batch_size, lr=lr, device=device, seed=seed,
    )
    _record("wo_EpisodicMemory", res_cl["model"], res_cl["val_all_wins"])

    # 6. w/o Peer Physics (Branch B removed)
    m_nophys = AstuteNoPeerPhysicsV3(n_channels=n_ch, d_joint=d_joint, n_layers=2)
    res_np = train_custom_model(
        m_nophys, "wo_PeerPhysics", x_train, x_val, y_val, meta,
        window_len=window_len, train_stride=train_stride, epochs=epochs, batch_size=batch_size, lr=lr, device=device, seed=seed,
    )
    _record("wo_PeerPhysics", res_np["model"], res_np["val_all_wins"])

    # 7. w/o Causal SSM (Branch A removed)
    m_nossm = AstuteNoCausalSSMV3(n_channels=n_ch, d_joint=d_joint, n_layers=2)
    res_ns = train_custom_model(
        m_nossm, "wo_CausalSSM", x_train, x_val, y_val, meta,
        window_len=window_len, train_stride=train_stride, epochs=epochs, batch_size=batch_size, lr=lr, device=device, seed=seed,
    )
    _record("wo_CausalSSM", res_ns["model"], res_ns["val_all_wins"])

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ablations_sym_{dataset_name}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved symmetric ablations -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, required=True, choices=["hai23", "batadal", "lead1", "skab"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="results/q1")
    args = p.parse_args()
    run_ablation_dataset(args.dataset, seed=args.seed, out_dir=Path(args.out_dir))


if __name__ == "__main__":
    main()
