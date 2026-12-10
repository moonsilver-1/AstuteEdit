"""Q1 Hyperparameter Sensitivity Sweeps on HAI-23.05 & BATADAL (full mode).

Sweeps:
  - K: top_k retrieved donors in {3, 5, 7, 11}
  - beta: trim_beta in {0.10, 0.20, 0.30, 0.40} under 0%, 20%, and 40% memory poisoning
  - r: low-rank peer dimension d_rank in {4, 8, 12, 24}
  - M: memory capacity bank_size in {64, 128, 256, 512}
  - eta: Online CRC step size in {0.01, 0.05, 0.08, 0.10, 0.20}
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_pilots_v3 import (
    eval_counterfactual_v3,
    eval_single_model,
    make_strided_windows,
    set_seed,
)
from src.data import load_dataset
from src.metrics import PhysicsInvariantChecker
from src.models import AstuteEditMambaV3, JointPhysCausalSSM, make_causal_windows


def _train_astute(
    x_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    meta: Dict[str, Any],
    d_joint: int = 24,
    d_rank: int = 12,
    bank_size: int = 256,
    top_k: int = 7,
    trim_beta: float = 0.30,
    window_len: int = 32,
    train_stride: int = 4,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: torch.device = torch.device("cuda"),
    seed: int = 42,
    tag: str = "model",
) -> Dict[str, Any]:
    set_seed(seed)
    n_ch = x_train.shape[1]
    model = AstuteEditMambaV3(
        n_channels=n_ch,
        d_joint=d_joint,
        n_layers=2,
        bank_size=bank_size,
        top_k=top_k,
        trim_beta=trim_beta,
    )
    if d_rank != 12:
        model.backbone = JointPhysCausalSSM(n_channels=n_ch, d_joint=d_joint, n_layers=2, d_rank=d_rank)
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
                out = model.backbone(vb, last_step_only=True)
                vl = F.mse_loss(out["x_joint_rec"], vb[:, -1:, :]) + F.smooth_l1_loss(out["x_phys"], vb[:, -1:, :], beta=0.5)
                vlosses.append(float(vl.item()))
        mv = float(np.mean(vlosses)) if vlosses else tr_loss / max(1, n_steps)
        if mv < best_val:
            best_val = mv
            best_state = copy.deepcopy(model.state_dict())
        if ep == 1 or ep == epochs:
            print(f"  [{tag}] ep {ep:02d}/{epochs} loss={tr_loss/max(1,n_steps):.4f} val={mv:.4f}", flush=True)

    train_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.build_bank_from_windows(train_wins, max_entries=bank_size)
    model.fit_channel_calibration(val_all_wins, y_cal=y_val, eval_mask=val_eval_mask, batch_size=256)
    return {"model": model, "train_sec": train_sec, "train_wins": train_wins, "val_all_wins": val_all_wins}


def _eval_compact(
    tag: str,
    model: AstuteEditMambaV3,
    data: Dict[str, Any],
    val_wins: torch.Tensor,
    checker: PhysicsInvariantChecker,
    window_len: int = 32,
    eta: float = 0.10,
    precomputed_val: Any = None,
) -> Dict[str, Any]:
    meta = data.get("meta", {})
    x_val, y_val = data["X_val"], data["y_val"]
    x_test, y_test = data["X_test"], data["y_test"]
    y_ch_test = data.get("y_channel_test")

    val_out = precomputed_val if precomputed_val is not None else model.predict_windows(val_wins, batch_size=256)
    san = model.sanitize_stream(
        x_test,
        val_scores=val_out["stream_scores"],
        alpha=0.05,
        eta=eta,
        use_anchor_mask=True,
        update_crc=True,
        window_len=window_len,
        batch_size=256,
        val_phys_res=val_out["phys_scores"],
    )
    from src.metrics import evaluate_all_metrics
    from scripts.run_pilots_v3 import compute_crc_metrics

    y_bin_test = (np.asarray(y_test).reshape(-1) > 0).astype(np.int64)
    metrics = evaluate_all_metrics(
        y_test=y_bin_test,
        test_scores=san["stream_scores"],
        val_scores=val_out["stream_scores"],
        y_val=(np.asarray(y_val).reshape(-1) > 0).astype(np.int64),
        x_orig=x_test,
        x_sanitized=san["x_sanitized"],
        channel_scores=san["channel_scores"],
        y_channel_test=y_ch_test,
        vus_l=10,
        false_alarm_target=0.05,
        physics_checker=checker,
    )
    crc_m = compute_crc_metrics(y_bin_test, x_test, san["gates"], san["x_sanitized"], checker)
    metrics.update(crc_m)
    cf = eval_counterfactual_v3(model, data)
    metrics["cf_masked_mae_norm"] = cf["norm"]["masked_mae"]
    print(
        f"  >> {tag:22s}: VUS-PR={metrics['vus_pr']:.4f} AUPRC={metrics['auprc']:.4f} "
        f"AUROC={metrics['auroc']:.4f} PIRR={metrics['phys_ridge_atk_red_pct']:.2f}% "
        f"CRC-FIR={metrics['crc_clean_fir']:.4f} Top1={metrics.get('channel_top1', 0.0):.4f} "
        f"CF-MAE={metrics['cf_masked_mae_norm']:.4f}",
        flush=True,
    )
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, required=True, choices=["hai23", "batadal"])
    p.add_argument("--sweeps", type=str, default="all", help="Comma-separated: k,beta,r,m,eta or all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="results/q1")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sweeps = {"k", "beta", "r", "m", "eta"} if args.sweeps == "all" else set(args.sweeps.split(","))

    train_stride = 4 if args.dataset == "hai23" else 1
    epochs = 12 if args.dataset == "hai23" else 15
    data = load_dataset(args.dataset, mode="full", scaler_type="robust")
    x_train, x_val, y_val = data["X_train"], data["X_val"], data["y_val"]
    meta = data.get("meta", {})
    checker = PhysicsInvariantChecker(ridge_alpha=1.0, pca_var=0.95).fit(x_train)

    out: Dict[str, Any] = {"dataset": args.dataset, "mode": "full", "seed": args.seed, "sweeps": {}}
    base_res = None

    def _get_base():
        nonlocal base_res
        if base_res is None:
            base_res = _train_astute(
                x_train, x_val, y_val, meta,
                d_joint=24, d_rank=12, bank_size=256, top_k=7, trim_beta=0.30,
                train_stride=train_stride, epochs=epochs, device=device, seed=args.seed, tag="base_default",
            )
        return base_res

    if "k" in sweeps:
        print(f"\n=== Sweep K in {{3,5,7,11}} ({args.dataset}) ===", flush=True)
        res_k = {}
        for k_val in [3, 5, 7, 11]:
            if k_val == 7:
                r = _get_base()
            else:
                r = _train_astute(
                    x_train, x_val, y_val, meta,
                    top_k=k_val, train_stride=train_stride, epochs=epochs,
                    device=device, seed=args.seed, tag=f"K={k_val}",
                )
            res_k[str(k_val)] = _eval_compact(f"K={k_val}", r["model"], data, r["val_all_wins"], checker)
        out["sweeps"]["top_k"] = res_k

    if "r" in sweeps:
        print(f"\n=== Sweep r in {{4,8,12,24}} ({args.dataset}) ===", flush=True)
        res_r = {}
        for r_val in [4, 8, 12, 24]:
            if r_val == 12:
                r = _get_base()
            else:
                r = _train_astute(
                    x_train, x_val, y_val, meta,
                    d_rank=r_val, train_stride=train_stride, epochs=epochs,
                    device=device, seed=args.seed, tag=f"r={r_val}",
                )
            res_r[str(r_val)] = _eval_compact(f"r={r_val}", r["model"], data, r["val_all_wins"], checker)
        out["sweeps"]["d_rank"] = res_r

    if "m" in sweeps:
        print(f"\n=== Sweep M in {{64,128,256,512}} ({args.dataset}) ===", flush=True)
        res_m = {}
        for m_val in [64, 128, 256, 512]:
            if m_val == 256:
                r = _get_base()
            else:
                r = _train_astute(
                    x_train, x_val, y_val, meta,
                    bank_size=m_val, train_stride=train_stride, epochs=epochs,
                    device=device, seed=args.seed, tag=f"M={m_val}",
                )
            res_m[str(m_val)] = _eval_compact(f"M={m_val}", r["model"], data, r["val_all_wins"], checker)
        out["sweeps"]["bank_size"] = res_m

    if "beta" in sweeps:
        print(f"\n=== Sweep beta in {{0.10,0.20,0.30,0.40}} x poison {{0.0,0.2,0.4}} ({args.dataset}) ===", flush=True)
        r = _get_base()
        m_obj, vw, tw = r["model"], r["val_all_wins"], r["train_wins"]
        clean_val_out = m_obj.predict_windows(vw, batch_size=256)
        res_beta: Dict[str, Any] = {}
        for beta_val in [0.10, 0.20, 0.30, 0.40]:
            res_beta[f"{beta_val:.2f}"] = {}
            m_obj.memory.trim_beta = beta_val
            for p_frac in [0.0, 0.20, 0.40]:
                m_obj.build_bank_from_windows(tw, max_entries=256)
                if p_frac > 0.0:
                    m_obj.memory.poison_bank_fraction(p_frac, scale=5.0, seed=42)
                res_beta[f"{beta_val:.2f}"][f"{p_frac:.2f}"] = _eval_compact(
                    f"b={beta_val:.2f}_p={p_frac:.2f}", m_obj, data, vw, checker, precomputed_val=clean_val_out
                )
        m_obj.memory.trim_beta = 0.30
        m_obj.build_bank_from_windows(tw, max_entries=256)
        out["sweeps"]["trim_beta"] = res_beta

    if "eta" in sweeps:
        print(f"\n=== Sweep eta in {{0.01,0.05,0.08,0.10,0.20}} ({args.dataset}) ===", flush=True)
        r = _get_base()
        m_obj, vw = r["model"], r["val_all_wins"]
        clean_val_out = m_obj.predict_windows(vw, batch_size=256)
        res_eta = {}
        for eta_val in [0.01, 0.05, 0.08, 0.10, 0.20]:
            res_eta[f"{eta_val:.2f}"] = _eval_compact(
                f"eta={eta_val:.2f}", m_obj, data, vw, checker, eta=eta_val, precomputed_val=clean_val_out
            )
        out["sweeps"]["crc_eta"] = res_eta

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.sweeps == "all" else "_" + args.sweeps.replace(",", "_")
    out_path = out_dir / f"sensitivity_{args.dataset}{suffix}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved sensitivity sweeps -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
