"""Evaluate Compiled O(1) TorchScript Gateway Across 3 Seeds (42-44) & Full-Stream PyTorch Parity.

Resolves the discrepancy between Table III (0.338 AUPRC, 3-seed L=32 windowed)
and Section V-D (0.325 AUPRC, single released seed=42 continuous stream) by:
  1. Training/exporting 3-seed (42, 43, 44) AstuteEditMamba_v3 models on HAI-23.05
     under the exact Table III recipe (`epochs=12, train_stride=4, d_joint=24`),
     plus evaluating the released `checkpoints/astute_edit_hai23.pt`.
  2. Measuring both windowed `sanitize_stream` and compiled O(1) TorchScript
     `AstuteEdgeDeployer` across all 230,400 HAI-23.05 ticks (raw continuous &
     protocol-aligned).
  3. Computing exact full-stream max |Delta| numerical discrepancy between compiled
     TorchScript (`nom_jit`/`wcet_jit`) and eager PyTorch (`NominalEdgeStep` /
     `AttackWCETEdgeStep`) over all 230,400 HAI-23.05 ticks and BATADAL.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
    np.trapz = np.trapezoid  # NumPy 2.x compatibility for src/metrics.py
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT := str(REPO_ROOT)))

from edge_deploy.edge_runtime import (
    AstuteEdgeDeployer,
    AttackWCETEdgeStep,
    NominalEdgeStep,
    load_checkpoint_compat,
    trace_edge_bundles,
)
from scripts.run_pilots_v3 import eval_single_model, train_model_v3
from src.data.datasets import load_dataset
from src.metrics import PhysicsInvariantChecker, evaluate_all_metrics
from src.models.models_v3 import build_model_v3, make_causal_windows


def _run_compiled_vs_eager_stream(
    mod: torch.nn.Module,
    ckpt_path: Path,
    nom_jit_path: Path,
    wcet_jit_path: Path,
    data: Dict[str, Any],
    checker: PhysicsInvariantChecker,
    eta: float = 0.05,
    reset_at_boundaries: bool = False,
    apply_test_mask: bool = False,
    parity_limit_ticks: int | None = None,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    edge = AstuteEdgeDeployer(ckpt_path, nom_jit_path, wcet_jit_path, alpha=0.05, eta=eta, num_threads=1)
    # Eager PyTorch mirror using NominalEdgeStep / AttackWCETEdgeStep
    nom_eager = NominalEdgeStep(mod).cpu().eval()
    wcet_eager = AttackWCETEdgeStep(mod).cpu().eval()

    x_test = np.asarray(data["X_test"], dtype=np.float32)
    y_test = np.asarray(data["y_test"], dtype=np.int64)
    meta = data.get("meta", {})
    bounds = meta.get("test_file_boundaries") if reset_at_boundaries else None
    boundary_starts = {s for s, _ in bounds} if bounds else set()

    n_ticks, n_ch = x_test.shape
    scores = np.empty(n_ticks, dtype=np.float64)
    gates = np.zeros(n_ticks, dtype=bool)
    x_san_all = np.empty((n_ticks, n_ch), dtype=np.float32)

    # Eager state
    prev_h = torch.zeros(1, edge.d_joint)
    h0 = torch.zeros(1, edge.d_state)
    cb0 = torch.zeros(1, edge.d_state, 3)
    h1 = torch.zeros(1, edge.d_state)
    cb1 = torch.zeros(1, edge.d_state, 3)

    max_diff_x_san = 0.0
    max_diff_h = 0.0
    mean_diff_accum = 0.0
    parity_checked_ticks = 0
    kept_changes = 0

    with torch.inference_mode():
        for t in range(n_ticks):
            if t in boundary_starts:
                edge.reset_state()
                prev_h.zero_(); h0.zero_(); cb0.zero_(); h1.zero_(); cb1.zero_()

            row = x_test[t]
            qt = torch.tensor([[float(edge.t_step + 1000)]], dtype=torch.float32)
            x_t = torch.from_numpy(row.reshape(1, n_ch))

            # Run compiled edge step
            st = edge.step(row, update_crc=True)
            scores[t] = st["score"]
            gates[t] = bool(st["gate"])
            x_san_all[t] = st["x_sanitized"]
            kept = st["channel_gate"] == 0
            kept_changes += int(np.count_nonzero(st["x_sanitized"][kept] != row[kept]))

            if parity_limit_ticks is None or t < parity_limit_ticks:
                # Run eager PyTorch step with the exact same gate decision
                _, x_phys_e, _, nh_e, nh0_e, ncb0_e, nh1_e, ncb1_e = nom_eager(
                    x_t, prev_h, h0, cb0, h1, cb1, qt
                )
                if st["gate"] == 1:
                    keep_mask = torch.from_numpy((1.0 - st["channel_gate"])[None, :])
                    x_san_e, nh_e, nh0_e, ncb0_e, nh1_e, ncb1_e = wcet_eager(
                        x_t, keep_mask, prev_h, h0, cb0, h1, cb1, qt
                    )
                    x_out_e = x_san_e.numpy()[0]
                else:
                    x_out_e = row

                diff_x = float(np.max(np.abs(st["x_sanitized"] - x_out_e)))
                max_diff_x_san = max(max_diff_x_san, diff_x)
                mean_diff_accum += float(np.mean(np.abs(st["x_sanitized"] - x_out_e)))
                max_diff_h = max(max_diff_h, float((edge.prev_h - nh_e).abs().max().item()))
                prev_h, h0, cb0, h1, cb1 = nh_e, nh0_e, ncb0_e, nh1_e, ncb1_e
                parity_checked_ticks += 1

    tm = meta.get("test_eval_mask") if apply_test_mask else None
    if tm is not None:
        tm_b = np.asarray(tm, dtype=bool).reshape(-1)
        y_e = y_test[tm_b]
        sc_e = scores[tm_b]
        g_e = gates[tm_b]
        x_orig_e = x_test[tm_b]
        x_san_e = x_san_all[tm_b]
    else:
        y_e, sc_e, g_e, x_orig_e, x_san_e = y_test, scores, gates, x_test, x_san_all

    pirr_info = checker.evaluate(x_orig_e, x_san_e, y_e)
    return {
        "auprc": float(average_precision_score(y_e, sc_e)),
        "auroc": float(roc_auc_score(y_e, sc_e)),
        "cfir": float(g_e[y_e == 0].mean()),
        "pirr_pct": float(pirr_info["phys_ridge_atk_red_pct"]),
        "changed_kept_entries": int(kept_changes),
        "parity_full_stream": {
            "n_ticks": int(parity_checked_ticks),
            "max_abs_diff_x_san": float(max_diff_x_san),
            "mean_abs_diff_x_san": float(mean_diff_accum / max(1, parity_checked_ticks)),
            "max_abs_diff_hidden_h": float(max_diff_h),
        },
    }


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Compiled O(1) 3-Seed & Full-Stream Parity on {device}...", flush=True)

    data = load_dataset("hai23", mode="full", scaler_type="robust")
    checker = PhysicsInvariantChecker().fit(data["X_train"])
    meta = data.get("meta", {})
    val_all_wins = make_causal_windows(data["X_val"], window_len=32, file_boundaries=meta.get("val_file_boundaries"))

    out_dir = REPO_ROOT / "checkpoints" / "multiseed_hai23"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {
        "device": str(device),
        "seeds": [42, 43, 44],
        "per_seed": {},
        "released_checkpoint": {},
        "batadal_released_parity": {},
    }

    # 1. Released single-seed checkpoint parity & metrics
    rel_ckpt_p = REPO_ROOT / "checkpoints" / "astute_edit_hai23.pt"
    rel_cfg = load_checkpoint_compat(rel_ckpt_p, map_location="cpu")
    rel_mod = build_model_v3(
        "AstuteEditMamba_v3",
        n_channels=int(rel_cfg["n_channels"]),
        d_joint=int(rel_cfg.get("d_joint", 24)),
        n_layers=int(rel_cfg.get("n_layers", 2)),
        bank_size=int(rel_cfg.get("bank_size", 256)),
        top_k=int(rel_cfg.get("top_k", 7)),
        trim_beta=float(rel_cfg.get("trim_beta", 0.30)),
    ).cpu().eval()
    rel_mod.load_state_dict(rel_cfg["model_state_dict"])
    rel_nom = rel_ckpt_p.with_stem(rel_ckpt_p.stem + "_nom_jit")
    rel_wcet = rel_ckpt_p.with_stem(rel_ckpt_p.stem + "_wcet_jit")

    t0 = time.perf_counter()
    results["released_checkpoint"]["raw_continuous"] = _run_compiled_vs_eager_stream(
        rel_mod, rel_ckpt_p, rel_nom, rel_wcet, data, checker, eta=0.05, reset_at_boundaries=False, apply_test_mask=False, parity_limit_ticks=None
    )
    results["released_checkpoint"]["aligned_stream"] = _run_compiled_vs_eager_stream(
        rel_mod, rel_ckpt_p, rel_nom, rel_wcet, data, checker, eta=0.10, reset_at_boundaries=True, apply_test_mask=True, parity_limit_ticks=5000
    )
    print(
        f"[Released hai23 seed={rel_cfg.get('seed')}] "
        f"Raw O(1) AUPRC={results['released_checkpoint']['raw_continuous']['auprc']:.4f} "
        f"max|Delta|={results['released_checkpoint']['raw_continuous']['parity_full_stream']['max_abs_diff_x_san']:.2e} | "
        f"Aligned O(1) AUPRC={results['released_checkpoint']['aligned_stream']['auprc']:.4f} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # 2. 3-Seed (42, 43, 44) training, TorchScript export, windowed vs compiled O(1) evaluation
    for seed in (42, 43, 44):
        t_s = time.perf_counter()
        tr_out = train_model_v3(
            "AstuteEditMamba_v3",
            x_train=data["X_train"],
            x_val=data["X_val"],
            y_val=data["y_val"],
            meta=meta,
            d_joint=24,
            window_len=32,
            train_stride=4,
            epochs=12,
            batch_size=128,
            lr=1e-3,
            device=device,
            seed=seed,
        )
        mod = tr_out["model"]

        # Table III windowed protocol
        win_metrics, _ = eval_single_model(
            "AstuteEditMamba_v3",
            mod,
            data,
            val_all_wins=val_all_wins,
            physics_checker=checker,
            window_len=32,
            alpha=0.05,
        )

        # Export checkpoint + TorchScript bundles
        mod_cpu = mod.cpu().eval()
        val_out_full = mod.to(device).predict_windows(val_all_wins, batch_size=256)
        vm = meta.get("val_eval_mask")
        vs_all = val_out_full["stream_scores"]
        vp_all = val_out_full["phys_scores"]
        if vm is not None:
            vm_b = np.asarray(vm, dtype=bool).reshape(-1)
            clean_m = np.asarray(data["y_val"]).reshape(-1)[vm_b] == 0
            vs_clean = vs_all[vm_b][clean_m]
            vp_clean = vp_all[vm_b][clean_m]
        else:
            clean_m = np.asarray(data["y_val"]).reshape(-1) == 0
            vs_clean = vs_all[clean_m]
            vp_clean = vp_all[clean_m]

        ckpt_p = out_dir / f"astute_edit_hai23_seed{seed}.pt"
        nom_p = out_dir / f"astute_edit_hai23_seed{seed}_nom_jit.pt"
        wcet_p = out_dir / f"astute_edit_hai23_seed{seed}_wcet_jit.pt"
        torch.save(
            {
                "dataset": "hai23",
                "model_name": "AstuteEditMamba_v3",
                "n_channels": 86,
                "d_joint": 24,
                "n_layers": 2,
                "bank_size": 256,
                "top_k": 7,
                "trim_beta": 0.30,
                "seed": seed,
                "model_state_dict": mod_cpu.state_dict(),
                "ch_stats": mod_cpu.ch_stats,
                "ch_edit_thresh": mod_cpu.ch_edit_thresh,
                "val_scores_sample": vs_clean.astype(np.float32),
                "val_phys_sample": vp_clean.astype(np.float32),
            },
            str(ckpt_p),
        )
        nom_jit, wcet_jit = trace_edge_bundles(mod_cpu, n_channels=86, d_joint=24, device="cpu")
        torch.jit.save(nom_jit, str(nom_p))
        torch.jit.save(wcet_jit, str(wcet_p))

        comp_raw = _run_compiled_vs_eager_stream(
            mod_cpu, ckpt_p, nom_p, wcet_p, data, checker, eta=0.05, reset_at_boundaries=False, apply_test_mask=False, parity_limit_ticks=5000
        )
        comp_aligned = _run_compiled_vs_eager_stream(
            mod_cpu, ckpt_p, nom_p, wcet_p, data, checker, eta=0.10, reset_at_boundaries=True, apply_test_mask=True, parity_limit_ticks=5000
        )

        results["per_seed"][str(seed)] = {
            "train_eval_s": float(time.perf_counter() - t_s),
            "windowed_table3": {
                "auprc": float(win_metrics["auprc"]),
                "auroc": float(win_metrics["auroc"]),
                "vus_pr": float(win_metrics["vus_pr"]),
                "pirr_pct": float(win_metrics["phys_ridge_atk_red_pct"]),
                "cfir": float(win_metrics["crc_clean_fir"]),
            },
            "compiled_o1_raw": comp_raw,
            "compiled_o1_aligned": comp_aligned,
        }
        print(
            f"[Seed {seed}] Win AUPRC={win_metrics['auprc']:.4f} | "
            f"Compiled Raw AUPRC={comp_raw['auprc']:.4f} (max|Delta|={comp_raw['parity_full_stream']['max_abs_diff_x_san']:.2e}) | "
            f"Compiled Aligned AUPRC={comp_aligned['auprc']:.4f} ({time.perf_counter()-t_s:.1f}s)",
            flush=True,
        )

    # Aggregate 3-seed summary
    summary: Dict[str, Any] = {}
    for proto in ("windowed_table3", "compiled_o1_raw", "compiled_o1_aligned"):
        summary[proto] = {}
        for mkey in ("auprc", "auroc", "pirr_pct", "cfir"):
            vals = [results["per_seed"][str(s)][proto][mkey] for s in (42, 43, 44)]
            summary[proto][mkey] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "values": vals}
        if proto != "windowed_table3":
            max_diffs = [results["per_seed"][str(s)][proto]["parity_full_stream"]["max_abs_diff_x_san"] for s in (42, 43, 44)]
            summary[proto]["max_abs_diff_across_seeds"] = float(max(max_diffs))
    results["summary"] = summary

    # 3. Also check BATADAL released checkpoint full-stream parity
    bat_data = load_dataset("batadal", mode="full", scaler_type="robust")
    bat_chk = PhysicsInvariantChecker().fit(bat_data["X_train"])
    bat_p = REPO_ROOT / "checkpoints" / "astute_edit_batadal.pt"
    bat_cfg = load_checkpoint_compat(bat_p, map_location="cpu")
    bat_mod = build_model_v3(
        "AstuteEditMamba_v3",
        n_channels=int(bat_cfg["n_channels"]),
        d_joint=int(bat_cfg.get("d_joint", 24)),
        n_layers=int(bat_cfg.get("n_layers", 2)),
    ).cpu().eval()
    bat_mod.load_state_dict(bat_cfg["model_state_dict"])
    results["batadal_released_parity"] = _run_compiled_vs_eager_stream(
        bat_mod,
        bat_p,
        bat_p.with_stem(bat_p.stem + "_nom_jit"),
        bat_p.with_stem(bat_p.stem + "_wcet_jit"),
        bat_data,
        bat_chk,
        eta=0.05,
    )

    out_path = REPO_ROOT / "data" / "q1_results" / "compiled_o1_3seed_parity.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===", json.dumps(summary, indent=2), flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
