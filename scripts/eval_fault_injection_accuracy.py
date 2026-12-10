"""Evaluate Fault-Injection Accuracy Impact (5% drop / 2% OOO / 3% NaN)
on Real Labeled Cyber-Physical Streams (BATADAL & HAI-23.05).

Quantifies delta VUS-PR, delta AUPRC, delta PIRR, and delta Whole-Packet MAE
between clean transport and simultaneous fieldbus fault injection using the
exact production `FaultTolerantGatewaySanitizer` logic.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
    np.trapz = np.trapezoid  # NumPy 2.x compatibility for src/metrics.py
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edge_deploy.benchmark_gateway_e2e import FaultTolerantGatewaySanitizer
from edge_deploy.edge_runtime import AstuteEdgeDeployer
from scripts.evaluate_water_external import official_data
from src.data import get_clean_counterfactual_spans, load_dataset
from src.metrics import PhysicsInvariantChecker, compute_vus


def _run_stream_with_faults(
    deployer: AstuteEdgeDeployer,
    x_seq: np.ndarray,
    y_seq: np.ndarray,
    checker: PhysicsInvariantChecker,
    inject_faults: bool,
    seed: int = 42,
) -> Dict[str, Any]:
    deployer.reset_state()
    gw = FaultTolerantGatewaySanitizer(deployer)
    rng = np.random.default_rng(seed)
    n_ticks, n_ch = x_seq.shape

    scores = np.empty(n_ticks, dtype=np.float64)
    gates = np.zeros(n_ticks, dtype=bool)
    x_san = np.empty((n_ticks, n_ch), dtype=np.float32)

    dropped = 0
    ooo = 0
    nan_inj = 0
    last_score = 0.0
    last_gate = False

    for t in range(n_ticks):
        # 5% packet loss (server times out -> causal hold without poisoning SSM state)
        if inject_faults and t > 10 and (t % 20 == 0):
            dropped += 1
            x_san[t] = gw.handle_packet_loss()
            scores[t] = last_score
            gates[t] = last_gate
            continue

        x_in = x_seq[t].copy()
        seq_send = t

        # 2% out-of-order stale sequence (rejected cleanly by monotonic guard)
        if inject_faults and t > 15 and (t % 50 == 7):
            ooo += 1
            seq_send = t - 3
            accepted, x_out, out = gw.process_frame(seq_send, x_in)
            assert not accepted
            x_san[t] = x_out
            scores[t] = last_score
            gates[t] = last_gate
            continue

        # 3% NaN missing sensor channels (2-4 channels -> masked peer repair)
        if inject_faults and t > 15 and (t % 33 == 3):
            nan_inj += 1
            k_nan = min(4, max(1, n_ch // 10))
            x_in[rng.choice(n_ch, size=k_nan, replace=False)] = np.nan

        accepted, x_out, out = gw.process_frame(seq_send, x_in)
        assert np.all(np.isfinite(x_out)), "Non-finite output!"
        x_san[t] = x_out
        if "score" in out:
            last_score = float(out["score"])
            last_gate = bool(out["gate"])
        else:
            # NaN-repaired path bypassed CRC gate update; keep bounded high score proxy
            last_gate = True
        scores[t] = last_score
        gates[t] = last_gate

    pirr_info = checker.evaluate(x_seq, x_san, y_seq)
    vus = compute_vus(y_seq, scores, l=10)
    vus_pr_val, vus_roc_val = float(vus["vus_pr"]), float(vus["vus_roc"])
    return {
        "ticks": int(n_ticks),
        "non_finite_outputs": int(gw.stats["non_finite_outputs"]),
        "faults_injected": {"drop": dropped, "ooo": ooo, "nan": nan_inj},
        "auprc": float(average_precision_score(y_seq, scores)),
        "auroc": float(roc_auc_score(y_seq, scores)),
        "vus_pr": vus_pr_val,
        "vus_roc": vus_roc_val,
        "pirr_pct": float(pirr_info["phys_ridge_atk_red_pct"]),
        "cfir": float(gates[y_seq == 0].mean()),
    }


def _eval_batadal_frozen_with_faults(
    deployer: AstuteEdgeDeployer,
    data_official: Dict[str, Any],
    inject_faults: bool,
    seed: int = 42,
) -> Dict[str, Any]:
    spans = get_clean_counterfactual_spans(data_official, seed=42)
    rng = np.random.default_rng(seed)

    tot_target_err = 0.0
    tot_peer_err = 0.0
    n_target_cells = 0
    n_peer_cells = 0
    n_nonfinite = 0

    for w_idx, (truth, mask, (start, stop)) in enumerate(
        zip(spans["windows_clean"], spans["masks"], spans["span_bounds"])
    ):
        deployer.reset_state()
        gw = FaultTolerantGatewaySanitizer(deployer)
        n_ch = truth.shape[1]
        run = np.zeros(n_ch, dtype=int)
        prev = truth[0]
        last_clean = truth[0].copy()

        for t in range(stop):
            held = mask[t]
            row = np.where(held, truth[start - 1], truth[t]).astype(np.float32)
            run = np.where(row == prev, run + 1, 1)
            prev = row

            # Apply transport faults inside the held evaluation horizon or warmup
            g_idx = w_idx * 100 + t
            if inject_faults and t > 5 and (g_idx % 20 == 0):
                kept = gw.handle_packet_loss()
            elif inject_faults and t > 5 and (g_idx % 50 == 7):
                _, kept, _ = gw.process_frame(t - 3, row)
            else:
                x_in = row.copy()
                is_nan_pkt = inject_faults and t > 5 and (g_idx % 33 == 3)
                if is_nan_pkt:
                    x_in[rng.choice(n_ch, size=min(3, n_ch), replace=False)] = np.nan
                _, x_gw, out = gw.process_frame(t, x_in)
                if is_nan_pkt:
                    kept = x_gw
                else:
                    gate = out["channel_gate"].astype(bool)
                    sites = (run >= 3) & gate
                    kept = np.where(sites, x_gw, row)

            if not np.all(np.isfinite(kept)):
                n_nonfinite += 1
                kept = last_clean
            else:
                last_clean = kept

            if t >= start:
                abs_e = np.abs(kept - truth[t])
                tot_target_err += float(abs_e[held].sum())
                tot_peer_err += float(abs_e[~held].sum())
                n_target_cells += int(held.sum())
                n_peer_cells += int((~held).sum())

    return {
        "non_finite": int(n_nonfinite),
        "target_mae": float(tot_target_err / max(1, n_target_cells)),
        "peer_mae": float(tot_peer_err / max(1, n_peer_cells)),
        "whole_mae": float((tot_target_err + tot_peer_err) / max(1, n_target_cells + n_peer_cells)),
    }


def main() -> None:
    results: Dict[str, Any] = {}

    # 1. BATADAL official test (detection/PIRR stream + 200-window frozen replay Whole MAE)
    bat_data = load_dataset("batadal", mode="full", scaler_type="robust")
    bat_off = official_data(bat_data, REPO_ROOT / "data" / "batadal" / "BATADAL_official_test.csv")
    bat_chk = PhysicsInvariantChecker().fit(bat_data["X_train"])
    bat_p = REPO_ROOT / "checkpoints" / "astute_edit_batadal.pt"
    bat_dep = AstuteEdgeDeployer(
        bat_p, bat_p.with_stem(bat_p.stem + "_nom_jit"), bat_p.with_stem(bat_p.stem + "_wcet_jit"), num_threads=1
    )

    bat_clean_stream = _run_stream_with_faults(bat_dep, bat_off["X_test"], bat_off["y_test"], bat_chk, inject_faults=False)
    bat_fault_stream = _run_stream_with_faults(bat_dep, bat_off["X_test"], bat_off["y_test"], bat_chk, inject_faults=True)
    bat_clean_mae = _eval_batadal_frozen_with_faults(bat_dep, bat_off, inject_faults=False)
    bat_fault_mae = _eval_batadal_frozen_with_faults(bat_dep, bat_off, inject_faults=True)

    results["batadal_official"] = {
        "stream_clean": bat_clean_stream,
        "stream_fault_5drop_2ooo_3nan": bat_fault_stream,
        "stream_delta": {
            "delta_vus_pr": bat_fault_stream["vus_pr"] - bat_clean_stream["vus_pr"],
            "delta_auprc": bat_fault_stream["auprc"] - bat_clean_stream["auprc"],
            "delta_pirr_pp": bat_fault_stream["pirr_pct"] - bat_clean_stream["pirr_pct"],
        },
        "frozen_replay_clean": bat_clean_mae,
        "frozen_replay_fault_5drop_2ooo_3nan": bat_fault_mae,
        "frozen_delta": {
            "delta_whole_mae": bat_fault_mae["whole_mae"] - bat_clean_mae["whole_mae"],
            "delta_whole_mae_pct": (bat_fault_mae["whole_mae"] - bat_clean_mae["whole_mae"]) / bat_clean_mae["whole_mae"] * 100.0,
        },
    }
    print("[BATADAL Official]", json.dumps(results["batadal_official"]["stream_delta"]), json.dumps(results["batadal_official"]["frozen_delta"]), flush=True)

    # 2. HAI-23.05 full 230,400-tick stream
    hai_data = load_dataset("hai23", mode="full", scaler_type="robust")
    hai_chk = PhysicsInvariantChecker().fit(hai_data["X_train"])
    hai_p = REPO_ROOT / "checkpoints" / "astute_edit_hai23.pt"
    hai_dep = AstuteEdgeDeployer(
        hai_p, hai_p.with_stem(hai_p.stem + "_nom_jit"), hai_p.with_stem(hai_p.stem + "_wcet_jit"), num_threads=1
    )
    hai_clean_stream = _run_stream_with_faults(hai_dep, hai_data["X_test"], hai_data["y_test"], hai_chk, inject_faults=False)
    hai_fault_stream = _run_stream_with_faults(hai_dep, hai_data["X_test"], hai_data["y_test"], hai_chk, inject_faults=True)
    results["hai23_full"] = {
        "stream_clean": hai_clean_stream,
        "stream_fault_5drop_2ooo_3nan": hai_fault_stream,
        "stream_delta": {
            "delta_vus_pr": hai_fault_stream["vus_pr"] - hai_clean_stream["vus_pr"],
            "delta_auprc": hai_fault_stream["auprc"] - hai_clean_stream["auprc"],
            "delta_pirr_pp": hai_fault_stream["pirr_pct"] - hai_clean_stream["pirr_pct"],
        },
    }
    print("[HAI-23.05 Full]", json.dumps(results["hai23_full"]["stream_delta"]), flush=True)

    out_path = REPO_ROOT / "data" / "q1_results" / "fault_injection_accuracy.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
