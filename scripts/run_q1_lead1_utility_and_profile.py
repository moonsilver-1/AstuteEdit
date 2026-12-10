"""Q1 Downstream Smart-Grid Utility Impact on LEAD1.0 (Real + Counterfactual Feeder)
and Unified Edge Hardware & Memory Footprint Profiling across all deep models.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_pilots_v3 import eval_single_model, profile_edge_step, set_seed, train_model_v3
from src.baselines import BASELINE_REGISTRY, build_baseline
from src.data import load_dataset
from src.data.counterfactual import get_clean_counterfactual_spans
from src.data.operational import DEFAULT_TOU_RATES, _build_tou_rate_vector, _fit_feeder_forecaster, _forecast_feeder, eval_lead1_operational_impact
from src.metrics import PhysicsInvariantChecker, profile_model, tune_val_threshold


def eval_lead1_counterfactual_utility(
    lead_data: Dict[str, Any],
    models_dict: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate 1-hour feeder load forecasting RMSE and TOU billing MAE/MAPE
    when authentic clean smart-meter windows are subjected to real-magnitude FDIA
    spikes on 1-3 target meters (so exact clean ground truth X_true is known!).
    """
    meta = lead_data["meta"]
    scaler = meta["scaler"]
    x_train = lead_data["X_train"]
    tr_kwh = np.clip(scaler.inverse_transform(x_train), 0.0, None)
    F_train = np.sum(tr_kwh, axis=1)
    f_model_1h = _fit_feeder_forecaster(F_train, meta["train_time_range"][0], horizon=1, lags=24)

    cf = get_clean_counterfactual_spans(
        lead_data, span_lengths=(4, 16, 32), window_len=64, n_windows=120, n_target_channels=(1, 3), seed=seed
    )
    w_clean = cf["windows_clean"]  # (M, 64, 84)
    masks = cf["masks"]            # True on attacked meter-hours
    rng = np.random.default_rng(seed + 999)

    # Inject realistic meter-scale FDIA offset (+3.0 to +5.0 std in normalized space)
    w_attacked = w_clean.copy()
    delta = rng.uniform(3.0, 5.0, size=w_clean.shape).astype(np.float32)
    w_attacked[masks] = w_clean[masks] + delta[masks]

    m_cnt, win_l, n_ch = w_clean.shape
    true_kwh = np.clip(scaler.inverse_transform(w_clean.reshape(-1, n_ch)), 0.0, None).reshape(m_cnt, win_l, n_ch)
    atk_kwh = np.clip(scaler.inverse_transform(w_attacked.reshape(-1, n_ch)), 0.0, None).reshape(m_cnt, win_l, n_ch)
    F_true_all = np.sum(true_kwh, axis=2)  # (M, 64)
    F_atk_all = np.sum(atk_kwh, axis=2)

    tou_rates = DEFAULT_TOU_RATES
    tou_vec = _build_tou_rate_vector(meta["test_time_range"][0], win_l, tou_rates)

    def _score_san_windows(w_san: np.ndarray) -> Dict[str, float]:
        san_kwh = np.clip(scaler.inverse_transform(w_san.reshape(-1, n_ch)), 0.0, None).reshape(m_cnt, win_l, n_ch)
        F_san_all = np.sum(san_kwh, axis=2)
        f_sq_errs, bill_abs_errs, bill_pct_errs, peak_pct_errs = [], [], [], []
        for i in range(m_cnt):
            pred_s, idx = _forecast_feeder(f_model_1h, F_san_all[i], meta["test_time_range"][0], horizon=1, lags=24)
            # Only evaluate forecast hours whose lag window touches attacked span OR overall window
            tgt_s = F_true_all[i][idx]
            f_sq_errs.append((pred_s - tgt_s) ** 2)
            b_true = float(np.sum(F_true_all[i] * tou_vec))
            b_san = float(np.sum(F_san_all[i] * tou_vec))
            bill_abs_errs.append(abs(b_san - b_true))
            bill_pct_errs.append(abs(b_san - b_true) / max(b_true, 1e-8) * 100.0)
            p_true = float(np.max(F_true_all[i]))
            p_san = float(np.max(F_san_all[i]))
            peak_pct_errs.append(abs(p_san - p_true) / max(p_true, 1e-8) * 100.0)
        return {
            "cf_feeder_h1_rmse_kwh": float(np.sqrt(np.mean(np.concatenate(f_sq_errs)))),
            "cf_tou_bill_mae_usd": float(np.mean(bill_abs_errs)),
            "cf_tou_bill_mape_pct": float(np.mean(bill_pct_errs)),
            "cf_feeder_peak_mape_pct": float(np.mean(peak_pct_errs)),
        }

    out: Dict[str, Any] = {"Raw_Attacked": _score_san_windows(w_attacked)}
    for mname, mobj in models_dict.items():
        if mname in ("AstuteEditMamba_v3", "ConformalLevMamba_v3"):
            # Causal window-by-window sanitization on last-step / span
            w_san = np.zeros_like(w_attacked)
            val_out = mobj["val_out"]
            mod = mobj["model"]
            # Predict sanitized trace per window causally (steps 24..64)
            for i in range(m_cnt):
                san_i = mod.sanitize_stream(
                    w_attacked[i],
                    val_scores=val_out["stream_scores"],
                    alpha=0.05,
                    eta=0.10,
                    use_anchor_mask=True,
                    update_crc=True,
                    window_len=32,
                    batch_size=64,
                    val_phys_res=val_out["phys_scores"],
                )
                w_san[i] = san_i["x_sanitized"]
            out[mname] = _score_san_windows(w_san)
        else:
            # Baseline streaming model
            mod = mobj["model"]
            th = mobj["threshold"]
            w_san = np.zeros_like(w_attacked)
            for i in range(m_cnt):
                pred_i = mod.predict(w_attacked[i])
                # Cell-selective if channel threshold available, else stream sanitize
                ch_th = mobj.get("cell_threshold")
                if ch_th is not None:
                    mask_c = pred_i["channel_scores"] >= ch_th
                    xs = w_attacked[i].copy()
                    xs[mask_c] = pred_i["recon"][mask_c]
                    w_san[i] = xs
                else:
                    xs, _, _ = mod.sanitize(w_attacked[i], threshold=th, pred=pred_i)
                    w_san[i] = xs
            out[mname] = _score_san_windows(w_san)
    return out


def run_lead1_utility(out_dir: Path, seeds: List[int]) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n=== Q1 LEAD1.0 Smart-Grid Utility Impact (Real + Counterfactual, 3 seeds) ===", flush=True)
    lead_data = load_dataset("lead1", mode="full", scaler_type="robust")
    x_tr, x_val, y_val = lead_data["X_train"], lead_data["X_val"], lead_data["y_val"]
    x_test = lead_data["X_test"]
    y_ch_val = lead_data["meta"].get("y_channel_val")
    meta = lead_data["meta"]
    checker = PhysicsInvariantChecker(ridge_alpha=1.0, pca_var=0.95).fit(x_tr)

    per_seed_res: Dict[str, Any] = {}
    for seed in seeds:
        print(f"\n--- LEAD1 Seed {seed} ---", flush=True)
        models_for_cf: Dict[str, Any] = {}
        real_op: Dict[str, Any] = {
            "Raw_Attacked": eval_lead1_operational_impact(lead_data, x_test)
        }

        for mname in ["ConformalLevMamba_v3", "AstuteEditMamba_v3"]:
            r = train_model_v3(
                mname, x_tr, x_val, y_val, meta,
                d_joint=24, window_len=32, train_stride=1, epochs=15, batch_size=128, lr=1e-3, device=device, seed=seed,
            )
            val_out_raw = r["model"].predict_windows(r["val_all_wins"], batch_size=256, causal_center_win=0)
            _, san = eval_single_model(mname, r["model"], lead_data, r["val_all_wins"], checker, window_len=32, alpha=0.05, causal_center_win=336)
            real_op[mname] = eval_lead1_operational_impact(lead_data, san["x_sanitized"])
            models_for_cf[mname] = {"model": r["model"], "val_out": val_out_raw}

        for bname in list(BASELINE_REGISTRY.keys()):
            if bname == "RobustZ_SubPCA" and seed != seeds[0]:
                continue
            kw: Dict[str, Any] = {"window_size": 32, "seed": seed, "train_stride": 1}
            if bname != "RobustZ_SubPCA":
                kw.update({"epochs": 15, "batch_size": 256})
            bm = build_baseline(bname, n_channels=x_tr.shape[1], **kw)
            bm.fit(x_tr, x_val=x_val, y_val=y_val)
            vp = bm.predict(x_val)
            tp = bm.predict(x_test)
            th = tune_val_threshold(vp["scores"], y_val=y_val, false_alarm_target=0.02)
            # Cell-selective sanitization (fair comparison on 84 meters)
            ch_th = tune_val_threshold(vp["channel_scores"].reshape(-1), y_val=y_ch_val.reshape(-1) if y_ch_val is not None else None, false_alarm_target=0.02)
            xs_cell = x_test.copy()
            mask_c = tp["channel_scores"] >= ch_th
            xs_cell[mask_c] = tp["recon"][mask_c]
            real_op[bname] = eval_lead1_operational_impact(lead_data, xs_cell)
            models_for_cf[bname] = {"model": bm, "threshold": th, "cell_threshold": ch_th}

        cf_op = eval_lead1_counterfactual_utility(lead_data, models_for_cf, seed=seed)
        per_seed_res[str(seed)] = {"real_stream": real_op, "counterfactual_feeder": cf_op}
        for k in cf_op:
            print(
                f"  [s={seed}] {k:20s}: CF_H1_RMSE={cf_op[k]['cf_feeder_h1_rmse_kwh']:.2f} kWh, "
                f"CF_TOU_MAE=${cf_op[k]['cf_tou_bill_mae_usd']:.2f} ({cf_op[k]['cf_tou_bill_mape_pct']:.2f}%), "
                f"Real_CleanTOUDrift=${real_op[k]['clean_tou_bill_drift_usd']:.2f}",
                flush=True,
            )

    # Aggregate mean ± std
    summary: Dict[str, Any] = {"real_stream": {}, "counterfactual_feeder": {}}
    all_models = list(per_seed_res[str(seeds[0])]["counterfactual_feeder"].keys())
    for sec in ("real_stream", "counterfactual_feeder"):
        for m in all_models:
            entries = [per_seed_res[str(s)][sec][m] for s in seeds if m in per_seed_res[str(s)][sec]]
            summary[sec][m] = {}
            for k in entries[0]:
                arr = np.asarray([e[k] for e in entries], dtype=np.float64)
                summary[sec][m][k] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
                }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "lead1_utility_full.json", "w") as f:
        json.dump({"seeds": seeds, "per_seed": per_seed_res, "summary_mean_std": summary}, f, indent=2)
    print(f"Saved LEAD1 utility impact -> {out_dir / 'lead1_utility_full.json'}", flush=True)


def run_edge_profiling(out_dir: Path) -> None:
    print("\n=== Q1 Unified Edge Hardware & Memory Footprint Profiling (1-thread CPU) ===", flush=True)
    datasets = [("hai23", 86), ("batadal", 43), ("lead1", 84), ("skab", 8)]
    prof_all: Dict[str, Any] = {}
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for ds_name, n_ch in datasets:
            prof_all[ds_name] = {"n_channels": n_ch, "models": {}}
            x_dummy = np.random.randn(200, n_ch).astype(np.float32)
            x_win = torch.randn(1, 32, n_ch)

            # Deep baselines
            for bname in list(BASELINE_REGISTRY.keys()):
                if bname == "RobustZ_SubPCA":
                    m = build_baseline(bname, n_channels=n_ch, window_size=32, seed=42)
                    m.fit(x_dummy)
                    tracemalloc.start()
                    t0 = time.perf_counter()
                    for _ in range(100):
                        _ = m.predict(x_dummy[:32])
                    ms = (time.perf_counter() - t0) * 1000.0 / 100.0
                    _, peak_b = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    prof_all[ds_name]["models"][bname] = {
                        "params": int(4 * n_ch + n_ch * n_ch),
                        "flops": float(n_ch * n_ch * 4),
                        "cpu_b1_ms": float(ms),
                        "cpu_b1_step_ms": float(ms),
                        "peak_ram_mb": float(peak_b / (1024.0 ** 2)),
                        "memory_bank_ram_kb": 0.0,
                    }
                    continue

                m = build_baseline(bname, n_channels=n_ch, window_size=32, seed=42, epochs=1, batch_size=64)
                m.fit(x_dummy, x_val=x_dummy[:64])
                mod = m.get_torch_module()
                samp = m.get_sample_input()
                p_info = profile_model(mod, samp, cpu_warmup=30, cpu_runs=150, gpu_warmup=5, gpu_runs=20, cpu_threads=1)
                m_cpu = copy.deepcopy(mod).cpu().eval()
                xb = samp[:1].cpu()
                tracemalloc.start()
                with torch.no_grad():
                    for _ in range(50):
                        _ = m_cpu(xb)
                _, peak_b = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                p_info["cpu_b1_step_ms"] = p_info["cpu_b1_ms"]
                p_info["peak_ram_mb"] = float(peak_b / (1024.0 ** 2))
                p_info["memory_bank_ram_kb"] = 0.0
                prof_all[ds_name]["models"][bname] = p_info

            # Ours v3
            from src.models import build_model_v3
            for mname in ["ConformalLevMamba_v3", "AstuteEditMamba_v3", "AstuteElectraMamba_v3"]:
                m_v3 = build_model_v3(mname, n_channels=n_ch, d_joint=24, n_layers=2).cpu().eval()
                if hasattr(m_v3, "build_bank_from_windows"):
                    m_v3.build_bank_from_windows(torch.randn(256, 32, n_ch), max_entries=256)
                p_info = profile_model(m_v3, x_win, cpu_warmup=30, cpu_runs=150, gpu_warmup=5, gpu_runs=20, cpu_threads=1)
                step_ms = profile_edge_step(m_v3, n_channels=n_ch, warmup=40, runs=200)
                bank_bytes = 0
                if hasattr(m_v3, "memory"):
                    for bname_buf in ("bank_keys", "bank_vals", "bank_times", "bank_valid"):
                        buf = getattr(m_v3.memory, bname_buf, None)
                        if buf is not None:
                            bank_bytes += buf.numel() * buf.element_size()
                tracemalloc.start()
                with torch.no_grad():
                    x_t = torch.randn(1, n_ch)
                    ph, st = None, None
                    for _ in range(50):
                        _, ph, st = m_v3.backbone.step_edge(x_t, prev_h=ph, ssm_states=st)
                _, peak_b = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                p_info["cpu_b1_step_ms"] = float(step_ms)
                p_info["peak_ram_mb"] = float(peak_b / (1024.0 ** 2))
                p_info["memory_bank_ram_kb"] = float(bank_bytes / 1024.0)
                prof_all[ds_name]["models"][mname] = p_info
                print(
                    f"  [{ds_name} C={n_ch}] {mname:22s}: params={p_info['params']:7d}, "
                    f"FLOPs={p_info['flops']/1e6:.2f}M, step={step_ms:.3f}ms, "
                    f"win={p_info['cpu_b1_ms']:.3f}ms, bank={p_info['memory_bank_ram_kb']:.2f}KB, "
                    f"RAM={p_info['peak_ram_mb']:.3f}MB",
                    flush=True,
                )
    finally:
        torch.set_num_threads(prev_threads)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "edge_profile_full.json", "w") as f:
        json.dump(prof_all, f, indent=2)
    print(f"Saved edge profile -> {out_dir / 'edge_profile_full.json'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="all", choices=["all", "lead1", "profile"])
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--out_dir", type=str, default="results/q1")
    args = p.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    out_dir = Path(args.out_dir)
    if args.task in ("all", "lead1"):
        run_lead1_utility(out_dir, seeds)
    if args.task in ("all", "profile"):
        run_edge_profiling(out_dir)


if __name__ == "__main__":
    main()
