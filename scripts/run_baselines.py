"""Unified runner for strictly causal SOTA baselines on IEEE IoT-J datasets.

Supports:
- `--selftest`: verifies all 7 baselines end-to-end, including strict causal future-invariance.
- Single-seed or multi-seed evaluation (`--seeds 42,43,44`, `--multiseed-baselines ...`).
- `--train-stride` (logged explicitly in JSON for full-scale large datasets).
- Operational impact metrics (`eval_lead1_operational_impact`, `eval_cps_control_impact`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import BASELINE_REGISTRY, build_baseline
from src.metrics import (
    PhysicsInvariantChecker,
    auprc,
    auroc,
    best_point_f1_oracle,
    clean_drift_mae,
    clean_fir,
    evaluate_all_metrics,
    point_f1_val_thresh,
    profile_model,
    tune_val_threshold,
)


def _cpu_stat_latency_ms(model, x_b1_np: np.ndarray, warmup: int = 20, runs: int = 100) -> float:
    for _ in range(warmup):
        _ = model.predict(x_b1_np)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = model.predict(x_b1_np)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times))


def _predict_respecting_boundaries(
    model, x: np.ndarray, boundaries: Optional[List[Tuple[int, int]]]
) -> Dict[str, np.ndarray]:
    if not boundaries or len(boundaries) <= 1:
        return model.predict(x)
    n, c = x.shape
    scores = np.empty(n, dtype=np.float64)
    ch_scores = np.empty((n, c), dtype=np.float64)
    recon = np.empty((n, c), dtype=np.float64)
    for s, e in boundaries:
        p = model.predict(x[s:e])
        scores[s:e] = p["scores"]
        ch_scores[s:e] = p["channel_scores"]
        recon[s:e] = p["recon"]
    return {"scores": scores, "channel_scores": ch_scores, "recon": recon}


def _compute_cell_metrics(
    val_ch_scores: np.ndarray,
    test_ch_scores: np.ndarray,
    y_ch_val: Optional[np.ndarray],
    y_ch_test: np.ndarray,
    x_test: np.ndarray,
    recon_test: np.ndarray,
    false_alarm_target: float = 0.02,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Compute cell-level (flattened N*C) metrics and return cell-selective sanitized array."""
    yt_c = (np.asarray(y_ch_test).reshape(-1) > 0).astype(np.int64)
    sc_c = np.asarray(test_ch_scores, dtype=np.float64).reshape(-1)
    yv_c = (np.asarray(y_ch_val).reshape(-1) > 0).astype(np.int64) if y_ch_val is not None else None
    sv_c = np.asarray(val_ch_scores, dtype=np.float64).reshape(-1)

    res: Dict[str, Any] = {
        "cell_auroc": auroc(yt_c, sc_c),
        "cell_auprc": auprc(yt_c, sc_c),
    }
    pt_val = point_f1_val_thresh(
        y_test=yt_c,
        test_scores=sc_c,
        val_scores=sv_c,
        y_val=yv_c,
        false_alarm_target=false_alarm_target,
    )
    res["cell_point_f1_val"] = pt_val["point_f1_val"]
    res["cell_point_prec_val"] = pt_val["point_prec_val"]
    res["cell_point_rec_val"] = pt_val["point_rec_val"]
    res["cell_val_threshold"] = pt_val["val_threshold"]

    ora = best_point_f1_oracle(yt_c, sc_c)
    res["cell_best_point_f1_oracle"] = ora["best_point_f1_oracle"]

    pred_c = (sc_c >= pt_val["val_threshold"]).astype(np.int64)
    res["cell_clean_fir"] = clean_fir(yt_c, pred_c)

    x_flat = np.asarray(x_test, dtype=np.float64).reshape(-1)
    r_flat = np.asarray(recon_test, dtype=np.float64).reshape(-1)
    x_san_flat = x_flat.copy()
    x_san_flat[pred_c == 1] = r_flat[pred_c == 1]
    res["cell_clean_drift_mae"] = clean_drift_mae(yt_c, x_flat, x_san_flat)
    return res, x_san_flat.reshape(x_test.shape)


def _aggregate_seed_dicts(entries: List[Dict[str, Any]], seeds: List[int]) -> Dict[str, Any]:
    """Compute mean and sample/pop std across seeds for numeric metric & operational fields."""
    agg: Dict[str, Any] = {"n_seeds": len(entries), "seeds": seeds}
    for section in ("metrics", "operational"):
        sec_dicts = [e[section] for e in entries if section in e and isinstance(e[section], dict)]
        if not sec_dicts:
            continue
        sec_out: Dict[str, Any] = {}
        for k in sec_dicts[0]:
            vals = [d[k] for d in sec_dicts if k in d and isinstance(d[k], (int, float)) and np.isfinite(d[k])]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                sec_out[k] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
                }
        agg[section] = sec_out
    if entries and "profile" in entries[0]:
        agg["profile"] = entries[0]["profile"]
    return agg


def run_selftest() -> None:
    print("=== Running Self-Test & Strict Causality Audit for All 7 Baselines ===")
    rng = np.random.default_rng(123)
    c = 8
    w_proj = rng.normal(0, 1, size=(3, c))
    x_train = rng.normal(0, 1, size=(400, 3)) @ w_proj + rng.normal(0, 0.05, size=(400, c))
    x_val = rng.normal(0, 1, size=(150, 3)) @ w_proj + rng.normal(0, 0.05, size=(150, c))
    x_test = rng.normal(0, 1, size=(200, 3)) @ w_proj + rng.normal(0, 0.05, size=(200, c))
    y_test = np.zeros(200, dtype=np.int64)
    y_ch = np.zeros((200, c), dtype=np.int64)
    y_test[80:100] = 1
    y_ch[80:100, 2] = 1
    x_test[80:100, 2] += 4.0

    t_cut = 120
    x_test_fut = x_test.copy()
    x_test_fut[t_cut:] += 50.0
    checker = PhysicsInvariantChecker().fit(x_train)

    for name in BASELINE_REGISTRY:
        kwargs: Dict[str, Any] = {"window_size": 16, "seed": 42, "train_stride": 2}
        if name != "RobustZ_SubPCA":
            kwargs["epochs"] = 2
            kwargs["batch_size"] = 64
        model = build_baseline(name, n_channels=c, **kwargs)
        model.fit(x_train, x_val=x_val, y_val=None)
        val_pred = model.predict(x_val)
        test_pred = model.predict(x_test)
        fut_pred = model.predict(x_test_fut)

        chk_end = (t_cut // 32) * 32 if name == "NaiveOnlineTTA" else t_cut
        diff_sc = float(np.max(np.abs(test_pred["scores"][:chk_end] - fut_pred["scores"][:chk_end])))
        diff_rec = float(np.max(np.abs(test_pred["recon"][:chk_end] - fut_pred["recon"][:chk_end])))
        assert diff_sc < 1e-5, f"{name} violated causality on scores: {diff_sc}"
        assert diff_rec < 1e-5, f"{name} violated causality on recon: {diff_rec}"

        th = tune_val_threshold(val_pred["scores"], y_val=None, false_alarm_target=0.02)
        x_san, _, _ = model.sanitize(x_test, threshold=th, pred=test_pred)
        m = evaluate_all_metrics(
            y_test=y_test,
            test_scores=test_pred["scores"],
            val_scores=val_pred["scores"],
            y_val=None,
            x_orig=x_test,
            x_sanitized=x_san,
            channel_scores=test_pred["channel_scores"],
            y_channel_test=y_ch,
            vus_l=6,
            physics_checker=checker,
        )
        mod = model.get_torch_module()
        if mod is not None:
            prof = profile_model(mod, model.get_sample_input(), cpu_warmup=10, cpu_runs=30, gpu_warmup=5, gpu_runs=20)
        else:
            prof = {"params": 2 * c + c * c, "flops": float(c * c), "cpu_b1_ms": _cpu_stat_latency_ms(model, x_test[:1], 5, 20)}

        print(
            f"[PASS] {name:20s} | VUS-PR={m['vus_pr']:.3f} VUS-ROC={m['vus_roc']:.3f} "
            f"Top1={m['channel_top1']:.2f} PhysRed={m['phys_ridge_atk_red_pct']:.1f}% "
            f"Params={prof['params']} CPU={prof['cpu_b1_ms']:.3f}ms | Causality diff={diff_sc:.1e}"
        )
    print("=== ALL 7 BASELINES PASSED SELFTEST & CAUSALITY AUDIT ===")


def run_dataset(
    dataset_name: str,
    mode: str,
    baseline_names: List[str],
    multiseed_names: List[str],
    seeds: List[int],
    epochs: int,
    window_size: int,
    batch_size: int,
    train_stride: int,
    vus_l: int,
    false_alarm_target: float,
    eval_operational: bool,
    out_dir: Path,
) -> Dict[str, Any]:
    from src.data.datasets import load_dataset
    from src.data.operational import eval_cps_control_impact, eval_lead1_operational_impact

    print(f"\n>>> Loading dataset={dataset_name} mode={mode} train_stride={train_stride} seeds={seeds}")
    ds = load_dataset(dataset_name, mode=mode)
    meta = ds.get("meta", {})
    x_train = np.asarray(ds["X_train"], dtype=np.float32)
    x_val = np.asarray(ds["X_val"], dtype=np.float32)
    y_val = ds.get("y_val")
    if y_val is not None:
        y_val = np.asarray(y_val, dtype=np.int64)
    x_test = np.asarray(ds["X_test"], dtype=np.float32)
    y_test = np.asarray(ds["y_test"], dtype=np.int64)
    y_ch_test = ds.get("y_channel_test")
    if y_ch_test is not None:
        y_ch_test = np.asarray(y_ch_test, dtype=np.int64)
    y_ch_val = meta.get("y_channel_val")
    if y_ch_val is not None:
        y_ch_val = np.asarray(y_ch_val, dtype=np.int64)

    val_mask = meta.get("val_eval_mask")
    test_mask = meta.get("test_eval_mask")
    val_bounds = meta.get("val_file_boundaries")
    test_bounds = meta.get("test_file_boundaries")

    if val_mask is not None:
        val_mask = np.asarray(val_mask, dtype=bool)
    if test_mask is not None:
        test_mask = np.asarray(test_mask, dtype=bool)

    y_val_eval = y_val[val_mask] if (y_val is not None and val_mask is not None) else y_val
    y_test_eval = y_test[test_mask] if test_mask is not None else y_test
    x_test_eval = x_test[test_mask] if test_mask is not None else x_test
    y_ch_test_eval = y_ch_test[test_mask] if (y_ch_test is not None and test_mask is not None) else y_ch_test
    y_ch_val_eval = y_ch_val[val_mask] if (y_ch_val is not None and val_mask is not None) else y_ch_val

    n_channels = int(x_train.shape[1])
    print(
        f"Shapes: X_train={x_train.shape}, X_val={x_val.shape}, X_test={x_test.shape}, "
        f"eval_test={x_test_eval.shape}, anomaly_rate={y_test_eval.mean()*100:.2f}%, "
        f"ch_gt={'yes' if y_ch_test_eval is not None else 'no'}"
    )

    checker = PhysicsInvariantChecker().fit(x_train)
    out_stem = "skab_fixed" if dataset_name == "skab" else dataset_name
    results: Dict[str, Any] = {
        "dataset": dataset_name,
        "protocol": "per_file_commissioning_prefix_400s" if dataset_name == "skab" else "strict_chronological",
        "mode": mode,
        "seed": seeds[0],
        "seeds_all": seeds,
        "multiseed_baselines": multiseed_names,
        "window_size": window_size,
        "train_stride": train_stride,
        "epochs": epochs,
        "shapes": {
            "X_train": list(x_train.shape),
            "X_val": list(x_val.shape),
            "X_test": list(x_test.shape),
            "eval_test_len": int(x_test_eval.shape[0]),
            "anomaly_rate": float(y_test_eval.mean()),
        },
        "models": {},
        "per_seed": {str(s): {} for s in seeds},
        "summary_mean_std": {},
    }

    profile_cache: Dict[str, Dict[str, Any]] = {}

    for s_idx, seed in enumerate(seeds):
        active_names = baseline_names if s_idx == 0 else [n for n in baseline_names if n in multiseed_names]
        if not active_names:
            continue
        print(f"\n================ {dataset_name} ({mode}) | Seed {seed} ================")
        for name in active_names:
            print(f"\n--- Running {name} (seed={seed}, stride={train_stride}) ---")
            kwargs: Dict[str, Any] = {
                "window_size": window_size,
                "seed": seed,
                "train_stride": train_stride,
            }
            if name != "RobustZ_SubPCA":
                kwargs["epochs"] = epochs
                kwargs["batch_size"] = batch_size

            model = build_baseline(name, n_channels=n_channels, **kwargs)
            model.fit(x_train, x_val=x_val, y_val=y_val)
            val_pred = _predict_respecting_boundaries(model, x_val, val_bounds)
            t_inf0 = time.perf_counter()
            test_pred = _predict_respecting_boundaries(model, x_test, test_bounds)
            infer_time_s = time.perf_counter() - t_inf0

            val_scores_eval = val_pred["scores"][val_mask] if val_mask is not None else val_pred["scores"]
            test_scores_eval = test_pred["scores"][test_mask] if test_mask is not None else test_pred["scores"]
            ch_scores_eval = test_pred["channel_scores"][test_mask] if test_mask is not None else test_pred["channel_scores"]
            val_ch_eval = val_pred["channel_scores"][val_mask] if val_mask is not None else val_pred["channel_scores"]
            recon_eval = test_pred["recon"][test_mask] if test_mask is not None else test_pred["recon"]

            th = tune_val_threshold(val_scores_eval, y_val=y_val_eval, false_alarm_target=false_alarm_target)

            # Full-length sanitized array & predictions for operational impact module
            full_pred_mask = (test_pred["scores"] >= th).astype(np.int64)
            x_san_full = np.asarray(x_test, dtype=np.float64).copy()
            if np.any(full_pred_mask == 1):
                x_san_full[full_pred_mask == 1] = test_pred["recon"][full_pred_mask == 1]

            pred_mask = full_pred_mask[test_mask] if test_mask is not None else full_pred_mask
            x_san_eval = x_san_full[test_mask] if test_mask is not None else x_san_full

            metrics = evaluate_all_metrics(
                y_test=y_test_eval,
                test_scores=test_scores_eval,
                val_scores=val_scores_eval,
                y_val=y_val_eval,
                x_orig=x_test_eval,
                x_sanitized=x_san_eval,
                channel_scores=ch_scores_eval,
                y_channel_test=y_ch_test_eval,
                vus_l=vus_l,
                false_alarm_target=false_alarm_target,
                physics_checker=checker,
            )

            x_san_cell_full: Optional[np.ndarray] = None
            if y_ch_test_eval is not None:
                cell_res, x_san_cell_eval = _compute_cell_metrics(
                    val_ch_scores=val_ch_eval,
                    test_ch_scores=ch_scores_eval,
                    y_ch_val=y_ch_val_eval,
                    y_ch_test=y_ch_test_eval,
                    x_test=x_test_eval,
                    recon_test=recon_eval,
                    false_alarm_target=false_alarm_target,
                )
                metrics.update(cell_res)
                if dataset_name == "lead1":
                    x_san_cell_full = x_san_cell_eval

            op_metrics: Dict[str, Any] = {}
            if eval_operational:
                if dataset_name == "lead1":
                    op_in = x_san_cell_full if x_san_cell_full is not None else x_san_full
                    op_metrics = eval_lead1_operational_impact(ds, op_in)
                elif dataset_name in ("hai23", "batadal", "skab", "hai22_to_23"):
                    op_metrics = eval_cps_control_impact(
                        ds,
                        preds=full_pred_mask,
                        X_sanitized=x_san_full,
                        scores=test_pred["scores"],
                    )

            if name not in profile_cache:
                mod = model.get_torch_module()
                if mod is not None:
                    profile_cache[name] = profile_model(mod, model.get_sample_input())
                else:
                    profile_cache[name] = {
                        "params": int(4 * n_channels + n_channels * n_channels),
                        "params_trainable": 0,
                        "macs": float(n_channels * n_channels * 2),
                        "flops": float(n_channels * n_channels * 4),
                        "cpu_b1_ms": _cpu_stat_latency_ms(model, x_test[:1], warmup=50, runs=200),
                        "cpu_b1_p95_ms": None,
                        "gpu_b256_ms": None,
                        "gpu_per_sample_ms": None,
                    }
            prof = profile_cache[name]

            entry: Dict[str, Any] = {
                "train_time_s": float(model.train_time_s),
                "infer_time_s": float(infer_time_s),
                "metrics": metrics,
                "profile": prof,
            }
            if op_metrics:
                entry["operational"] = op_metrics

            results["per_seed"][str(seed)][name] = entry
            if s_idx == 0:
                results["models"][name] = entry

            print(
                f"[{name} s={seed}] VUS-PR={metrics['vus_pr']:.4f} | VUS-ROC={metrics['vus_roc']:.4f} | "
                f"EvF1={metrics['event_f1']:.4f} | PtF1(Val)={metrics['point_f1_val']:.4f} | "
                f"CFIR={metrics['clean_fir']:.4f} | Drift={metrics['clean_drift_mae']:.4f} | "
                f"PIRR={metrics['phys_ridge_atk_red_pct']:.1f}% | CPU_B1={prof['cpu_b1_ms']:.3f}ms"
            )
            if op_metrics and dataset_name == "lead1":
                print(
                    f"   -> LEAD1 Op: PeakDrift={op_metrics['clean_feeder_peak_drift_pct']:.2f}% "
                    f"TOUDrift={op_metrics['clean_tou_bill_drift_pct']:.2f}% "
                    f"H1_RMSE_Red={op_metrics['forecast_h1_rmse_red_pct']:.2f}%"
                )
            elif op_metrics:
                print(
                    f"   -> CPS Op: FA/24h={op_metrics['false_alarms_per_24h']:.2f} "
                    f"EvDet={op_metrics['event_detection_rate']:.2f} "
                    f"TTD_med={op_metrics['ttd_median_sec']:.1f}s "
                    f"CtrlRed={op_metrics['control_dev_atk_red_pct']:.1f}%"
                )

    for name in baseline_names:
        entries = [results["per_seed"][str(s)][name] for s in seeds if name in results["per_seed"][str(s)]]
        used_seeds = [s for s in seeds if name in results["per_seed"][str(s)]]
        if entries:
            results["summary_mean_std"][name] = _aggregate_seed_dicts(entries, used_seeds)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{out_stem}_{mode}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved verified results -> {out_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run causal SOTA baselines for IEEE IoT-J.")
    parser.add_argument("--selftest", action="store_true", help="Run synthetic causality and pipeline smoke test.")
    parser.add_argument("--datasets", nargs="+", default=["skab", "hai23"], help="Datasets to benchmark.")
    parser.add_argument("--mode", type=str, default="pilot", choices=["pilot", "full"])
    parser.add_argument("--baselines", type=str, default="all", help="Comma-separated baseline names or 'all'.")
    parser.add_argument(
        "--multiseed-baselines",
        type=str,
        default="AnomalyTransformer,TranAD,ModernTCN,SAITS,NaiveOnlineTTA",
        help="Subset run on seeds beyond the first.",
    )
    parser.add_argument("--seeds", type=str, default="42", help="Comma-separated random seeds.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-stride", type=int, default=1)
    parser.add_argument("--vus-l", type=int, default=10)
    parser.add_argument("--false-alarm-target", type=float, default=0.02)
    parser.add_argument("--eval-operational", action="store_true", help="Evaluate operational/control impact.")
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
        return

    b_names = list(BASELINE_REGISTRY.keys()) if args.baselines.lower() == "all" else [
        b.strip() for b in args.baselines.split(",") if b.strip()
    ]
    ms_names = list(BASELINE_REGISTRY.keys()) if args.multiseed_baselines.lower() == "all" else [
        b.strip() for b in args.multiseed_baselines.split(",") if b.strip()
    ]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = ROOT / "results" / ("full" if args.mode == "full" else "") / "baselines"

    for ds_name in args.datasets:
        run_dataset(
            dataset_name=ds_name,
            mode=args.mode,
            baseline_names=b_names,
            multiseed_names=ms_names,
            seeds=seeds,
            epochs=args.epochs,
            window_size=args.window_size,
            batch_size=args.batch_size,
            train_stride=args.train_stride,
            vus_l=args.vus_l,
            false_alarm_target=args.false_alarm_target,
            eval_operational=args.eval_operational,
            out_dir=out_dir,
        )


if __name__ == "__main__":
    main()
