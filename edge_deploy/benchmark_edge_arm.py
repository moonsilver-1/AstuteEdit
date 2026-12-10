"""Edge Deployment Benchmark for ARM (Raspberry Pi 5B, NVIDIA Jetson Orin Nano) & x86/Windows CPU.

Runs strictly single-threaded (`torch.set_num_threads(1)`) under
`torch.inference_mode()` + `torch.jit.trace` / `torch.jit.freeze` to measure:
  1. Nominal (g_t = 0) and Attack-State WCET (g_t = 1) per-step latency
     (mean, P95, P99, max in ms) using the exported AstuteEdit-Mamba bundles
     (with automatic cross-version local TorchScript re-tracing fallback).
  2. End-to-end stateful Online CRC tick latency via `AstuteEdgeDeployer`.
  3. Peak RSS memory delta & total RSS (via `psutil`) + Python activation RAM
     (via `tracemalloc`) + Bank RAM.
  4. Horizon scaling across L in {32, 64, 128, 256, 512} against baselines
     (`SAITS`, `AnomalyTransformer`, `TranAD`, `ModernTCN`, `GDN`).
  5. Real board-level power (W), energy per tick (mJ/tick), and thermal
     stability on Jetson Orin Nano (INA3221 sysfs) & Raspberry Pi 5B (PMIC ADC).
  6. Edge zero-backprop closed-form commissioning latency (scaler + Ridge
     invariant + episodic bank + conformal calibration).
  7. Optional Jetson CUDA GPU FP32 comparison (auto-enabled on Jetson when CUDA
     is available, or toggled via `--cuda-mode on|off`).

Saves verified measurements to `edge_deploy/edge_benchmark_results.json`
(or `edge_deploy/results/edge_benchmark_<board_tag>.json` with `--output auto`).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edge_deploy.edge_runtime import (
    AstuteEdgeDeployer,
    AttackWCETEdgeStep,
    NominalEdgeStep,
    load_checkpoint_compat,
    trace_edge_bundles,
)
from edge_deploy.hw_telemetry import (
    detect_hardware_profile,
    detect_power_sensor,
    measure_idle_telemetry,
    measure_sustained_power_and_energy,
    read_soc_temperature_c,
)
from src.baselines import build_baseline
from src.models.models_v3 import build_model_v3, make_causal_windows


def _bench_fn(
    fn: Any,
    args: tuple,
    warmup: int = 40,
    runs: int = 200,
    sync_fn: Optional[Callable[[], None]] = None,
) -> Dict[str, float]:
    for _ in range(warmup):
        _ = fn(*args)
    if sync_fn is not None:
        sync_fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = fn(*args)
        if sync_fn is not None:
            sync_fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def _measure_act_ram_kb(fn: Any, args: tuple) -> float:
    _ = fn(*args)
    tracemalloc.start()
    _ = fn(*args)
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return float(peak_b / 1024.0)


def _get_rss_mb() -> Optional[float]:
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0))
    except Exception:
        return None


def _profile_flops(mod: torch.nn.Module, args: tuple) -> Optional[float]:
    try:
        from thop import profile as thop_profile

        macs, _ = thop_profile(copy.deepcopy(mod), inputs=args, verbose=False)
        return float(macs * 2.0)
    except Exception:
        return None


def _verify_edge_parity(
    mod: torch.nn.Module,
    nom_jit: torch.jit.ScriptModule,
    wcet_jit: torch.jit.ScriptModule,
    n_channels: int,
    d_joint: int,
    n_ticks: int = 5,
) -> Dict[str, float]:
    """Verify bit-identical / <=1e-4 parity between eager backbone.step_edge,
    eager edge wrappers, and frozen TorchScript O(1) bundles.
    """
    mod.eval()
    nom_ref = NominalEdgeStep(mod).cpu().eval()
    wcet_ref = AttackWCETEdgeStep(mod).cpu().eval()

    prev_h = torch.zeros(1, d_joint)
    h0 = torch.zeros(1, d_joint * 2)
    cb0 = torch.zeros(1, d_joint * 2, 3)
    h1 = torch.zeros(1, d_joint * 2)
    cb1 = torch.zeros(1, d_joint * 2, 3)

    e_prev_h = prev_h.clone()
    e_states = [(h0.clone(), cb0.clone()), (h1.clone(), cb1.clone())]

    max_diff_step_edge_phys = 0.0
    max_diff_step_edge_h = 0.0
    max_diff_nom_jit = 0.0
    max_diff_wcet_jit = 0.0

    rng = torch.Generator().manual_seed(123)
    with torch.inference_mode():
        for t in range(n_ticks):
            x_t = torch.randn(1, n_channels, generator=rng)
            qt = torch.tensor([[float(1000 + t)]], dtype=torch.float32)
            mask_atk = torch.ones(1, n_channels)
            mask_atk[0, : max(1, min(4, n_channels // 2))] = 0.0

            e_out, e_h, e_states = mod.backbone.step_edge(x_t, prev_h=e_prev_h, ssm_states=e_states)
            e_prev_h = e_h

            ref_o = nom_ref(x_t, prev_h, h0, cb0, h1, cb1, qt)
            jit_o = nom_jit(x_t, prev_h, h0, cb0, h1, cb1, qt)

            max_diff_step_edge_phys = max(max_diff_step_edge_phys, float((e_out["x_phys"] - jit_o[1]).abs().max().item()))
            max_diff_step_edge_h = max(max_diff_step_edge_h, float((e_h - jit_o[3]).abs().max().item()))
            max_diff_nom_jit = max(max_diff_nom_jit, float((ref_o[0] - jit_o[0]).abs().max().item()))

            w_ref = wcet_ref(x_t, mask_atk, prev_h, h0, cb0, h1, cb1, qt)
            w_jit = wcet_jit(x_t, mask_atk, prev_h, h0, cb0, h1, cb1, qt)
            max_diff_wcet_jit = max(max_diff_wcet_jit, float((w_ref[0] - w_jit[0]).abs().max().item()))

            prev_h, h0, cb0, h1, cb1 = jit_o[3], jit_o[4], jit_o[5], jit_o[6], jit_o[7]

    assert max_diff_step_edge_phys < 1e-4, f"step_edge x_phys parity mismatch: {max_diff_step_edge_phys}"
    assert max_diff_step_edge_h < 1e-4, f"step_edge hidden parity mismatch: {max_diff_step_edge_h}"
    assert max_diff_nom_jit < 1e-4, f"Nominal JIT parity mismatch: {max_diff_nom_jit}"
    assert max_diff_wcet_jit < 1e-4, f"WCET JIT parity mismatch: {max_diff_wcet_jit}"
    return {
        "step_edge_phys_max_diff": max_diff_step_edge_phys,
        "step_edge_h_max_diff": max_diff_step_edge_h,
        "nom_jit_max_diff": max_diff_nom_jit,
        "wcet_jit_max_diff": max_diff_wcet_jit,
    }


def _benchmark_closed_form_commissioning(
    mod: torch.nn.Module,
    n_channels: int,
    comm_steps: int = 5000,
) -> Dict[str, float]:
    """Measure edge CPU wall-clock time for zero-backprop closed-form commissioning
    (matching the HAI-22->23 Wound-3 protocol: robust scaler + zero-diagonal Ridge
    invariant + episodic bank + upper-tail calibration + conformal quantile scoring).
    """
    m_copy = copy.deepcopy(mod).cpu().eval()
    rng = np.random.default_rng(42)
    x_raw = rng.standard_normal((comm_steps, n_channels)).astype(np.float32)

    t0 = time.perf_counter()
    med_c = np.median(x_raw, axis=0)
    iqr_c = np.percentile(x_raw, 75, axis=0) - np.percentile(x_raw, 25, axis=0)
    std_c = np.std(x_raw, axis=0)
    sc_c = np.where(iqr_c > 0.1, iqr_c, np.where(std_c > 0.1, std_c, 1.0))
    sc_c = np.clip(sc_c, 0.25, 4.0)
    x_comm = ((x_raw - med_c) / sc_c).astype(np.float32)
    t_scaler = time.perf_counter() - t0

    t1 = time.perf_counter()
    m_copy.backbone.init_linear_invariant(x_comm, ridge_alpha=1.0)
    t_ridge = time.perf_counter() - t1

    t2 = time.perf_counter()
    cwins = make_causal_windows(x_comm, window_len=32)
    m_copy.build_bank_from_windows(cwins, max_entries=256)
    t_bank = time.perf_counter() - t2

    t3 = time.perf_counter()
    m_copy.fit_channel_calibration(cwins, batch_size=256)
    _ = m_copy.predict_windows(cwins, batch_size=256, causal_center_win=512)
    t_calib = time.perf_counter() - t3

    return {
        "comm_steps": int(comm_steps),
        "scaler_s": float(t_scaler),
        "ridge_s": float(t_ridge),
        "scaler_plus_ridge_s": float(t_scaler + t_ridge),
        "bank_s": float(t_bank),
        "calibration_s": float(t_calib),
        "total_s": float(t_scaler + t_ridge + t_bank + t_calib),
    }


def _benchmark_cuda_comparison(
    mod: torch.nn.Module,
    n_channels: int,
    d_joint: int,
    horizons: List[int],
    runs: int,
    run_baselines: bool,
    power_reader: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
    idle_power_w: Optional[float] = None,
    power_duration: float = 3.5,
) -> Dict[str, Any]:
    """Profile FP32 CUDA GPU execution on Jetson Orin Nano (or CUDA host) for direct
    ARM CPU vs CUDA GPU latency & energy comparison.
    """
    dev = torch.device("cuda")
    sync_cuda = torch.cuda.synchronize
    mod_cuda = copy.deepcopy(mod).to(dev).eval()
    nom_jit, wcet_jit = trace_edge_bundles(mod_cuda, n_channels=n_channels, d_joint=d_joint, device="cuda")

    x_t = torch.randn(1, n_channels, device=dev)
    mask_atk = torch.ones(1, n_channels, device=dev)
    mask_atk[0, : max(1, min(4, n_channels // 2))] = 0.0
    prev_h = torch.zeros(1, d_joint, device=dev)
    h0 = torch.zeros(1, d_joint * 2, device=dev)
    cb0 = torch.zeros(1, d_joint * 2, 3, device=dev)
    h1 = torch.zeros(1, d_joint * 2, device=dev)
    cb1 = torch.zeros(1, d_joint * 2, 3, device=dev)
    qt = torch.tensor([[1000.0]], dtype=torch.float32, device=dev)

    nom_args = (x_t, prev_h, h0, cb0, h1, cb1, qt)
    wcet_args = (x_t, mask_atk, prev_h, h0, cb0, h1, cb1, qt)

    with torch.inference_mode():
        nom_lat = _bench_fn(nom_jit, nom_args, warmup=40, runs=runs, sync_fn=sync_cuda)
        wcet_lat = _bench_fn(wcet_jit, wcet_args, warmup=40, runs=runs, sync_fn=sync_cuda)
        nom_pwr = measure_sustained_power_and_energy(
            nom_jit, nom_args, power_reader, idle_power_w=idle_power_w, duration_s=power_duration, sync_fn=sync_cuda
        )
        wcet_pwr = measure_sustained_power_and_energy(
            wcet_jit, wcet_args, power_reader, idle_power_w=idle_power_w, duration_s=power_duration, sync_fn=sync_cuda
        )

    out: Dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "astute_nominal_jit": nom_lat,
        "astute_wcet_jit": wcet_lat,
        "power_nominal": nom_pwr,
        "power_wcet": wcet_pwr,
        "horizon_scaling": {
            "AstuteEdit_Nominal": {str(L): nom_lat for L in horizons},
            "AstuteEdit_WCET": {str(L): wcet_lat for L in horizons},
        },
    }

    if run_baselines:
        b_models = ["SAITS", "AnomalyTransformer", "TranAD", "ModernTCN", "GDN"]
        for bname in b_models:
            out["horizon_scaling"][bname] = {}
        with torch.inference_mode():
            for L in horizons:
                xb = torch.randn(1, L, n_channels, device=dev)
                runs_l = runs if L <= 64 else max(50, runs // 2)
                for bname in b_models:
                    bm = build_baseline(bname, n_channels=n_channels, window_size=L, device="cuda").get_torch_module().to(dev).eval()
                    tr_b = torch.jit.freeze(torch.jit.trace(bm, (xb,), check_trace=False))
                    jit_res = _bench_fn(tr_b, (xb,), warmup=20, runs=runs_l, sync_fn=sync_cuda)
                    entry: Dict[str, Any] = {**jit_res}
                    if power_reader is not None and L in (horizons[0], horizons[-1]):
                        entry["power"] = measure_sustained_power_and_energy(
                            tr_b, (xb,), power_reader, idle_power_w=idle_power_w, duration_s=power_duration, sync_fn=sync_cuda
                        )
                    out["horizon_scaling"][bname][str(L)] = entry
    return out


def _print_markdown_and_latex_tables(results: Dict[str, Any], horizons: List[int], include_latex: bool = False) -> None:
    ds_map = results["datasets"]
    has_power = any(r.get("power_nominal", {}).get("available") for r in ds_map.values())

    print("\n### Edge Inference Summary (1-Thread CPU, TorchScript Frozen)")
    if has_power:
        print(
            "| Dataset | C | Nom Mean (ms) | Nom P99 (ms) | WCET Mean (ms) | WCET P99 (ms) | "
            "E2E CRC (ms) | Nom Power (W) | Nom Energy (mJ/tick) | WCET Energy (mJ/tick) | "
            "Comm Ridge (s) | Peak RSS (MB) |"
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    else:
        print(
            "| Dataset | C | Nom Mean (ms) | Nom P95 (ms) | Nom P99 (ms) | WCET Mean (ms) | "
            "WCET P99 (ms) | E2E CRC (ms) | Comm Ridge (s) | Peak RSS (MB) | Bank (KB) | step_edge Diff |"
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for ds, r in ds_map.items():
        n = r["astute_nominal_jit"]
        w = r["astute_wcet_jit"]
        e2e = r["astute_e2e_crc_step"]["mean_ms"] if r.get("astute_e2e_crc_step") else float("nan")
        rss = r["process_rss_mb"] if r.get("process_rss_mb") is not None else float("nan")
        pdiff = r.get("parity_check", {}).get("step_edge_h_max_diff", 0.0)
        comm_r = (r.get("commissioning_cpu") or {}).get("scaler_plus_ridge_s", float("nan"))
        if has_power:
            pn = r.get("power_nominal", {})
            pw = r.get("power_wcet", {})
            p_w = pn.get("power_total_mean_w", float("nan"))
            e_n = pn.get("energy_total_mj_per_tick", float("nan"))
            e_w = pw.get("energy_total_mj_per_tick", float("nan"))
            print(
                f"| {ds} | {r['n_channels']} | {n['mean_ms']:.3f} | {n['p99_ms']:.3f} | "
                f"{w['mean_ms']:.3f} | {w['p99_ms']:.3f} | {e2e:.3f} | {p_w:.2f} | "
                f"{e_n:.3f} | {e_w:.3f} | {comm_r:.3f} | {rss:.1f} |"
            )
        else:
            print(
                f"| {ds} | {r['n_channels']} | {n['mean_ms']:.3f} | {n['p95_ms']:.3f} | {n['p99_ms']:.3f} | "
                f"{w['mean_ms']:.3f} | {w['p99_ms']:.3f} | {e2e:.3f} | {comm_r:.3f} | {rss:.1f} | "
                f"{r['bank_ram_kb']:.1f} | {pdiff:.1e} |"
            )

    first_ds = next((r for r in ds_map.values() if len(r.get("horizon_scaling", {})) > 2), None)
    if first_ds is not None:
        print(f"\n### Horizon Scaling Latency (ms, C={first_ds['n_channels']}, 1-Thread CPU)")
        hdr = " | ".join(f"L={L}" for L in horizons)
        sep = " | ".join("---:" for _ in horizons)
        print(f"| Model | {hdr} |")
        print(f"| :--- | {sep} |")
        for mname, hdict in first_ds["horizon_scaling"].items():
            vals = " | ".join(f"{hdict[str(L)]['mean_ms']:.2f}" for L in horizons)
            print(f"| {mname} | {vals} |")

    if include_latex:
        print("\n% --- LaTeX Edge Summary Table ---")
        if has_power:
            print(r"\begin{tabular}{lcccccccc}")
            print(r"\toprule")
            print(
                r"Dataset & $C$ & Nom.\ (ms) & WCET (ms) & P99 (ms) & Power (W) & "
                r"Energy (mJ/tick) & Comm.\ (s) & Bank (KB) \\"
            )
            print(r"\midrule")
            for ds, r in ds_map.items():
                n = r["astute_nominal_jit"]
                w = r["astute_wcet_jit"]
                pn = r.get("power_nominal", {})
                p_w = pn.get("power_total_mean_w", 0.0)
                e_n = pn.get("energy_total_mj_per_tick", 0.0)
                comm_r = (r.get("commissioning_cpu") or {}).get("scaler_plus_ridge_s", 0.0)
                print(
                    f"{ds} & {r['n_channels']} & {n['mean_ms']:.3f} & {w['mean_ms']:.3f} & "
                    f"{w['p99_ms']:.3f} & {p_w:.2f} & {e_n:.3f} & {comm_r:.3f} & {r['bank_ram_kb']:.1f} \\\\"
                )
        else:
            print(r"\begin{tabular}{lccccccc}")
            print(r"\toprule")
            print(r"Dataset & $C$ & Nom.\ Mean (ms) & Nom.\ P99 (ms) & WCET Mean (ms) & WCET P99 (ms) & RSS (MB) & Bank (KB) \\")
            print(r"\midrule")
            for ds, r in ds_map.items():
                n = r["astute_nominal_jit"]
                w = r["astute_wcet_jit"]
                rss = r["process_rss_mb"] if r.get("process_rss_mb") is not None else 0.0
                print(
                    f"{ds} & {r['n_channels']} & {n['mean_ms']:.3f} & {n['p99_ms']:.3f} & "
                    f"{w['mean_ms']:.3f} & {w['p99_ms']:.3f} & {rss:.1f} & {r['bank_ram_kb']:.1f} \\\\"
                )
        print(r"\bottomrule")
        print(r"\end{tabular}")


def benchmark_dataset(
    ds_name: str,
    ckpt_dir: Path,
    horizons: List[int],
    runs: int = 200,
    run_baselines: bool = True,
    retrace_local: bool = False,
    power_reader: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
    idle_power_w: Optional[float] = None,
    power_duration: float = 3.5,
    commissioning_steps: int = 5000,
    skip_commissioning: bool = False,
    include_cuda: bool = False,
) -> Dict[str, Any]:
    ckpt_path = ckpt_dir / f"astute_edit_{ds_name}.pt"
    nom_jit_path = ckpt_dir / f"astute_edit_{ds_name}_nom_jit.pt"
    wcet_jit_path = ckpt_dir / f"astute_edit_{ds_name}_wcet_jit.pt"
    cfg_path = ckpt_dir / f"astute_edit_{ds_name}_config.json"

    jit_source = "pre_exported"
    if ckpt_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        ckpt = load_checkpoint_compat(ckpt_path, map_location="cpu")
        n_channels = int(ckpt["n_channels"])
        d_joint = int(ckpt.get("d_joint", 24))

        mod = build_model_v3(
            "AstuteEditMamba_v3",
            n_channels=n_channels,
            d_joint=d_joint,
            n_layers=int(ckpt.get("n_layers", 2)),
            bank_size=int(ckpt.get("bank_size", 256)),
            top_k=int(ckpt.get("top_k", 7)),
            trim_beta=float(ckpt.get("trim_beta", 0.30)),
        ).cpu().eval()
        mod.load_state_dict(ckpt["model_state_dict"])

        params_ast = int(cfg.get("params", sum(p.numel() for p in mod.parameters())))
        bank_kb = float(
            cfg.get(
                "bank_ram_kb",
                (mod.memory.bank_keys.numel() + mod.memory.bank_vals.numel() + mod.memory.bank_times.numel()) * 4 / 1024.0,
            )
        )
        flops_nom = cfg.get("flops_nominal")
        flops_wcet = cfg.get("flops_wcet")

        nom_jit = None
        wcet_jit = None
        if (not retrace_local) and nom_jit_path.exists() and wcet_jit_path.exists():
            try:
                nom_jit = torch.jit.load(str(nom_jit_path), map_location="cpu").eval()
                wcet_jit = torch.jit.load(str(wcet_jit_path), map_location="cpu").eval()
            except Exception as exc:
                print(
                    f"  [{ds_name}] Pre-exported TorchScript failed to load on PyTorch {torch.__version__} "
                    f"({exc}); re-tracing locally..."
                )
        if nom_jit is None or wcet_jit is None:
            nom_jit, wcet_jit = trace_edge_bundles(mod, n_channels=n_channels, d_joint=d_joint, device="cpu")
            jit_source = "local_retrace"

        deployer = AstuteEdgeDeployer(
            ckpt_path,
            nom_jit_path if jit_source == "pre_exported" else None,
            wcet_jit_path if jit_source == "pre_exported" else None,
            num_threads=1,
            retrace_local=(jit_source == "local_retrace"),
        )
    else:
        n_channels = {"hai23": 86, "batadal": 43, "lead1": 84, "skab": 8}[ds_name]
        d_joint = 24
        mod = build_model_v3("AstuteEditMamba_v3", n_channels=n_channels, d_joint=d_joint, n_layers=2).cpu().eval()
        x_fake = np.random.randn(320, n_channels).astype(np.float32)
        mod.backbone.init_linear_invariant(x_fake, ridge_alpha=1.0)
        mod.build_bank_from_windows(make_causal_windows(x_fake, 32), max_entries=256)
        params_ast = int(sum(p.numel() for p in mod.parameters()))
        bank_kb = float((mod.memory.bank_keys.numel() + mod.memory.bank_vals.numel() + mod.memory.bank_times.numel()) * 4 / 1024.0)
        nom_w = NominalEdgeStep(mod).eval()
        wcet_w = AttackWCETEdgeStep(mod).eval()
        x_t0 = torch.randn(1, n_channels)
        mask0 = torch.ones(1, n_channels)
        mask0[0, : max(1, min(4, n_channels // 2))] = 0.0
        n_args = (x_t0, torch.zeros(1, d_joint), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.tensor([[1000.0]]))
        w_args = (x_t0, mask0, torch.zeros(1, d_joint), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.zeros(1, 48), torch.zeros(1, 48, 3), torch.tensor([[1000.0]]))
        flops_nom = _profile_flops(nom_w, n_args)
        flops_wcet = _profile_flops(wcet_w, w_args)
        nom_jit, wcet_jit = trace_edge_bundles(mod, n_channels=n_channels, d_joint=d_joint, device="cpu")
        jit_source = "synthetic_retrace"
        deployer = None

    parity = _verify_edge_parity(mod, nom_jit, wcet_jit, n_channels=n_channels, d_joint=d_joint)

    x_t = torch.randn(1, n_channels)
    mask_atk = torch.ones(1, n_channels)
    mask_atk[0, : max(1, min(4, n_channels // 2))] = 0.0
    prev_h = torch.zeros(1, d_joint)
    h0 = torch.zeros(1, d_joint * 2)
    cb0 = torch.zeros(1, d_joint * 2, 3)
    h1 = torch.zeros(1, d_joint * 2)
    cb1 = torch.zeros(1, d_joint * 2, 3)
    qt = torch.tensor([[1000.0]], dtype=torch.float32)

    nom_args = (x_t, prev_h, h0, cb0, h1, cb1, qt)
    wcet_args = (x_t, mask_atk, prev_h, h0, cb0, h1, cb1, qt)

    rss_before = _get_rss_mb()
    with torch.inference_mode():
        nom_lat = _bench_fn(nom_jit, nom_args, warmup=40, runs=runs)
        wcet_lat = _bench_fn(wcet_jit, wcet_args, warmup=40, runs=runs)
        act_nom_kb = _measure_act_ram_kb(nom_jit, nom_args)
        act_wcet_kb = _measure_act_ram_kb(wcet_jit, wcet_args)

        e2e_lat = None
        e2e_pwr: Dict[str, Any] = {"available": False}
        if deployer is not None:
            sample_np = np.random.randn(n_channels).astype(np.float32)
            e2e_lat = _bench_fn(lambda arr: deployer.step(arr, update_crc=True), (sample_np,), warmup=30, runs=runs)
            e2e_pwr = measure_sustained_power_and_energy(
                lambda arr: deployer.step(arr, update_crc=True),
                (sample_np,),
                power_reader,
                idle_power_w=idle_power_w,
                duration_s=power_duration,
            )

        nom_pwr = measure_sustained_power_and_energy(
            nom_jit, nom_args, power_reader, idle_power_w=idle_power_w, duration_s=power_duration
        )
        wcet_pwr = measure_sustained_power_and_energy(
            wcet_jit, wcet_args, power_reader, idle_power_w=idle_power_w, duration_s=power_duration
        )
    rss_after = _get_rss_mb()

    comm_res = None
    if not skip_commissioning:
        comm_res = _benchmark_closed_form_commissioning(mod, n_channels=n_channels, comm_steps=commissioning_steps)

    out: Dict[str, Any] = {
        "dataset": ds_name,
        "n_channels": n_channels,
        "jit_source": jit_source,
        "params": params_ast,
        "flops_nominal": flops_nom,
        "flops_wcet": flops_wcet,
        "bank_ram_kb": bank_kb,
        "act_ram_nom_kb": act_nom_kb,
        "act_ram_wcet_kb": act_wcet_kb,
        "process_rss_mb": rss_after,
        "process_rss_delta_mb": None if (rss_before is None or rss_after is None) else max(0.0, rss_after - rss_before),
        "parity_check": parity,
        "astute_nominal_jit": nom_lat,
        "astute_wcet_jit": wcet_lat,
        "astute_e2e_crc_step": e2e_lat,
        "power_nominal": nom_pwr,
        "power_wcet": wcet_pwr,
        "power_e2e_crc": e2e_pwr,
        "commissioning_cpu": comm_res,
        "horizon_scaling": {
            "AstuteEdit_Nominal": {
                str(L): {
                    **nom_lat,
                    "flops": flops_nom,
                    "act_ram_kb": act_nom_kb,
                    "bank_ram_kb": bank_kb,
                    "power": nom_pwr if L in (horizons[0], horizons[-1]) else None,
                }
                for L in horizons
            },
            "AstuteEdit_WCET": {
                str(L): {
                    **wcet_lat,
                    "flops": flops_wcet,
                    "act_ram_kb": act_wcet_kb,
                    "bank_ram_kb": bank_kb,
                    "power": wcet_pwr if L in (horizons[0], horizons[-1]) else None,
                }
                for L in horizons
            },
        },
    }

    if run_baselines:
        b_models = ["SAITS", "AnomalyTransformer", "TranAD", "ModernTCN", "GDN"]
        for bname in b_models:
            out["horizon_scaling"][bname] = {}
        with torch.inference_mode():
            for L in horizons:
                xb = torch.randn(1, L, n_channels)
                runs_l = runs if L <= 64 else (max(50, runs // 2) if L <= 256 else max(30, runs // 3))
                for bname in b_models:
                    bm = build_baseline(bname, n_channels=n_channels, window_size=L, device="cpu").get_torch_module().cpu().eval()
                    p_cnt = int(sum(p.numel() for p in bm.parameters()))
                    flops_b = _profile_flops(bm, (xb,))
                    tr_b = torch.jit.freeze(torch.jit.trace(bm, (xb,), check_trace=False))
                    jit_res = _bench_fn(tr_b, (xb,), warmup=20, runs=runs_l)
                    ram_b_kb = _measure_act_ram_kb(tr_b, (xb,))
                    entry: Dict[str, Any] = {
                        **jit_res,
                        "params": p_cnt,
                        "flops": flops_b,
                        "act_ram_kb": ram_b_kb,
                    }
                    if power_reader is not None and L in (horizons[0], horizons[-1]):
                        entry["power"] = measure_sustained_power_and_energy(
                            tr_b, (xb,), power_reader, idle_power_w=idle_power_w, duration_s=power_duration
                        )
                    out["horizon_scaling"][bname][str(L)] = entry

    if include_cuda and torch.cuda.is_available():
        out["cuda_fp32"] = _benchmark_cuda_comparison(
            mod,
            n_channels=n_channels,
            d_joint=d_joint,
            horizons=horizons,
            runs=runs,
            run_baselines=run_baselines,
            power_reader=power_reader,
            idle_power_w=idle_power_w,
            power_duration=power_duration,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-thread edge CPU/ARM/Jetson benchmark for AstuteEdit-Mamba.")
    parser.add_argument("--checkpoint-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--datasets", type=str, default="hai23", help="Comma-separated: hai23,batadal,lead1,skab")
    parser.add_argument("--horizons", type=str, default="32,64,128,256,512")
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--retrace-local", action="store_true", help="Always trace TorchScript bundles locally on the target board.")
    parser.add_argument("--skip-power", action="store_true", help="Disable board-level power/energy sampling.")
    parser.add_argument("--power-duration", type=float, default=3.5, help="Sustained sampling window (s) for power/energy measurement.")
    parser.add_argument("--commissioning-steps", type=int, default=5000, help="Clean startup window length for closed-form commissioning benchmark.")
    parser.add_argument("--skip-commissioning", action="store_true", help="Skip edge closed-form commissioning timing.")
    parser.add_argument(
        "--cuda-mode",
        type=str,
        choices=["auto", "on", "off"],
        default="auto",
        help="Run additional CUDA FP32 comparison (`auto` enables on Jetson boards with CUDA).",
    )
    parser.add_argument("--latex", action="store_true", help="Also print LaTeX table snippet.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "edge_deploy" / "edge_benchmark_results.json"),
        help="Output JSON path, or `auto` -> edge_deploy/results/edge_benchmark_<board_tag>.json",
    )
    args = parser.parse_args()

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        hw_info = detect_hardware_profile()
        ds_list = [s.strip() for s in args.datasets.split(",") if s.strip()]
        horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
        ckpt_dir = Path(args.checkpoint_dir)

        power_source, power_reader = (None, None) if args.skip_power else detect_power_sensor()
        idle_telemetry: Dict[str, Any] = {"available": False, "source": None}
        idle_power_w: Optional[float] = None
        if power_reader is not None:
            print(f"Detected board power sensor: {power_source}. Sampling 3.0s idle baseline...")
            idle_telemetry = measure_idle_telemetry(power_reader, duration_s=3.0)
            idle_power_w = idle_telemetry.get("power_total_mean_w")
            if idle_power_w is not None:
                print(f"  Idle Power: {idle_power_w:.2f} W | Idle Temp: {idle_telemetry.get('temp_mean_c', float('nan')):.1f} C")

        use_cuda = (
            (args.cuda_mode == "on" and torch.cuda.is_available())
            or (args.cuda_mode == "auto" and hw_info["board_tag"].startswith("jetson") and torch.cuda.is_available())
        )

        temp_start_c = read_soc_temperature_c()
        results: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "platform": hw_info,
            "threads": 1,
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_benchmarked": bool(use_cuda),
            "runtime": "torch.inference_mode + torch.jit.trace + torch.jit.freeze",
            "power_sensor": power_source,
            "idle_telemetry": idle_telemetry,
            "temp_start_c": temp_start_c,
            "datasets": {},
        }
        print(
            f"Edge Benchmark | Board: {hw_info['board_model']} [{hw_info['board_tag']}] "
            f"({hw_info['arch']}, {hw_info['os']}, RAM={hw_info['ram_total_gb']}GB) | "
            f"PyTorch={torch.__version__} | threads=1 | CUDA_bench={use_cuda}"
        )
        for i, ds in enumerate(ds_list):
            do_base = (not args.skip_baselines) and (i == 0)
            res = benchmark_dataset(
                ds,
                ckpt_dir=ckpt_dir,
                horizons=horizons,
                runs=args.runs,
                run_baselines=do_base,
                retrace_local=args.retrace_local,
                power_reader=power_reader,
                idle_power_w=idle_power_w,
                power_duration=args.power_duration,
                commissioning_steps=args.commissioning_steps,
                skip_commissioning=args.skip_commissioning,
                include_cuda=False,
            )
            results["datasets"][ds] = res
            n_lat = res["astute_nominal_jit"]
            w_lat = res["astute_wcet_jit"]
            pwr_str = ""
            if res["power_nominal"].get("available"):
                pwr_str = (
                    f" | P_nom={res['power_nominal']['power_total_mean_w']:.2f}W "
                    f"({res['power_nominal']['energy_total_mj_per_tick']:.3f}mJ/tick)"
                )
            comm_str = ""
            if res.get("commissioning_cpu"):
                comm_str = f" | Comm={res['commissioning_cpu']['scaler_plus_ridge_s']:.3f}s (full {res['commissioning_cpu']['total_s']:.3f}s)"
            print(
                f"  [{ds:7s} C={res['n_channels']:2d}] Nom(g=0): mean={n_lat['mean_ms']:.3f}ms "
                f"P95={n_lat['p95_ms']:.3f}ms P99={n_lat['p99_ms']:.3f}ms max={n_lat['max_ms']:.3f}ms | "
                f"WCET(g=1): mean={w_lat['mean_ms']:.3f}ms P99={w_lat['p99_ms']:.3f}ms | "
                f"RSS={res['process_rss_mb']:.1f}MB Bank={res['bank_ram_kb']:.1f}KB{pwr_str}{comm_str}"
            )
            if do_base:
                print(f"  Horizon Scaling (L={horizons}, C={res['n_channels']}):")
                for mname, hdict in res["horizon_scaling"].items():
                    row = " ".join(f"L{L}={hdict[str(L)]['mean_ms']:.2f}ms" for L in horizons)
                    print(f"    {mname:20s}: {row}")

        # Run optional CUDA comparison AFTER all CPU datasets so CUDA context allocation
        # never inflates CPU-only RSS measurements.
        if use_cuda and torch.cuda.is_available():
            print("\nRunning deferred CUDA FP32 comparison (post-CPU RSS isolation)...")
            for i, ds in enumerate(ds_list):
                do_base = (not args.skip_baselines) and (i == 0)
                ckpt_p = ckpt_dir / f"astute_edit_{ds}.pt"
                if not ckpt_p.exists():
                    continue
                ckpt = load_checkpoint_compat(ckpt_p, map_location="cpu")
                n_ch = int(ckpt["n_channels"])
                d_j = int(ckpt.get("d_joint", 24))
                mod_c = build_model_v3(
                    "AstuteEditMamba_v3",
                    n_channels=n_ch,
                    d_joint=d_j,
                    n_layers=int(ckpt.get("n_layers", 2)),
                    bank_size=int(ckpt.get("bank_size", 256)),
                    top_k=int(ckpt.get("top_k", 7)),
                    trim_beta=float(ckpt.get("trim_beta", 0.30)),
                ).cpu().eval()
                mod_c.load_state_dict(ckpt["model_state_dict"])
                c_res = _benchmark_cuda_comparison(
                    mod_c,
                    n_channels=n_ch,
                    d_joint=d_j,
                    horizons=horizons,
                    runs=args.runs,
                    run_baselines=do_base,
                    power_reader=power_reader,
                    idle_power_w=idle_power_w,
                    power_duration=args.power_duration,
                )
                results["datasets"][ds]["cuda_fp32"] = c_res
                print(
                    f"  [{ds:7s} CUDA {c_res['device_name']}] Nom={c_res['astute_nominal_jit']['mean_ms']:.3f}ms "
                    f"(P99={c_res['astute_nominal_jit']['p99_ms']:.3f}ms) | "
                    f"WCET={c_res['astute_wcet_jit']['mean_ms']:.3f}ms "
                    f"(P99={c_res['astute_wcet_jit']['p99_ms']:.3f}ms)"
                )

        results["temp_end_c"] = read_soc_temperature_c()
        results["platform_post"] = detect_hardware_profile()

        _print_markdown_and_latex_tables(results, horizons=horizons, include_latex=args.latex)
        if args.output.strip().lower() == "auto":
            out_path = REPO_ROOT / "edge_deploy" / "results" / f"edge_benchmark_{hw_info['board_tag']}.json"
        else:
            out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved edge benchmark results -> {out_path}")
    finally:
        torch.set_num_threads(prev_threads)


if __name__ == "__main__":
    main()
