"""Comprehensive All-Baseline Real-Hardware Edge Deployment Benchmark.

Evaluates ALL seven paper baselines alongside AstuteEdit-Mamba (Nominal g_t=0 &
Attack-WCET g_t=1) directly on real ARM64 edge gateways (NVIDIA Jetson Orin Nano
8GB & Raspberry Pi 5B 4GB) under strictly single-threaded FP32 execution
(`torch.set_num_threads(1)`), plus optional Ampere CUDA FP32 on Jetson:

  1. SubPCA (RobustZ_SubPCA)     - Pure NumPy closed-form statistical floor
  2. GDN                         - O(L) graph deviation network (TorchScript)
  3. AnomalyTransformer (AT)     - O(L^2) association-discrepancy transformer
  4. SAITS                       - O(L^2) self-attention imputer
  5. TranAD                      - O(L^2) adversarial transformer
  6. ModernTCN                   - O(L) large-kernel temporal convolutional net
  7. NaiveOnlineTTA              - Eager ModernTCN + online backpropagation TTA
                                   (both per-tick B=1 backprop and amortized
                                   chunk-32 streaming backprop)
  8. AstuteEdit-Mamba (Nom/WCET) - O(1) causal selective SSM + zero-diagonal
                                   peer mixer + Byzantine episodic memory

Captures latency (mean/P50/P95/P99/max ms), real-time 100 Hz (10 ms) deadline
compliance, hardware power (W) & energy per tick (mJ/tick) via INA3221 / PMIC,
and cross-topology latency at L=512 across hai23, batadal, lead1, and skab.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edge_deploy.edge_runtime import load_checkpoint_compat, trace_edge_bundles
from edge_deploy.hw_telemetry import (
    detect_hardware_profile,
    detect_power_sensor,
    measure_idle_telemetry,
    measure_sustained_power_and_energy,
    read_soc_temperature_c,
)
from src.baselines import build_baseline
from src.models.models_v3 import build_model_v3


DATASET_CHANNELS = {"hai23": 86, "batadal": 43, "lead1": 84, "skab": 8}
ORIG_JIT_BASELINES = ["GDN", "AnomalyTransformer", "SAITS", "TranAD", "ModernTCN"]
NEW_2025_2026_BASELINES = ["CLAF", "MambaDiff", "DyEdgeGAT", "CATCH"]
JIT_BASELINES = ORIG_JIT_BASELINES + NEW_2025_2026_BASELINES


def _bench_fn(
    fn: Callable[..., Any],
    args: tuple,
    warmup: int = 25,
    runs: int = 120,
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


class _StreamingSubPCA:
    """Exact tick-by-tick causal Robust-Z + Subspace PCA (zero sklearn runtime dep)."""

    def __init__(self, n_channels: int, pca_var: float = 0.95, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((512, n_channels)).astype(np.float64)
        self.med = np.median(x, axis=0)
        self.mad = np.maximum(1.4826 * np.median(np.abs(x - self.med), axis=0), 1e-3)
        dx = np.vstack([np.zeros((1, n_channels)), np.diff(x, axis=0)])
        self.dmed = np.median(dx, axis=0)
        self.dmad = np.maximum(1.4826 * np.median(np.abs(dx - self.dmed), axis=0), 1e-3)
        self.pca_mean = x.mean(axis=0)
        xc = x - self.pca_mean
        _, svals, vt = np.linalg.svd(xc, full_matrices=False)
        evr = (svals ** 2) / max(1e-12, float(np.sum(svals ** 2)))
        k_major = min(max(1, int(np.searchsorted(np.cumsum(evr), pca_var) + 1)), max(1, n_channels - 1))
        self.major_basis = vt[:k_major].T.copy()  # (C, K)
        self.minor_basis = vt[k_major:].T.copy()  # (C, C-K)
        self.prev_x = np.zeros(n_channels, dtype=np.float64)

    def step(self, x_t: np.ndarray) -> np.ndarray:
        z_lvl = np.abs(x_t - self.med) / self.mad
        z_dif = np.abs((x_t - self.prev_x) - self.dmed) / self.dmad
        self.prev_x = x_t
        xc = x_t - self.pca_mean
        recon = (xc @ self.major_basis) @ self.major_basis.T + self.pca_mean
        spe = np.abs(xc - (recon - self.pca_mean))
        return 0.50 * z_lvl + 0.25 * z_dif + 0.25 * spe


def _bench_naive_tta(
    n_channels: int,
    window_size: int,
    device: str = "cpu",
    runs: int = 40,
    power_reader: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
    idle_power_w: Optional[float] = None,
    power_duration: float = 3.0,
) -> Dict[str, Any]:
    """Benchmark NaiveOnlineTTA (ModernTCN + eager online backprop + Adam step).

    Measures both:
      - `per_tick`: 1-tick causal score + 1 gradient update (B=1)
      - `amortized_chunk32`: exact paper protocol (`tta_chunk=32`, 1 chunk forward
        + 1 chunk backprop/Adam step divided by 32 ticks)
    """
    dev = torch.device(device)
    sync_fn = torch.cuda.synchronize if device == "cuda" else None

    bm = build_baseline("NaiveOnlineTTA", n_channels=n_channels, window_size=window_size, device=device)
    net = bm.get_torch_module().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    params = int(sum(p.numel() for p in net.parameters()))

    xb1 = torch.randn(1, window_size, n_channels, device=dev)
    yb1 = xb1[:, -1, :].clone()

    def step_b1() -> torch.Tensor:
        net.eval()
        with torch.no_grad():
            pred_eval = net(xb1)
        net.train()
        pred_tr = net(xb1)
        loss = F.smooth_l1_loss(pred_tr, yb1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return pred_eval

    runs_b1 = runs if window_size <= 128 else max(15, runs // 3)
    lat_b1 = _bench_fn(step_b1, (), warmup=5, runs=runs_b1, sync_fn=sync_fn)
    pwr_b1 = (
        measure_sustained_power_and_energy(
            step_b1, (), power_reader, idle_power_w=idle_power_w, duration_s=power_duration, sync_fn=sync_fn
        )
        if power_reader is not None
        else {"available": False}
    )

    # Also measure paper's exact chunk=32 amortized per-tick cost (matching src/baselines/naive_online_tta.py)
    chunk_sz = 32
    xb32 = torch.randn(chunk_sz, window_size, n_channels, device=dev)
    yb32 = xb32[:, -1, :].clone()

    def step_chunk32() -> torch.Tensor:
        net.eval()
        with torch.no_grad():
            pred_eval = net(xb32)
        net.train()
        pred_tr = net(xb32)
        loss = F.smooth_l1_loss(pred_tr, yb32)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return pred_eval

    runs_c32 = 12 if window_size <= 128 else 5
    lat_c32_raw = _bench_fn(step_chunk32, (), warmup=2, runs=runs_c32, sync_fn=sync_fn)
    lat_c32_amort = {k: float(v / chunk_sz) for k, v in lat_c32_raw.items()}
    pwr_c32_raw = (
        measure_sustained_power_and_energy(
            step_chunk32, (), power_reader, idle_power_w=idle_power_w, duration_s=power_duration, sync_fn=sync_fn
        )
        if power_reader is not None
        else {"available": False}
    )
    pwr_c32_amort = dict(pwr_c32_raw)
    if pwr_c32_amort.get("available"):
        pwr_c32_amort["energy_total_mj_per_tick"] = float(pwr_c32_raw["energy_total_mj_per_tick"] / chunk_sz)
        if "energy_delta_mj_per_tick" in pwr_c32_raw:
            pwr_c32_amort["energy_delta_mj_per_tick"] = float(pwr_c32_raw["energy_delta_mj_per_tick"] / chunk_sz)

    return {
        "params": params,
        "per_tick_b1": {**lat_b1, "power": pwr_b1},
        "amortized_chunk32": {
            **lat_c32_amort,
            "chunk_raw_mean_ms": lat_c32_raw["mean_ms"],
            "power": pwr_c32_amort,
        },
    }


def _build_and_trace_baseline(
    bname: str,
    n_channels: int,
    window_size: int,
    device: str = "cpu",
) -> tuple[Any, int, bool]:
    """Instantiate baseline (calling fit for ModAAKR) and compile via TorchScript with eager fallback."""
    dev = torch.device(device)
    bm = build_baseline(bname, n_channels=n_channels, window_size=window_size, device=device)
    if bname == "ModAAKR":
        x_syn = np.random.default_rng(42).standard_normal((512, n_channels)).astype(np.float32)
        bm.fit(x_syn)
    mod = bm.get_torch_module().to(dev).eval()
    params = int(sum(p.numel() for p in mod.parameters()))
    xb = torch.randn(1, window_size, n_channels, device=dev)
    try:
        tr = torch.jit.freeze(torch.jit.trace(mod, (xb,), check_trace=False))
        return tr, params, True
    except Exception:
        return mod, params, False


def _load_astute_bundles(ds_name: str, ckpt_dir: Path, device: str = "cpu"):
    ckpt_p = ckpt_dir / f"astute_edit_{ds_name}.pt"
    ckpt = load_checkpoint_compat(ckpt_p, map_location="cpu")
    n_ch = int(ckpt["n_channels"])
    d_j = int(ckpt.get("d_joint", 24))
    mod = build_model_v3(
        "AstuteEditMamba_v3",
        n_channels=n_ch,
        d_joint=d_j,
        n_layers=int(ckpt.get("n_layers", 2)),
        bank_size=int(ckpt.get("bank_size", 256)),
        top_k=int(ckpt.get("top_k", 7)),
        trim_beta=float(ckpt.get("trim_beta", 0.30)),
    ).cpu().eval()
    mod.load_state_dict(ckpt["model_state_dict"])
    params = int(sum(p.numel() for p in mod.parameters()))
    nom_jit, wcet_jit = trace_edge_bundles(mod, n_channels=n_ch, d_joint=d_j, device=device)
    dev = torch.device(device)
    x_t = torch.randn(1, n_ch, device=dev)
    mask = torch.ones(1, n_ch, device=dev)
    mask[0, : max(1, min(4, n_ch // 2))] = 0.0
    prev_h = torch.zeros(1, d_j, device=dev)
    h0 = torch.zeros(1, d_j * 2, device=dev)
    cb0 = torch.zeros(1, d_j * 2, 3, device=dev)
    h1 = torch.zeros(1, d_j * 2, device=dev)
    cb1 = torch.zeros(1, d_j * 2, 3, device=dev)
    qt = torch.tensor([[1000.0]], dtype=torch.float32, device=dev)
    return params, nom_jit, (x_t, prev_h, h0, cb0, h1, cb1, qt), wcet_jit, (x_t, mask, prev_h, h0, cb0, h1, cb1, qt)


def main() -> None:
    parser = argparse.ArgumentParser(description="All-baselines + AstuteEdit-Mamba real-hardware edge benchmark.")
    parser.add_argument("--checkpoint-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--runs", type=int, default=120)
    parser.add_argument("--power-duration", type=float, default=3.0)
    parser.add_argument("--new-only", action="store_true", help="Benchmark 2024-2026 baselines + k_cap=22 sweep and merge into existing JSON.")
    parser.add_argument("--output", type=str, default="auto")
    args = parser.parse_args()

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        hw = detect_hardware_profile()
        ckpt_dir = Path(args.checkpoint_dir)
        if args.output.strip().lower() == "auto":
            out_path = REPO_ROOT / "edge_deploy" / "results" / f"edge_all_baselines_{hw['board_tag']}.json"
        else:
            out_path = Path(args.output)

        power_source, power_reader = detect_power_sensor()
        idle_telemetry: Dict[str, Any] = {"available": False, "source": None}
        idle_power_w: Optional[float] = None
        if power_reader is not None:
            print(f"Detected power sensor: {power_source}. Sampling 3.0s idle...")
            idle_telemetry = measure_idle_telemetry(power_reader, duration_s=3.0)
            idle_power_w = idle_telemetry.get("power_total_mean_w")
            if idle_power_w is not None:
                print(f"  Idle: {idle_power_w:.2f} W | Temp: {idle_telemetry.get('temp_mean_c', float('nan')):.1f} C")

        use_cuda = bool(hw["board_tag"].startswith("jetson") and torch.cuda.is_available())
        print(
            f"All-Baseline Edge Suite | Board: {hw['board_model']} [{hw['board_tag']}] | "
            f"PyTorch={torch.__version__} | threads=1 | CUDA={use_cuda} | new_only={args.new_only}"
        )

        if args.new_only and out_path.exists():
            out: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
            out["timestamp_new_baselines_utc"] = datetime.now(timezone.utc).isoformat()
            out.setdefault("hai23_all_methods_cpu", {})
            out.setdefault("cross_topology_l512_cpu", {})
            out.setdefault("hai23_all_methods_cuda", {})
        else:
            out = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "platform": hw,
                "torch_version": torch.__version__,
                "power_sensor": power_source,
                "idle_telemetry": idle_telemetry,
                "temp_start_c": read_soc_temperature_c(),
                "hai23_all_methods_cpu": {},
                "cross_topology_l512_cpu": {},
                "hai23_all_methods_cuda": {},
            }

        # ------------------------------------------------------------------
        # 1. HAI-23.05 (C=86): Baselines + AstuteEdit (Nom, WCET, k_cap=22) CPU
        # ------------------------------------------------------------------
        n_ch = 86
        horizons = [32, 128, 512]
        active_jit_baselines = (NEW_2025_2026_BASELINES + ["ModAAKR"]) if args.new_only else (JIT_BASELINES + ["ModAAKR"])

        if not args.new_only:
            # 1a. SubPCA (pure NumPy, O(1) w.r.t. L)
            subpca = _StreamingSubPCA(n_channels=n_ch)
            x_np = np.random.randn(n_ch).astype(np.float64)
            sp_lat = _bench_fn(subpca.step, (x_np,), warmup=50, runs=500)
            sp_pwr = measure_sustained_power_and_energy(
                subpca.step, (x_np,), power_reader, idle_power_w=idle_power_w, duration_s=args.power_duration
            )
            out["hai23_all_methods_cpu"]["SubPCA"] = {
                "params": 0,
                "by_horizon": {str(L): {**sp_lat, "power": sp_pwr if L in (32, 512) else None} for L in horizons},
            }
            print(f"  [CPU hai23] SubPCA              : {sp_lat['mean_ms']:.3f}ms (P99={sp_lat['p99_ms']:.3f}ms) E={sp_pwr.get('energy_total_mj_per_tick', float('nan')):.3f}mJ")

        # 1b. AstuteEdit-Mamba (Nominal & WCET, + k_mask sweep up to k_cap=22)
        p_ast, nom_jit, nom_args, wcet_jit, wcet_args = _load_astute_bundles("hai23", ckpt_dir, device="cpu")
        if not args.new_only:
            with torch.inference_mode():
                nom_lat = _bench_fn(nom_jit, nom_args, warmup=40, runs=args.runs)
                wcet_lat = _bench_fn(wcet_jit, wcet_args, warmup=40, runs=args.runs)
                nom_pwr = measure_sustained_power_and_energy(
                    nom_jit, nom_args, power_reader, idle_power_w=idle_power_w, duration_s=args.power_duration
                )
                wcet_pwr = measure_sustained_power_and_energy(
                    wcet_jit, wcet_args, power_reader, idle_power_w=idle_power_w, duration_s=args.power_duration
                )
            out["hai23_all_methods_cpu"]["AstuteEdit_Nominal"] = {
                "params": p_ast,
                "by_horizon": {str(L): {**nom_lat, "power": nom_pwr if L in (32, 512) else None} for L in horizons},
            }
            out["hai23_all_methods_cpu"]["AstuteEdit_WCET"] = {
                "params": p_ast,
                "by_horizon": {str(L): {**wcet_lat, "power": wcet_pwr if L in (32, 512) else None} for L in horizons},
            }
            print(
                f"  [CPU hai23] AstuteEdit_Nom/WCET : {nom_lat['mean_ms']:.3f}/{wcet_lat['mean_ms']:.3f}ms "
                f"(P99={nom_lat['p99_ms']:.3f}/{wcet_lat['p99_ms']:.3f}ms) "
                f"E={nom_pwr.get('energy_total_mj_per_tick', float('nan')):.2f}/{wcet_pwr.get('energy_total_mj_per_tick', float('nan')):.2f}mJ"
            )

        # k_mask sweep up to k_cap=22 (ceil(0.25*86)=22)
        k_sweep_cpu: Dict[str, Any] = {}
        with torch.inference_mode():
            for k_m in (1, 4, 11, 22):
                m_k = torch.ones(1, n_ch)
                m_k[0, :k_m] = 0.0
                w_args_k = (wcet_args[0], m_k, wcet_args[2], wcet_args[3], wcet_args[4], wcet_args[5], wcet_args[6], wcet_args[7])
                klat = _bench_fn(wcet_jit, w_args_k, warmup=30, runs=args.runs)
                kpwr = (
                    measure_sustained_power_and_energy(
                        wcet_jit, w_args_k, power_reader, idle_power_w=idle_power_w, duration_s=args.power_duration
                    )
                    if k_m == 22 and power_reader is not None
                    else None
                )
                k_sweep_cpu[str(k_m)] = {**klat, "power": kpwr}
                print(f"  [CPU hai23] AstuteEdit_WCET k={k_m:2d}: mean={klat['mean_ms']:.3f}ms P99={klat['p99_ms']:.3f}ms")
        out["astute_k_mask_sweep_cpu"] = k_sweep_cpu

        # 1c. Compiled deep baselines (including 2024-2026 baselines + ModAAKR)
        with torch.inference_mode():
            for bname in active_jit_baselines:
                bdict: Dict[str, Any] = {"by_horizon": {}}
                for L in horizons:
                    xb = torch.randn(1, L, n_ch)
                    tr_b, b_params, traced_ok = _build_and_trace_baseline(bname, n_ch, L, device="cpu")
                    bdict["params"] = b_params
                    bdict["jit_traced"] = traced_ok
                    runs_l = args.runs if L <= 128 else max(30, args.runs // 3)
                    lat = _bench_fn(tr_b, (xb,), warmup=15, runs=runs_l)
                    entry: Dict[str, Any] = {**lat}
                    if L in (32, 512) and power_reader is not None:
                        entry["power"] = measure_sustained_power_and_energy(
                            tr_b, (xb,), power_reader, idle_power_w=idle_power_w, duration_s=args.power_duration
                        )
                    bdict["by_horizon"][str(L)] = entry
                out["hai23_all_methods_cpu"][bname] = bdict
                l32, l512 = bdict["by_horizon"]["32"], bdict["by_horizon"]["512"]
                print(
                    f"  [CPU hai23] {bname:20s}: L32={l32['mean_ms']:.2f}ms (E={(l32.get('power') or {}).get('energy_total_mj_per_tick', float('nan')):.1f}mJ) "
                    f"| L512={l512['mean_ms']:.2f}ms (P99={l512['p99_ms']:.2f}ms, E={(l512.get('power') or {}).get('energy_total_mj_per_tick', float('nan')):.1f}mJ)"
                )

        if not args.new_only:
            # 1d. NaiveOnlineTTA (eager ModernTCN + online backpropagation)
            tta_cpu: Dict[str, Any] = {"by_horizon": {}}
            for L in (32, 512):
                res_tta = _bench_naive_tta(
                    n_channels=n_ch,
                    window_size=L,
                    device="cpu",
                    runs=35,
                    power_reader=power_reader,
                    idle_power_w=idle_power_w,
                    power_duration=args.power_duration,
                )
                tta_cpu["params"] = res_tta["params"]
                tta_cpu["by_horizon"][str(L)] = res_tta
                print(
                    f"  [CPU hai23] NaiveOnlineTTA L={L:3d}: B1={res_tta['per_tick_b1']['mean_ms']:.2f}ms "
                    f"(P99={res_tta['per_tick_b1']['p99_ms']:.2f}ms, E={res_tta['per_tick_b1']['power'].get('energy_total_mj_per_tick', float('nan')):.1f}mJ) | "
                    f"Chunk32-amort={res_tta['amortized_chunk32']['mean_ms']:.2f}ms/tick "
                    f"(raw={res_tta['amortized_chunk32']['chunk_raw_mean_ms']:.1f}ms, E={res_tta['amortized_chunk32']['power'].get('energy_total_mj_per_tick', float('nan')):.1f}mJ)"
                )
            out["hai23_all_methods_cpu"]["NaiveOnlineTTA"] = tta_cpu

        # ------------------------------------------------------------------
        # 2. Cross-Topology L=512 Latency Check (batadal, lead1, skab)
        # ------------------------------------------------------------------
        if not args.new_only:
            print("\nRunning Cross-Topology L=512 All-Baseline Latency Verification (1-Thread CPU)...")
            for ds_name in ("batadal", "lead1", "skab"):
                c_ds = DATASET_CHANNELS[ds_name]
                ds_entry: Dict[str, Any] = {"n_channels": c_ds, "models": {}}
                sp_ds = _StreamingSubPCA(n_channels=c_ds)
                ds_entry["models"]["SubPCA"] = _bench_fn(sp_ds.step, (np.random.randn(c_ds).astype(np.float64),), warmup=30, runs=300)
                _, n_j, n_a, w_j, w_a = _load_astute_bundles(ds_name, ckpt_dir, device="cpu")
                with torch.inference_mode():
                    ds_entry["models"]["AstuteEdit_Nominal"] = _bench_fn(n_j, n_a, warmup=25, runs=80)
                    ds_entry["models"]["AstuteEdit_WCET"] = _bench_fn(w_j, w_a, warmup=25, runs=80)
                    xb = torch.randn(1, 512, c_ds)
                    for bname in active_jit_baselines:
                        tr_b, _, _ = _build_and_trace_baseline(bname, c_ds, 512, device="cpu")
                        ds_entry["models"][bname] = _bench_fn(tr_b, (xb,), warmup=10, runs=30)
                tta_ds = _bench_naive_tta(n_channels=c_ds, window_size=512, device="cpu", runs=15, power_reader=None)
                ds_entry["models"]["NaiveOnlineTTA_B1"] = {k: v for k, v in tta_ds["per_tick_b1"].items() if k != "power"}
                ds_entry["models"]["NaiveOnlineTTA_Chunk32"] = {
                    k: v for k, v in tta_ds["amortized_chunk32"].items() if k != "power"
                }
                out["cross_topology_l512_cpu"][ds_name] = ds_entry
                row = " | ".join(
                    f"{m}={ds_entry['models'][m]['mean_ms']:.2f}ms"
                    for m in ("AstuteEdit_Nominal", "AstuteEdit_WCET", "GDN", "AnomalyTransformer", "SAITS", "TranAD", "ModernTCN", "CLAF", "MambaDiff", "DyEdgeGAT", "CATCH", "NaiveOnlineTTA_B1")
                )
                print(f"  [{ds_name:7s} C={c_ds:2d} L=512] {row}")

        # ------------------------------------------------------------------
        # 3. Jetson Ampere CUDA GPU Comparison
        # ------------------------------------------------------------------
        if use_cuda:
            print("\nRunning Jetson Ampere CUDA GPU Comparison (hai23 C=86, B=1)...")
            dev_c = torch.device("cuda")
            sync_c = torch.cuda.synchronize
            _, n_jc, n_ac, w_jc, w_ac = _load_astute_bundles("hai23", ckpt_dir, device="cuda")
            if not args.new_only:
                with torch.inference_mode():
                    nc_lat = _bench_fn(n_jc, n_ac, warmup=30, runs=args.runs, sync_fn=sync_c)
                    wc_lat = _bench_fn(w_jc, w_ac, warmup=30, runs=args.runs, sync_fn=sync_c)
                    nc_pwr = measure_sustained_power_and_energy(
                        n_jc, n_ac, power_reader, idle_power_w=idle_power_w, duration_s=args.power_duration, sync_fn=sync_c
                    )
                    wc_pwr = measure_sustained_power_and_energy(
                        w_jc, w_ac, power_reader, idle_power_w=idle_power_w, duration_s=args.power_duration, sync_fn=sync_c
                    )
                out["hai23_all_methods_cuda"]["AstuteEdit_Nominal"] = {"32": {**nc_lat, "power": nc_pwr}, "512": {**nc_lat, "power": nc_pwr}}
                out["hai23_all_methods_cuda"]["AstuteEdit_WCET"] = {"32": {**wc_lat, "power": wc_pwr}, "512": {**wc_lat, "power": wc_pwr}}
                print(f"  [CUDA hai23] AstuteEdit_Nom/WCET: {nc_lat['mean_ms']:.2f}/{wc_lat['mean_ms']:.2f}ms | E={nc_pwr.get('energy_total_mj_per_tick', float('nan')):.2f}/{wc_pwr.get('energy_total_mj_per_tick', float('nan')):.2f}mJ")

            k_sweep_cuda: Dict[str, Any] = {}
            with torch.inference_mode():
                for k_m in (1, 4, 11, 22):
                    m_k = torch.ones(1, n_ch, device=dev_c)
                    m_k[0, :k_m] = 0.0
                    w_ac_k = (w_ac[0], m_k, w_ac[2], w_ac[3], w_ac[4], w_ac[5], w_ac[6], w_ac[7])
                    klat = _bench_fn(w_jc, w_ac_k, warmup=25, runs=args.runs, sync_fn=sync_c)
                    k_sweep_cuda[str(k_m)] = klat
                    print(f"  [CUDA hai23] AstuteEdit_WCET k={k_m:2d}: mean={klat['mean_ms']:.3f}ms P99={klat['p99_ms']:.3f}ms")
            out["astute_k_mask_sweep_cuda"] = k_sweep_cuda

            with torch.inference_mode():
                for bname in active_jit_baselines:
                    out["hai23_all_methods_cuda"][bname] = {}
                    for L in (32, 512):
                        xb = torch.randn(1, L, n_ch, device=dev_c)
                        tr_b, b_params, traced_ok = _build_and_trace_baseline(bname, n_ch, L, device="cuda")
                        lat = _bench_fn(tr_b, (xb,), warmup=20, runs=args.runs, sync_fn=sync_c)
                        pwr = measure_sustained_power_and_energy(
                            tr_b, (xb,), power_reader, idle_power_w=idle_power_w, duration_s=args.power_duration, sync_fn=sync_c
                        )
                        out["hai23_all_methods_cuda"][bname][str(L)] = {**lat, "params": b_params, "jit_traced": traced_ok, "power": pwr}
                    l32 = out["hai23_all_methods_cuda"][bname]["32"]
                    l512 = out["hai23_all_methods_cuda"][bname]["512"]
                    print(
                        f"  [CUDA hai23] {bname:19s}: L32={l32['mean_ms']:.2f}ms (E={l32['power'].get('energy_total_mj_per_tick', float('nan')):.1f}mJ) "
                        f"| L512={l512['mean_ms']:.2f}ms (E={l512['power'].get('energy_total_mj_per_tick', float('nan')):.1f}mJ)"
                    )

            if not args.new_only:
                out["hai23_all_methods_cuda"]["NaiveOnlineTTA"] = {}
                for L in (32, 512):
                    res_tc = _bench_naive_tta(
                        n_channels=n_ch,
                        window_size=L,
                        device="cuda",
                        runs=30,
                        power_reader=power_reader,
                        idle_power_w=idle_power_w,
                        power_duration=args.power_duration,
                    )
                    out["hai23_all_methods_cuda"]["NaiveOnlineTTA"][str(L)] = res_tc
                    print(
                        f"  [CUDA hai23] NaiveOnlineTTA L={L:3d}: B1={res_tc['per_tick_b1']['mean_ms']:.2f}ms "
                        f"(E={res_tc['per_tick_b1']['power'].get('energy_total_mj_per_tick', float('nan')):.1f}mJ) | "
                        f"Chunk32-amort={res_tc['amortized_chunk32']['mean_ms']:.2f}ms/tick "
                        f"(E={res_tc['amortized_chunk32']['power'].get('energy_total_mj_per_tick', float('nan')):.1f}mJ)"
                    )

        out["temp_end_c"] = read_soc_temperature_c()
        out["platform_post"] = detect_hardware_profile()

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved all-baseline edge results -> {out_path}")
    finally:
        torch.set_num_threads(prev_threads)


if __name__ == "__main__":
    main()
