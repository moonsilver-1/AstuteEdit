"""Rigorous DVFS Frequency Volatility & 15-Minute Sustained Thermal Soak Benchmark.

Measures directly on real ARM64 edge hardware (Jetson Orin Nano 8GB & RPi 5B 4GB):
  1. DVFS Frequency Volatility (Dynamic `ondemand`/`schedutil` vs Locked Clock):
     - Realistic periodic 10 Hz (100 ms inter-arrival) industrial stream where
       CPUs actually downclock between ticks under DVFS, exposing cold-wake P99
       jitter vs. locked-clock determinism.
     - Continuous back-to-back stream under dynamic DVFS vs. locked clock.
     - Samples live CPU frequency (MHz) on every tick alongside latency.
  2. 15-Minute (900 s) Sustained Thermal, Clock, Power & Tail-Latency Soak:
     - 30 epochs x 30 s continuous single-thread FP32 execution (`hai23`, C=86).
     - Tracks nominal & attack-WCET mean/P99 latency, live ARM clock (MHz),
       SoC temperature (C), board power (W via INA3221 / DA9091 PMIC), and
       hardware throttle flags across hundreds of thousands of real ticks.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edge_deploy.edge_runtime import load_checkpoint_compat, trace_edge_bundles
from edge_deploy.hw_telemetry import (
    detect_hardware_profile,
    detect_power_sensor,
    read_soc_temperature_c,
)
from src.models.models_v3 import build_model_v3


def _read_cpu0_freq_mhz() -> Optional[float]:
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    try:
        if p.exists():
            return round(int(p.read_text().strip()) / 1000.0, 1)
    except Exception:
        pass
    return None


def _read_cpu0_governor() -> Optional[str]:
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    try:
        if p.exists():
            return p.read_text().strip()
    except Exception:
        pass
    return None


def _available_governors() -> List[str]:
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors")
    try:
        if p.exists():
            return p.read_text().strip().split()
    except Exception:
        pass
    return []


def _set_all_cpu_governor(gov: str, unlock_min_freq: bool = False) -> bool:
    """Switch Linux cpufreq governor across all online CPUs (requires root)."""
    ok = False
    for cpu_dir in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq")):
        gfile = cpu_dir / "scaling_governor"
        try:
            gfile.write_text(gov)
            ok = True
            if unlock_min_freq:
                min_hw = cpu_dir / "cpuinfo_min_freq"
                min_sc = cpu_dir / "scaling_min_freq"
                if min_hw.exists() and min_sc.exists():
                    min_sc.write_text(min_hw.read_text().strip())
        except Exception:
            pass
    return ok


def _lock_max_clocks(is_jetson: bool) -> None:
    if is_jetson:
        subprocess.run(["jetson_clocks"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        _set_all_cpu_governor("performance", unlock_min_freq=False)


def _summarize(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def _run_dvfs_regime(
    nom_jit: torch.jit.ScriptModule,
    wcet_jit: torch.jit.ScriptModule,
    nom_args: tuple,
    wcet_args: tuple,
    periodic_ticks: int = 120,
    periodic_interval_s: float = 0.10,
    continuous_ticks: int = 200,
) -> Dict[str, Any]:
    """Measure both periodic 10 Hz (allows DVFS downclock between ticks) and
    continuous streaming latency + live ARM frequency distribution.
    """
    # Allow governor to settle before periodic test
    time.sleep(1.2)
    freqs_per: List[float] = []
    nom_per: List[float] = []
    wcet_per: List[float] = []

    with torch.inference_mode():
        # Warm 5 ticks
        for _ in range(5):
            _ = nom_jit(*nom_args)
        time.sleep(0.5)

        for i in range(periodic_ticks):
            f_mhz = _read_cpu0_freq_mhz()
            if f_mhz is not None:
                freqs_per.append(f_mhz)
            t0 = time.perf_counter()
            _ = nom_jit(*nom_args)
            nom_per.append((time.perf_counter() - t0) * 1000.0)
            if i % 5 == 0:
                t1 = time.perf_counter()
                _ = wcet_jit(*wcet_args)
                wcet_per.append((time.perf_counter() - t1) * 1000.0)
            time.sleep(periodic_interval_s)

        # Continuous back-to-back burst
        freqs_cont: List[float] = []
        nom_cont: List[float] = []
        wcet_cont: List[float] = []
        for _ in range(20):
            _ = nom_jit(*nom_args)
        for i in range(continuous_ticks):
            if i % 10 == 0:
                f_mhz = _read_cpu0_freq_mhz()
                if f_mhz is not None:
                    freqs_cont.append(f_mhz)
            t0 = time.perf_counter()
            _ = nom_jit(*nom_args)
            nom_cont.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            _ = wcet_jit(*wcet_args)
            wcet_cont.append((time.perf_counter() - t1) * 1000.0)

    return {
        "governor": _read_cpu0_governor(),
        "periodic_10hz": {
            "nominal": _summarize(nom_per),
            "wcet": _summarize(wcet_per),
            "freq_mhz_min": float(min(freqs_per)) if freqs_per else None,
            "freq_mhz_mean": float(np.mean(freqs_per)) if freqs_per else None,
            "freq_mhz_max": float(max(freqs_per)) if freqs_per else None,
        },
        "continuous": {
            "nominal": _summarize(nom_cont),
            "wcet": _summarize(wcet_cont),
            "freq_mhz_min": float(min(freqs_cont)) if freqs_cont else None,
            "freq_mhz_mean": float(np.mean(freqs_cont)) if freqs_cont else None,
            "freq_mhz_max": float(max(freqs_cont)) if freqs_cont else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DVFS Volatility & 15-Minute Sustained Thermal Soak Benchmark.")
    parser.add_argument("--checkpoint", type=str, default=str(REPO_ROOT / "checkpoints" / "astute_edit_hai23.pt"))
    parser.add_argument("--soak-seconds", type=float, default=900.0, help="Total sustained soak duration (default 900s = 15 min).")
    parser.add_argument("--epoch-seconds", type=float, default=30.0, help="Logging interval per epoch (default 30s).")
    parser.add_argument("--periodic-ticks", type=int, default=120, help="Ticks for 10 Hz periodic DVFS test (120 = 12s).")
    parser.add_argument("--output", type=str, default="auto")
    args = parser.parse_args()

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        hw_init = detect_hardware_profile()
        is_jetson = hw_init["board_tag"].startswith("jetson")
        power_source, power_reader = detect_power_sensor()
        avail_govs = _available_governors()
        orig_gov = _read_cpu0_governor()

        print(
            f"DVFS + {args.soak_seconds/60.0:.1f}-Min Thermal Soak | Board: {hw_init['board_model']} "
            f"[{hw_init['board_tag']}] | Power: {power_source} | Avail Govs: {avail_govs}",
            flush=True,
        )

        # Load and locally trace HAI-23.05 (C=86) O(1)-in-L bundles
        ckpt = load_checkpoint_compat(args.checkpoint, map_location="cpu")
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
        nom_jit, wcet_jit = trace_edge_bundles(mod, n_channels=n_ch, d_joint=d_j, device="cpu")

        x_t = torch.randn(1, n_ch)
        mask = torch.ones(1, n_ch)
        mask[0, :4] = 0.0
        nom_args = (x_t, torch.zeros(1, d_j), torch.zeros(1, d_j * 2), torch.zeros(1, d_j * 2, 3), torch.zeros(1, d_j * 2), torch.zeros(1, d_j * 2, 3), torch.tensor([[1000.0]]))
        wcet_args = (x_t, mask, torch.zeros(1, d_j), torch.zeros(1, d_j * 2), torch.zeros(1, d_j * 2, 3), torch.zeros(1, d_j * 2), torch.zeros(1, d_j * 2, 3), torch.tensor([[1000.0]]))

        # ------------------------------------------------------------------
        # 1. DVFS Frequency Volatility Comparison (Dynamic vs. Locked)
        # ------------------------------------------------------------------
        dyn_gov = "schedutil" if "schedutil" in avail_govs else ("ondemand" if "ondemand" in avail_govs else orig_gov)
        print(f"\n[Step 1/2] DVFS Volatility Benchmark: dynamic={dyn_gov} vs locked=performance...", flush=True)

        dvfs_dynamic = None
        if dyn_gov and _set_all_cpu_governor(dyn_gov, unlock_min_freq=True):
            dvfs_dynamic = _run_dvfs_regime(
                nom_jit, wcet_jit, nom_args, wcet_args, periodic_ticks=args.periodic_ticks
            )
            p10 = dvfs_dynamic["periodic_10hz"]
            c10 = dvfs_dynamic["continuous"]
            print(
                f"  [DVFS {dvfs_dynamic['governor']}] 10Hz Periodic: Nom={p10['nominal']['mean_ms']:.3f}ms "
                f"(P99={p10['nominal']['p99_ms']:.3f}ms, max={p10['nominal']['max_ms']:.3f}ms), "
                f"Freq={p10['freq_mhz_min']}..{p10['freq_mhz_max']} MHz (mean {p10['freq_mhz_mean']:.0f}) | "
                f"Continuous: Nom={c10['nominal']['mean_ms']:.3f}ms (P99={c10['nominal']['p99_ms']:.3f}ms)",
                flush=True,
            )

        _lock_max_clocks(is_jetson=is_jetson)
        dvfs_locked = _run_dvfs_regime(
            nom_jit, wcet_jit, nom_args, wcet_args, periodic_ticks=args.periodic_ticks
        )
        p10l = dvfs_locked["periodic_10hz"]
        c10l = dvfs_locked["continuous"]
        print(
            f"  [Locked {dvfs_locked['governor']}] 10Hz Periodic: Nom={p10l['nominal']['mean_ms']:.3f}ms "
            f"(P99={p10l['nominal']['p99_ms']:.3f}ms, max={p10l['nominal']['max_ms']:.3f}ms), "
            f"Freq={p10l['freq_mhz_min']}..{p10l['freq_mhz_max']} MHz | "
            f"Continuous: Nom={c10l['nominal']['mean_ms']:.3f}ms (P99={c10l['nominal']['p99_ms']:.3f}ms)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 2. Sustained 15-Minute Thermal, Clock, Power & P99 Soak
        # ------------------------------------------------------------------
        n_epochs = max(2, int(round(args.soak_seconds / args.epoch_seconds)))
        print(
            f"\n[Step 2/2] Running {args.soak_seconds:.0f}s ({args.soak_seconds/60.0:.1f} min) "
            f"sustained thermal soak ({n_epochs} epochs x {args.epoch_seconds:.0f}s)...",
            flush=True,
        )
        epochs: List[Dict[str, Any]] = []
        cum_ticks = 0
        t_start = time.perf_counter()
        temp_start = read_soc_temperature_c()

        with torch.inference_mode():
            for ep in range(n_epochs):
                ep_t0 = time.perf_counter()
                nom_lats: List[float] = []
                pwr_samples_tot: List[float] = []
                pwr_samples_core: List[float] = []
                next_pwr_t = ep_t0 + 2.0

                while (time.perf_counter() - ep_t0) < args.epoch_seconds:
                    t0 = time.perf_counter()
                    _ = nom_jit(*nom_args)
                    nom_lats.append((time.perf_counter() - t0) * 1000.0)
                    now = time.perf_counter()
                    if power_reader is not None and now >= next_pwr_t:
                        ps = power_reader()
                        if ps is not None:
                            pwr_samples_tot.append(float(ps["total_w"]))
                            if ps.get("core_w") is not None:
                                pwr_samples_core.append(float(ps["core_w"]))
                        next_pwr_t = now + 5.0

                # 30 WCET probe ticks at epoch boundary
                wcet_lats: List[float] = []
                for _ in range(30):
                    t1 = time.perf_counter()
                    _ = wcet_jit(*wcet_args)
                    wcet_lats.append((time.perf_counter() - t1) * 1000.0)

                cum_ticks += len(nom_lats) + len(wcet_lats)
                hw_snap = detect_hardware_profile()
                temp_c = read_soc_temperature_c()
                ep_rec = {
                    "epoch": ep + 1,
                    "elapsed_s": round(time.perf_counter() - t_start, 1),
                    "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
                    "ticks_epoch": len(nom_lats) + len(wcet_lats),
                    "cum_ticks": cum_ticks,
                    "nom_mean_ms": float(np.mean(nom_lats)),
                    "nom_p50_ms": float(np.percentile(nom_lats, 50)),
                    "nom_p95_ms": float(np.percentile(nom_lats, 95)),
                    "nom_p99_ms": float(np.percentile(nom_lats, 99)),
                    "nom_max_ms": float(np.max(nom_lats)),
                    "wcet_mean_ms": float(np.mean(wcet_lats)),
                    "wcet_p99_ms": float(np.percentile(wcet_lats, 99)),
                    "temp_c": temp_c,
                    "cpu_cur_mhz": hw_snap.get("cpu_cur_mhz"),
                    "rpi_throttled": hw_snap.get("rpi_throttled"),
                    "power_mean_w": float(np.mean(pwr_samples_tot)) if pwr_samples_tot else None,
                    "power_core_mean_w": float(np.mean(pwr_samples_core)) if pwr_samples_core else None,
                }
                epochs.append(ep_rec)
                print(
                    f"  [Soak {ep+1:2d}/{n_epochs} @{ep_rec['elapsed_min']:5.2f}m | {cum_ticks:7,d} ticks] "
                    f"Nom={ep_rec['nom_mean_ms']:.3f}ms (P99={ep_rec['nom_p99_ms']:.3f}ms) | "
                    f"WCET P99={ep_rec['wcet_p99_ms']:.3f}ms | Temp={ep_rec['temp_c']}C | "
                    f"Freq={ep_rec['cpu_cur_mhz']}MHz | Pwr={ep_rec['power_mean_w']}W | thr={ep_rec['rpi_throttled']}",
                    flush=True,
                )

        temps = [e["temp_c"] for e in epochs if e["temp_c"] is not None]
        p99s = [e["nom_p99_ms"] for e in epochs]
        pwrs = [e["power_mean_w"] for e in epochs if e["power_mean_w"] is not None]
        freqs = [e["cpu_cur_mhz"] for e in epochs if e["cpu_cur_mhz"] is not None]
        p99_drift_pct = (epochs[-1]["nom_p99_ms"] - epochs[0]["nom_p99_ms"]) / max(1e-9, epochs[0]["nom_p99_ms"]) * 100.0

        summary = {
            "total_duration_s": round(time.perf_counter() - t_start, 1),
            "total_inferences": cum_ticks,
            "temp_start_c": temp_start,
            "temp_peak_c": float(max(temps)) if temps else None,
            "temp_end_c": epochs[-1]["temp_c"],
            "freq_min_mhz": float(min(freqs)) if freqs else None,
            "freq_max_mhz": float(max(freqs)) if freqs else None,
            "power_mean_w": float(np.mean(pwrs)) if pwrs else None,
            "nom_p99_first_ms": epochs[0]["nom_p99_ms"],
            "nom_p99_last_ms": epochs[-1]["nom_p99_ms"],
            "nom_p99_max_epoch_ms": float(max(p99s)),
            "nom_p99_drift_pct": float(p99_drift_pct),
            "any_throttled": any(e.get("rpi_throttled") not in (None, "throttled=0x0") for e in epochs),
        }
        print("\n=== SOAK SUMMARY ===", json.dumps(summary, indent=2), flush=True)

        result = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "platform": hw_init,
            "platform_post": detect_hardware_profile(),
            "torch_version": torch.__version__,
            "power_sensor": power_source,
            "available_governors": avail_govs,
            "dvfs_comparison": {
                "dynamic": dvfs_dynamic,
                "locked": dvfs_locked,
            },
            "thermal_soak_15min": {
                "summary": summary,
                "epochs": epochs,
            },
        }

        if args.output.strip().lower() == "auto":
            board_dir = REPO_ROOT / "edge_deploy" / "results" / hw_init["board_tag"]
            out_path = board_dir / "dvfs_and_15min_soak.json"
        else:
            out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved -> {out_path}", flush=True)
    finally:
        torch.set_num_threads(prev_threads)


if __name__ == "__main__":
    main()
