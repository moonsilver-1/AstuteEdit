"""Generate publication-grade cross-board & all-baseline figures and summaries
for the IEEE IoT-J manuscript from real-hardware JSON measurements:

Inputs under `edge_deploy/results/`:
  - `edge_all_baselines_jetson_orin_nano.json`
  - `edge_all_baselines_rpi5b.json`
  - `edge_gateway_e2e_jetson_orin_nano.json`
  - `edge_gateway_e2e_rpi5b.json`
  - `edge_two_board_lan_e2e.json` (optional real RPi5B <-> Orin Nano LAN RTT)

Outputs:
  - `edge_deploy/results/fig_edge_hardware_comparison.pdf` & `.png` (600 DPI)
  - `figures/fig8_edge_hardware.pdf` & `.png` (600 DPI)
  - `manuscript/fig8_edge_hardware.pdf`
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "edge_deploy" / "results"

# Steel blue, dusty rose and slate match the manuscript's experimental figures.
BLUE_DARK = "#4A83AE"
BLUE_MID = "#7EA8C8"
BLUE_LIGHT = "#DAE5EE"
ROSE_DARK = "#C85A82"
SLATE_DARK = "#2B3440"
SLATE_MID = "#6B7785"
SLATE_LIGHT = "#CBD3DC"


def main(output_dir=None) -> None:
    orin_base = json.loads((RES_DIR / "edge_all_baselines_jetson_orin_nano.json").read_text(encoding="utf-8"))
    rpi_base = json.loads((RES_DIR / "edge_all_baselines_rpi5b.json").read_text(encoding="utf-8"))
    orin_e2e = json.loads((RES_DIR / "edge_gateway_e2e_jetson_orin_nano.json").read_text(encoding="utf-8"))
    rpi_e2e = json.loads((RES_DIR / "edge_gateway_e2e_rpi5b.json").read_text(encoding="utf-8"))
    lan_path = RES_DIR / "edge_two_board_lan_e2e.json"
    lan_e2e = json.loads(lan_path.read_text(encoding="utf-8")) if lan_path.exists() else None

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.edgecolor": SLATE_DARK,
            "axes.labelcolor": SLATE_DARK,
            "xtick.color": SLATE_DARK,
            "ytick.color": SLATE_DARK,
            "text.color": SLATE_DARK,
            "grid.color": SLATE_LIGHT,
            "axes.axisbelow": True,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 6.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(7.16, 2.95),
        gridspec_kw={"width_ratios": [1.50, 0.92, 1.12]},
    )
    fig.subplots_adjust(left=0.062, right=0.992, bottom=0.23, top=0.87, wspace=0.29)

    # ------------------------------------------------------------------
    # Panel (a): All-Baselines Real-Hardware Edge Latency (L=512, C=86)
    # ------------------------------------------------------------------
    ax0 = axes[0]
    cpu_o = orin_base["hai23_all_methods_cpu"]
    cpu_r = rpi_base["hai23_all_methods_cpu"]
    cuda_o = orin_base["hai23_all_methods_cuda"]

    o_k22 = cpu_o["AstuteEdit_WCET"]["by_horizon"]["512"]
    r_k22 = cpu_r["AstuteEdit_WCET"]["by_horizon"]["512"]
    og_k22 = cuda_o["AstuteEdit_WCET"]["512"]

    methods_a = [
        ("Astute (N)", cpu_o["AstuteEdit_Nominal"]["by_horizon"]["512"]["mean_ms"],
         cpu_r["AstuteEdit_Nominal"]["by_horizon"]["512"]["mean_ms"],
         cuda_o["AstuteEdit_Nominal"]["512"]["mean_ms"]),
        ("Astute (M)", o_k22["mean_ms"], r_k22["mean_ms"], og_k22["mean_ms"]),
        ("SubPCA", cpu_o["SubPCA"]["by_horizon"]["512"]["mean_ms"],
         cpu_r["SubPCA"]["by_horizon"]["512"]["mean_ms"], None),
        ("Mod-AAKR", cpu_o["ModAAKR"]["by_horizon"]["512"]["mean_ms"],
         cpu_r["ModAAKR"]["by_horizon"]["512"]["mean_ms"],
         cuda_o["ModAAKR"]["512"]["mean_ms"]),
        ("GDN", cpu_o["GDN"]["by_horizon"]["512"]["mean_ms"],
         cpu_r["GDN"]["by_horizon"]["512"]["mean_ms"], cuda_o["GDN"]["512"]["mean_ms"]),
        ("SAITS", cpu_o["SAITS"]["by_horizon"]["512"]["mean_ms"],
         cpu_r["SAITS"]["by_horizon"]["512"]["mean_ms"],
         cuda_o["SAITS"]["512"]["mean_ms"]),
        ("MambaDiff", cpu_o["MambaDiff"]["by_horizon"]["512"]["mean_ms"],
         cpu_r["MambaDiff"]["by_horizon"]["512"]["mean_ms"],
         cuda_o["MambaDiff"]["512"]["mean_ms"]),
        ("CLAF", cpu_o["CLAF"]["by_horizon"]["512"]["mean_ms"],
         cpu_r["CLAF"]["by_horizon"]["512"]["mean_ms"],
         cuda_o["CLAF"]["512"]["mean_ms"]),
    ]
    xp = np.arange(len(methods_a))
    w = 0.25
    o_vals = [m[1] for m in methods_a]
    r_vals = [m[2] for m in methods_a]
    g_vals = [m[3] for m in methods_a]

    ax0.bar(xp - w, o_vals, width=w, color=BLUE_DARK, label="Orin CPU (1T)")
    ax0.bar(xp, r_vals, width=w, color=ROSE_DARK, label="RPi 5B (1T)")
    gx = [i + w for i, v in enumerate(g_vals) if v is not None]
    gv = [v for v in g_vals if v is not None]
    ax0.bar(gx, gv, width=w, color=BLUE_LIGHT, hatch="//", edgecolor=SLATE_MID, linewidth=0.35, label="Orin CUDA")

    ax0.axhline(10.0, color=SLATE_DARK, linestyle="--", linewidth=1.0, alpha=0.85)
    ax0.text(2.4, 13.5, "10 ms (100 Hz)", ha="center", color=SLATE_DARK, fontsize=6.0, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.90))

    ax0.set_yscale("log")
    ax0.set_ylim(0.014, 240)
    ax0.set_xticks(xp)
    ax0.set_xticklabels([m[0] for m in methods_a], fontsize=6.6, rotation=28, ha="right")
    ax0.set_ylabel("Per-Tick Latency (ms, log)")
    ax0.set_title("(a) Edge Latency ($L{=}512, C{=}86$)", loc="left", fontweight="bold", pad=6)
    ax0.grid(True, axis="y", which="both", linestyle=":", linewidth=0.5, alpha=0.8)
    ax0.legend(frameon=False, facecolor="white", framealpha=0.88, edgecolor="none", loc="upper left", ncol=2, columnspacing=0.6, fontsize=6.1, handlelength=1.0, labelspacing=0.18, borderpad=0.2)

    # ------------------------------------------------------------------
    # Panel (b): Explicit O(C^2 r) Channel Scaling (C in {8..512})
    # ------------------------------------------------------------------
    ax1 = axes[1]
    cs = [8, 16, 43, 86, 128, 256, 512]
    xc_s = np.arange(len(cs))
    o_c_nom = [orin_e2e["channel_scaling"][str(c)]["nominal"]["p99_ms"] for c in cs]
    o_c_wc = [orin_e2e["channel_scaling"][str(c)]["wcet"]["p99_ms"] for c in cs]
    r_c_nom = [rpi_e2e["channel_scaling"][str(c)]["nominal"]["p99_ms"] for c in cs]
    r_c_wc = [rpi_e2e["channel_scaling"][str(c)]["wcet"]["p99_ms"] for c in cs]

    ax1.plot(xc_s, o_c_nom, "-o", color=BLUE_DARK, linewidth=1.5, markersize=3.4, label="Orin Nom.")
    ax1.plot(xc_s, o_c_wc, "--s", color=BLUE_DARK, linewidth=1.5, markersize=3.4, label="Orin Masked")
    ax1.plot(xc_s, r_c_nom, "-^", color=ROSE_DARK, linewidth=1.4, markersize=3.4, label="RPi 5B Nom.")
    ax1.plot(xc_s, r_c_wc, "--D", color=ROSE_DARK, linewidth=1.4, markersize=3.2, label="RPi 5B Masked")
    ax1.axhline(10.0, color=SLATE_DARK, linestyle="--", linewidth=1.0, alpha=0.85)
    ax1.text(0.08, 9.05, "10 ms (100 Hz)", color=SLATE_DARK, fontsize=6.2, fontweight="bold")

    ax1.set_xticks(xc_s)
    ax1.set_xticklabels([str(c) for c in cs], fontsize=6.9)
    ax1.set_xlim(-0.35, len(cs) - 0.65)
    ax1.set_ylim(0.0, 13.0)
    ax1.set_xlabel("Channel Count $C$ ($O(C^2 r)$ Mixer)")
    ax1.set_ylabel("Kernel Latency, P99 (ms)")
    ax1.set_title("(b) Channel Scaling $C$", loc="left", fontweight="bold", pad=6)
    ax1.grid(True, linestyle=":", linewidth=0.5, alpha=0.8)
    ax1.legend(frameon=False, facecolor="white", framealpha=0.88, edgecolor="none", loc="upper left", ncol=2, columnspacing=0.5, fontsize=6.0, handlelength=1.2, borderpad=0.2)

    # ------------------------------------------------------------------
    # Panel (c): Modbus/TCP E2E Breakdown vs. Kernel-Only 2C Contention
    # ------------------------------------------------------------------
    ax2 = axes[2]
    o_m = orin_e2e["modbus_loopback_e2e"]
    r_m = rpi_e2e["modbus_loopback_e2e"]

    labels_c = ["Orin\nLocal", "RPi 5B\nLocal"]
    xc_list = [0.0, 1.0]
    mod_bars = [o_m["stage_model_plus_crc"]["mean_ms"], r_m["stage_model_plus_crc"]["mean_ms"]]
    proto_bars = [
        o_m["stage_ingest_parse"]["mean_ms"] + o_m["stage_thread_queue_sched"]["mean_ms"] + o_m["stage_serialize_tx"]["mean_ms"],
        r_m["stage_ingest_parse"]["mean_ms"] + r_m["stage_thread_queue_sched"]["mean_ms"] + r_m["stage_serialize_tx"]["mean_ms"],
    ]
    other_bars = [record["e2e_sensor_to_controller_rtt"]["mean_ms"] - model - proto
                  for record, model, proto in zip((o_m, r_m), mod_bars, proto_bars)]
    net_bars = [0.0, 0.0]
    kern_bars = [0.0, 0.0]

    if lan_e2e is not None:
        labels_c.append("Remote\nWi-Fi P50")
        xc_list.append(2.0)
        lan_tot = lan_e2e["lan_e2e_rtt_all"]["p50_ms"]
        mod_bars.append(0.0)
        proto_bars.append(0.0)
        net_bars.append(lan_tot)
        other_bars.append(0.0)
        kern_bars.append(0.0)

    # Add Core-Pinned (OMP=1) 2-Core Loaded Nominal kernel-only bars visually separated
    o_pin = orin_e2e["contention_and_thermal_soak"].get("pinned_loaded_nominal")
    r_pin = (
        rpi_e2e["contention_and_thermal_soak"].get("omp1_pinned_loaded_nominal")
        or rpi_e2e["contention_and_thermal_soak"].get("pinned_loaded_nominal")
    )
    has_pin = bool(o_pin and r_pin)
    if has_pin:
        sep_x = xc_list[-1] + 0.68
        xc_list.extend([xc_list[-1] + 1.35, xc_list[-1] + 2.35])
        labels_c.extend(["Orin\n2C-Pin", "RPi 5B\n2C-Pin"])
        mod_bars.extend([0.0, 0.0])
        proto_bars.extend([0.0, 0.0])
        net_bars.extend([0.0, 0.0])
        other_bars.extend([0.0, 0.0])
        kern_bars.extend([o_pin["mean_ms"], r_pin["mean_ms"]])

    xc = np.array(xc_list, dtype=float)
    mod_arr = np.array(mod_bars)
    proto_arr = np.array(proto_bars)
    other_arr = np.array(other_bars)
    net_arr = np.array(net_bars)
    kern_arr = np.array(kern_bars)

    ax2.bar(xc, mod_arr, width=0.56, color=BLUE_DARK, label="Model+CRC")
    ax2.bar(xc, proto_arr, bottom=mod_arr, width=0.56, color=BLUE_MID, label="Modbus/Queue")
    ax2.bar(xc, other_arr, bottom=mod_arr + proto_arr, width=0.56, color=SLATE_LIGHT, label="Other local")
    if np.any(net_arr > 0):
        ax2.bar(xc, net_arr, bottom=mod_arr + proto_arr, width=0.56, color=SLATE_MID, label="Wi-Fi RTT")
    if np.any(kern_arr > 0):
        ax2.bar(xc, kern_arr, width=0.56, color=ROSE_DARK, label="Kernel 2C-Pin")

    totals = mod_arr + proto_arr + other_arr + net_arr + kern_arr
    for xi, tot, lbl_name in zip(xc, totals, labels_c):
        lbl = f"{tot:.2f} ms\n(median RTT)" if lbl_name.startswith("Remote") else f"{tot:.2f}"
        x_pos = xi - 0.14 if lbl_name.startswith("Remote") else xi
        ax2.text(x_pos, tot + 0.25, lbl, ha="center", va="bottom", fontsize=5.5 if lbl_name.startswith("Remote") else 6.3, fontweight="bold")

    ymax_c = max(totals) * 1.44
    if has_pin:
        ax2.axvline(sep_x, color=SLATE_MID, linestyle="--", linewidth=0.9, alpha=0.85)
        ax2.text(0.55, ymax_c * 0.92, "E2E Modbus/TCP", ha="center", va="top", fontsize=6.1, fontweight="bold", color=BLUE_DARK)
        ax2.text(0.5 * (xc[-2] + xc[-1]), 4.35, "Kernel-only\n(2C loaded)", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=ROSE_DARK)

    ax2.set_xticks(xc)
    ax2.set_xticklabels(labels_c, fontsize=6.3)
    ax2.set_xlim(-0.55, xc[-1] + 0.55)
    ax2.set_ylim(0.0, ymax_c)
    ax2.set_ylabel("Latency (ms)")
    ax2.set_title("(c) Modbus E2E & Contention", loc="left", fontweight="bold", pad=6)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.8)
    ax2.legend(frameon=False, facecolor="white", framealpha=0.88, edgecolor="none", loc="upper right", fontsize=5.8, handlelength=1.0, labelspacing=0.18, borderpad=0.15)

    if output_dir is not None:
        fig.savefig(output_dir / "fig8_edge_hardware.pdf", bbox_inches="tight")
        plt.close(fig)
        return

    out_pdf = RES_DIR / "fig_edge_hardware_comparison.pdf"
    out_png = RES_DIR / "fig_edge_hardware_comparison.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close(fig)

    shutil.copy2(out_pdf, REPO_ROOT / "figures" / "fig8_edge_hardware.pdf")
    shutil.copy2(out_png, REPO_ROOT / "figures" / "fig8_edge_hardware.png")
    shutil.copy2(out_pdf, REPO_ROOT / "manuscript" / "fig8_edge_hardware.pdf")
    print(f"Generated & synced Fig. 8 -> {out_pdf}")


if __name__ == "__main__":
    main()
