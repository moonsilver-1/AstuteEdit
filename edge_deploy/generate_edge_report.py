"""Cross-Board Real-Hardware Edge Report, IEEEtran LaTeX Tables & Vector Figure Generator.

Reads all `edge_benchmark_*.json` files under `edge_deploy/results/` (or explicit paths),
and produces:
  1. `edge_summary.md`                 - Human-readable cross-board Markdown comparison
  2. `edge_tables_ieeetran.tex`        - Publication-grade IEEEtran booktabs LaTeX tables
  3. `fig_edge_hardware_comparison.pdf` & `.png` (600 DPI) - Multi-panel vector figure
     using colorblind-safe Okabe-Ito palette and IEEE double-column dimensions (7.0 in).

Usage:
  python edge_deploy/generate_edge_report.py
  python edge_deploy/generate_edge_report.py --inputs edge_deploy/results/edge_benchmark_rpi5b.json edge_deploy/results/edge_benchmark_jetson_orin_nano.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

# Okabe-Ito colorblind-safe palette
OKABE_ITO = [
    "#0072B2",  # Blue (AstuteEdit Nominal)
    "#D55E00",  # Vermilion (AstuteEdit WCET)
    "#009E73",  # Bluish green (GDN)
    "#CC79A7",  # Reddish purple (SAITS)
    "#E69F00",  # Orange (AnomalyTransformer)
    "#56B4E9",  # Sky blue (TranAD)
    "#333333",  # Charcoal (ModernTCN)
]


def _friendly_board_name(data: Dict[str, Any], fallback_stem: str) -> str:
    plat = data.get("platform", {})
    tag = plat.get("board_tag", "")
    ram = plat.get("ram_total_gb")
    if isinstance(ram, (int, float)) and ram > 0:
        nom_ram = 8 if 6.5 <= ram <= 8.5 else (4 if 3.2 <= ram <= 4.5 else int(round(ram)))
        ram_s = f" ({nom_ram}GB)"
    else:
        ram_s = ""
    if tag == "jetson_orin_nano":
        mode = plat.get("jetson_nvpmodel", "")
        mode_short = ""
        if mode:
            for tok in ("MAXN_SUPER", "25W", "15W", "7W"):
                if tok in mode.upper():
                    mode_short = f", {tok}"
                    break
        return f"Jetson Orin Nano{ram_s}{mode_short}"
    if tag == "rpi5b":
        return f"Raspberry Pi 5B{ram_s}"
    if tag == "rpi4b":
        return f"Raspberry Pi 4B{ram_s}"
    if tag.startswith("windows_") or tag.startswith("linux_x86"):
        return f"x86-64 Host{ram_s}"
    model = plat.get("board_model") or plat.get("cpu_model") or fallback_stem
    return str(model)[:24]


def _short_plot_label(label: str) -> str:
    base = label.split("(")[0].strip()
    base = base.replace("Raspberry Pi ", "RPi ")
    base = base.replace("Jetson Orin Nano", "Orin Nano")
    return base[:16]


def _fmt_best_second(values: List[Optional[float]], lower_is_better: bool = True, fmt: str = "{:.3f}") -> List[str]:
    """Return LaTeX-formatted strings with best bolded and second-best underlined."""
    valid = [(i, v) for i, v in enumerate(values) if v is not None and math.isfinite(v)]
    valid_sorted = sorted(valid, key=lambda kv: kv[1], reverse=(not lower_is_better))
    best_i = valid_sorted[0][0] if len(valid_sorted) >= 1 else -1
    sec_i = valid_sorted[1][0] if len(valid_sorted) >= 2 else -1

    out = []
    for i, v in enumerate(values):
        if v is None or not math.isfinite(v):
            out.append("--")
            continue
        s = fmt.format(v)
        if i == best_i:
            out.append(rf"\textbf{{{s}}}")
        elif i == sec_i:
            out.append(rf"\underline{{{s}}}")
        else:
            out.append(s)
    return out


def _escape_tex(text: str) -> str:
    return text.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def build_markdown_report(records: List[Tuple[str, Dict[str, Any]]]) -> str:
    lines: List[str] = []
    lines.append("# AstuteEdit-Mamba Real-Hardware Edge Deployment Report\n")

    # 1. Platform Overview
    lines.append("## 1. Tested Edge Platforms\n")
    lines.append("| Platform | Arch | RAM (GB) | PyTorch | Power Sensor | Idle Power (W) | Temp Start/End (C) |")
    lines.append("| :--- | :--- | ---: | :--- | :--- | ---: | :--- |")
    for label, d in records:
        p = d.get("platform", {})
        idle_w = d.get("idle_telemetry", {}).get("power_total_mean_w")
        idle_s = f"{idle_w:.2f}" if isinstance(idle_w, (int, float)) else "N/A"
        ts = d.get("temp_start_c")
        te = d.get("temp_end_c")
        temp_s = f"{ts:.1f} -> {te:.1f}" if (ts is not None and te is not None) else "N/A"
        lines.append(
            f"| {label} | {p.get('arch', 'N/A')} | {p.get('ram_total_gb', 'N/A')} | "
            f"{d.get('torch_version', 'N/A')} | {d.get('power_sensor') or 'N/A'} | {idle_s} | {temp_s} |"
        )

    # 2. Per-Topology Real-Time Summary
    lines.append("\n## 2. Per-Topology Real-Time Inference, Power & Commissioning (1-Thread CPU)\n")
    lines.append(
        "| Platform | Dataset | C | Nom Mean (ms) | Nom P99 (ms) | WCET Mean (ms) | WCET P99 (ms) | "
        "E2E CRC (ms) | Power (W) | Energy Nom (mJ/tick) | Energy WCET (mJ/tick) | Comm Ridge (s) | Comm Full (s) | RSS (MB) |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, d in records:
        for ds, r in d.get("datasets", {}).items():
            n = r["astute_nominal_jit"]
            w = r["astute_wcet_jit"]
            e2e = r.get("astute_e2e_crc_step", {}).get("mean_ms") if r.get("astute_e2e_crc_step") else None
            pn = r.get("power_nominal", {})
            pw = r.get("power_wcet", {})
            p_w = pn.get("power_total_mean_w") if pn.get("available") else None
            en_mj = pn.get("energy_total_mj_per_tick") if pn.get("available") else None
            ew_mj = pw.get("energy_total_mj_per_tick") if pw.get("available") else None
            cm = r.get("commissioning_cpu") or {}
            rss = r.get("process_rss_mb")
            comm_r_s = f"{cm['scaler_plus_ridge_s']:.3f}" if "scaler_plus_ridge_s" in cm else "N/A"
            comm_f_s = f"{cm['total_s']:.3f}" if "total_s" in cm else "N/A"
            e2e_s = f"{e2e:.3f}" if e2e is not None else "N/A"
            p_s = f"{p_w:.2f}" if p_w is not None else "N/A"
            en_s = f"{en_mj:.3f}" if en_mj is not None else "N/A"
            ew_s = f"{ew_mj:.3f}" if ew_mj is not None else "N/A"
            rss_s = f"{rss:.1f}" if rss is not None else "N/A"
            lines.append(
                f"| {label} | {ds} | {r['n_channels']} | {n['mean_ms']:.3f} | {n['p99_ms']:.3f} | "
                f"{w['mean_ms']:.3f} | {w['p99_ms']:.3f} | "
                f"{e2e_s} | {p_s} | {en_s} | {ew_s} | {comm_r_s} | {comm_f_s} | {rss_s} |"
            )

    # 3. Horizon Scaling per Board
    lines.append("\n## 3. Lookback Horizon Scaling (C=86 HAI-23.05, 1-Thread CPU)\n")
    for label, d in records:
        hai = d.get("datasets", {}).get("hai23") or next(iter(d.get("datasets", {}).values()), None)
        if not hai or len(hai.get("horizon_scaling", {})) <= 2:
            continue
        hscale = hai["horizon_scaling"]
        first_m = next(iter(hscale.values()))
        horizons = sorted((int(k) for k in first_m.keys()))
        lines.append(f"### {label} (C={hai['n_channels']})\n")
        hdr = " | ".join(f"L={L} (ms)" for L in horizons)
        sep = " | ".join("---:" for _ in horizons)
        lines.append(f"| Model | {hdr} | Scale (L{horizons[-1]}/L{horizons[0]}) | L{horizons[-1]} Energy (mJ/tick) |")
        lines.append(f"| :--- | {sep} | ---: | ---: |")
        for mname, mdict in hscale.items():
            vals = " | ".join(f"{mdict[str(L)]['mean_ms']:.3f}" for L in horizons)
            ratio = mdict[str(horizons[-1])]["mean_ms"] / max(1e-9, mdict[str(horizons[0])]["mean_ms"])
            p_end = (mdict[str(horizons[-1])].get("power") or {})
            e_str = f"{p_end['energy_total_mj_per_tick']:.3f}" if p_end.get("available") else "N/A"
            lines.append(f"| {mname} | {vals} | {ratio:.2f}x | {e_str} |")
        lines.append("")

    # 4. CPU vs CUDA GPU Comparison (if present)
    cuda_rows = []
    for label, d in records:
        hai = d.get("datasets", {}).get("hai23") or next(iter(d.get("datasets", {}).values()), None)
        if hai and "cuda_fp32" in hai:
            cuda_rows.append((label, d, hai))
    if cuda_rows:
        lines.append("## 4. 1-Thread CPU vs. CUDA GPU Comparison (HAI-23.05, C=86, B=1)\n")
        lines.append("| Platform & Backend | Nom Mean (ms) | Nom P99 (ms) | WCET Mean (ms) | WCET P99 (ms) | Nom Power (W) | Nom Energy (mJ/tick) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label, d, hai in cuda_rows:
            arch_s = str(d.get("platform", {}).get("arch", "")).lower()
            cpu_tag = "1-Thread ARM CPU" if ("aarch64" in arch_s or "arm" in arch_s) else "1-Thread CPU"
            for backend_name, n, w, pn in [
                (f"{label} [{cpu_tag}]", hai["astute_nominal_jit"], hai["astute_wcet_jit"], hai.get("power_nominal", {})),
                (
                    f"{label} [CUDA {hai['cuda_fp32']['device_name']}]",
                    hai["cuda_fp32"]["astute_nominal_jit"],
                    hai["cuda_fp32"]["astute_wcet_jit"],
                    hai["cuda_fp32"].get("power_nominal", {}),
                ),
            ]:
                p_s = f"{pn['power_total_mean_w']:.2f}" if pn.get("available") else "N/A"
                e_s = f"{pn['energy_total_mj_per_tick']:.3f}" if pn.get("available") else "N/A"
                lines.append(
                    f"| {backend_name} | {n['mean_ms']:.3f} | {n['p99_ms']:.3f} | "
                    f"{w['mean_ms']:.3f} | {w['p99_ms']:.3f} | {p_s} | {e_s} |"
                )
        lines.append("")

    return "\n".join(lines) + "\n"


def build_latex_tables(records: List[Tuple[str, Dict[str, Any]]]) -> str:
    tex: List[str] = []
    tex.append("% Auto-generated publication-grade IEEEtran booktabs tables for real ARM/Jetson edge hardware")
    tex.append("% Requires: \\usepackage{booktabs}\n")

    # Table 1: Cross-Platform Edge Real-Time, Power, Energy & Commissioning (HAI-23.05, C=86)
    tex.append(r"\begin{table*}[t]")
    tex.append(r"\centering")
    tex.append(r"\caption{Real-Hardware Edge Deployment Profiling Across Industrial Topologies (1-Thread FP32 TorchScript)}")
    tex.append(r"\label{tab:edge_real_hardware}")
    tex.append(r"\scriptsize")
    tex.append(r"\renewcommand{\arraystretch}{1.08}")
    tex.append(r"\begin{tabular}{@{}llccccccccc@{}}")
    tex.append(r"\toprule")
    tex.append(
        r"Edge Platform & Dataset ($C$) & Nom.\ (ms) & Nom.\ P99 & WCET (ms) & WCET P99 & "
        r"E2E CRC & Power (W) & Energy (mJ/tick) & Comm.\ (s) & RSS (MB) \\"
    )
    tex.append(r"\midrule")

    for idx_b, (label, d) in enumerate(records):
        if idx_b > 0:
            tex.append(r"\midrule")
        for ds, r in d.get("datasets", {}).items():
            n = r["astute_nominal_jit"]
            w = r["astute_wcet_jit"]
            e2e = r.get("astute_e2e_crc_step", {}).get("mean_ms") if r.get("astute_e2e_crc_step") else None
            pn = r.get("power_nominal", {})
            p_s = f"{pn['power_total_mean_w']:.2f}" if pn.get("available") else "--"
            e_s = f"{pn['energy_total_mj_per_tick']:.3f}" if pn.get("available") else "--"
            cm = r.get("commissioning_cpu") or {}
            c_s = f"{cm['scaler_plus_ridge_s']:.3f}" if "scaler_plus_ridge_s" in cm else "--"
            rss_s = f"{r['process_rss_mb']:.1f}" if r.get("process_rss_mb") is not None else "--"
            e2e_s = f"{e2e:.3f}" if e2e is not None else "--"
            tex.append(
                f"{_escape_tex(label)} & \\texttt{{{_escape_tex(ds)}}} ({r['n_channels']}) & "
                f"{n['mean_ms']:.3f} & {n['p99_ms']:.3f} & {w['mean_ms']:.3f} & {w['p99_ms']:.3f} & "
                f"{e2e_s} & {p_s} & {e_s} & {c_s} & {rss_s} \\\\"
            )
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table*}")
    tex.append("")

    # Table 2: Horizon Scaling on Each Real Hardware Board (with bold best & underline second-best)
    model_order = [
        ("GDN", "GDN"),
        ("AnomalyTransformer", "AnomalyTrans."),
        ("SAITS", "SAITS"),
        ("TranAD", "TranAD"),
        ("ModernTCN", "ModernTCN"),
        ("AstuteEdit_Nominal", r"\textbf{AstuteEdit (Nom.)}"),
        ("AstuteEdit_WCET", r"\textbf{AstuteEdit (WCET)}"),
    ]
    for label, d in records:
        hai = d.get("datasets", {}).get("hai23") or next(iter(d.get("datasets", {}).values()), None)
        if not hai or len(hai.get("horizon_scaling", {})) <= 2:
            continue
        hscale = hai["horizon_scaling"]
        present = [(k, disp) for k, disp in model_order if k in hscale]
        l32_vals = [hscale[k].get("32", {}).get("mean_ms") for k, _ in present]
        l128_vals = [hscale[k].get("128", {}).get("mean_ms") for k, _ in present]
        l512_vals = [hscale[k].get("512", {}).get("mean_ms") for k, _ in present]
        e512_vals = [
            (hscale[k].get("512", {}).get("power") or {}).get("energy_total_mj_per_tick")
            if (hscale[k].get("512", {}).get("power") or {}).get("available")
            else None
            for k, _ in present
        ]
        f32 = _fmt_best_second(l32_vals, lower_is_better=True, fmt="{:.2f}")
        f128 = _fmt_best_second(l128_vals, lower_is_better=True, fmt="{:.2f}")
        f512 = _fmt_best_second(l512_vals, lower_is_better=True, fmt="{:.2f}")
        fe512 = _fmt_best_second(e512_vals, lower_is_better=True, fmt="{:.2f}")
        has_e = any(v is not None for v in e512_vals)

        tag_safe = d.get("platform", {}).get("board_tag", "edge").replace("-", "_")
        tex.append(r"\begin{table}[t]")
        tex.append(r"\centering")
        tex.append(
            f"\\caption{{Lookback Horizon Scaling on {_escape_tex(label)} ($C={hai['n_channels']}$, 1-Thread FP32)}}"
        )
        tex.append(f"\\label{{tab:horizon_{tag_safe}}}")
        tex.append(r"\scriptsize")
        tex.append(r"\renewcommand{\arraystretch}{1.06}")
        if has_e:
            tex.append(r"\begin{tabular}{@{}lccccc@{}}")
            tex.append(r"\toprule")
            tex.append(r"Method & $L{=}32$ & $L{=}128$ & $L{=}512$ & Scale & $E_{512}$ (mJ) \\")
        else:
            tex.append(r"\begin{tabular}{@{}lcccc@{}}")
            tex.append(r"\toprule")
            tex.append(r"Method & $L{=}32$ (ms) & $L{=}128$ (ms) & $L{=}512$ (ms) & Scale \\")
        tex.append(r"\midrule")
        for idx_m, (k, disp) in enumerate(present):
            if k == "AstuteEdit_Nominal":
                tex.append(r"\midrule")
            v32 = l32_vals[idx_m]
            v512 = l512_vals[idx_m]
            sc_s = f"{(v512 / v32):.2f}$\\times$" if (v32 and v512) else "--"
            if has_e:
                tex.append(f"{disp} & {f32[idx_m]} & {f128[idx_m]} & {f512[idx_m]} & {sc_s} & {fe512[idx_m]} \\\\")
            else:
                tex.append(f"{disp} & {f32[idx_m]} & {f128[idx_m]} & {f512[idx_m]} & {sc_s} \\\\")
        tex.append(r"\bottomrule")
        tex.append(r"\end{tabular}")
        tex.append(r"\end{table}")
        tex.append("")

    return "\n".join(tex)


def build_comparison_figure(records: List[Tuple[str, Dict[str, Any]]], out_dir: Path) -> Optional[Tuple[Path, Path]]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        print(f"[Report] Skipping figure generation (matplotlib unavailable: {exc})")
        return None

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.18, top=0.84, wspace=0.34)

    # Panel (a): Horizon Scaling on primary edge board (prefer ARM board if present)
    ax0 = axes[0]
    primary_label, primary_data = records[0]
    for lbl, dat in records:
        if dat.get("platform", {}).get("board_tag") in ("rpi5b", "jetson_orin_nano"):
            primary_label, primary_data = lbl, dat
            break
    hai = primary_data.get("datasets", {}).get("hai23") or next(iter(primary_data.get("datasets", {}).values()))
    hscale = hai.get("horizon_scaling", {})
    plot_models = [
        ("AstuteEdit_Nominal", "AstuteEdit (Nom.)", OKABE_ITO[0], "o", "-"),
        ("AstuteEdit_WCET", "AstuteEdit (WCET)", OKABE_ITO[1], "s", "--"),
        ("GDN", "GDN", OKABE_ITO[2], "^", ":"),
        ("SAITS", "SAITS", OKABE_ITO[3], "D", "-."),
        ("AnomalyTransformer", "AnomalyTrans.", OKABE_ITO[4], "v", "-."),
        ("TranAD", "TranAD", OKABE_ITO[5], "P", ":"),
        ("ModernTCN", "ModernTCN", OKABE_ITO[6], "X", "--"),
    ]
    all_y0: List[float] = []
    for mkey, mdisp, col, mk, ls in plot_models:
        if mkey not in hscale:
            continue
        xs = sorted(int(k) for k in hscale[mkey].keys())
        ys = [hscale[mkey][str(L)]["mean_ms"] for L in xs]
        all_y0.extend(ys)
        lw = 1.8 if mkey.startswith("AstuteEdit") else 1.15
        ax0.plot(xs, ys, label=mdisp, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=3.4)
    ax0.set_xscale("log", base=2)
    ax0.set_yscale("log")
    if all_y0:
        ax0.set_ylim(min(all_y0) * 0.65, max(all_y0) * 9.5)
    ax0.set_xticks([32, 64, 128, 256, 512])
    ax0.set_xticklabels(["32", "64", "128", "256", "512"])
    ax0.set_xlabel("Lookback Horizon $L$")
    ax0.set_ylabel("1-Thread Latency (ms)")
    ax0.set_title(f"(a) Scaling ({_short_plot_label(primary_label)})", loc="left", fontweight="bold", fontsize=8.2, pad=7)
    ax0.grid(True, which="both", linestyle=":", alpha=0.35)
    ax0.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", loc="upper left", ncol=2, columnspacing=0.6, fontsize=5.6, handlelength=1.2, labelspacing=0.18, borderpad=0.22)

    # Panel (b): Cross-Platform Latency Across Datasets (Nominal vs WCET)
    ax1 = axes[1]
    ds_keys = list(primary_data.get("datasets", {}).keys())
    x_pos = np.arange(len(ds_keys))
    n_boards = len(records)
    bar_w = min(0.32, 0.72 / max(1, n_boards * 2))
    max_y1 = 0.0
    for b_idx, (lbl, dat) in enumerate(records):
        short_lbl = _short_plot_label(lbl)
        nom_vals = [dat["datasets"][ds]["astute_nominal_jit"]["mean_ms"] if ds in dat["datasets"] else 0.0 for ds in ds_keys]
        wcet_vals = [dat["datasets"][ds]["astute_wcet_jit"]["mean_ms"] if ds in dat["datasets"] else 0.0 for ds in ds_keys]
        max_y1 = max(max_y1, max(nom_vals + wcet_vals + [0.1]))
        offset_n = (2 * b_idx - n_boards + 0.5) * bar_w
        offset_w = (2 * b_idx + 1 - n_boards + 0.5) * bar_w
        c_n = OKABE_ITO[(2 * b_idx) % len(OKABE_ITO)]
        c_w = OKABE_ITO[(2 * b_idx + 1) % len(OKABE_ITO)]
        ax1.bar(x_pos + offset_n, nom_vals, width=bar_w, label=f"{short_lbl} Nom.", color=c_n, alpha=0.92)
        ax1.bar(x_pos + offset_w, wcet_vals, width=bar_w, label=f"{short_lbl} WCET", color=c_w, alpha=0.84, hatch="//", edgecolor="white", linewidth=0.4)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([ds.upper() for ds in ds_keys])
    ax1.set_ylim(0.0, max_y1 * 1.48)
    ax1.set_ylabel("Per-Tick Latency (ms)")
    ax1.set_title("(b) Per-Topology Latency", loc="left", fontweight="bold", fontsize=8.2, pad=7)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax1.legend(frameon=False, loc="upper center", ncol=2, columnspacing=0.7, fontsize=6.0, handlelength=1.1)

    # Panel (c): Energy per Tick (mJ/tick) if board power available, else Commissioning Time Breakdown
    ax2 = axes[2]
    has_power = any(
        (dat["datasets"].get("hai23") or next(iter(dat["datasets"].values()))).get("power_nominal", {}).get("available")
        for _, dat in records
    )
    if has_power:
        b_labels = []
        e_nom = []
        e_wcet = []
        for lbl, dat in records:
            r_h = dat["datasets"].get("hai23") or next(iter(dat["datasets"].values()))
            pn = r_h.get("power_nominal", {})
            pw = r_h.get("power_wcet", {})
            if pn.get("available"):
                b_labels.append(_short_plot_label(lbl))
                e_nom.append(pn["energy_total_mj_per_tick"])
                e_wcet.append(pw.get("energy_total_mj_per_tick", 0.0))
        xp = np.arange(len(b_labels))
        ax2.bar(xp - 0.17, e_nom, width=0.32, color=OKABE_ITO[0], label="Nominal ($g_t=0$)")
        ax2.bar(xp + 0.17, e_wcet, width=0.32, color=OKABE_ITO[1], label="WCET ($g_t=1$)")
        ax2.set_xticks(xp)
        ax2.set_xticklabels(b_labels)
        ax2.set_ylim(0.0, max(e_nom + e_wcet + [0.1]) * 1.35)
        ax2.set_ylabel("Energy / Tick (mJ)")
        ax2.set_title("(c) Energy (HAI-23, $C{=}86$)", loc="left", fontweight="bold", fontsize=8.2, pad=7)
        ax2.legend(frameon=False, loc="upper right", fontsize=6.5)
    else:
        b_labels = []
        ridge_vals = []
        full_vals = []
        for lbl, dat in records:
            r_h = dat["datasets"].get("hai23") or next(iter(dat["datasets"].values()))
            cm = r_h.get("commissioning_cpu") or {}
            b_labels.append(_short_plot_label(lbl))
            ridge_vals.append(cm.get("scaler_plus_ridge_s", 0.0))
            full_vals.append(cm.get("total_s", 0.0))
        xp = np.arange(len(b_labels))
        ax2.bar(xp - 0.17, ridge_vals, width=0.32, color=OKABE_ITO[2], label="Scaler + Ridge")
        ax2.bar(xp + 0.17, full_vals, width=0.32, color=OKABE_ITO[0], label="Full Zero-Backprop")
        ax2.set_xticks(xp)
        ax2.set_xticklabels(b_labels)
        ax2.set_ylim(0.0, max(ridge_vals + full_vals + [0.1]) * 1.35)
        ax2.set_ylabel("Wall-Clock Time (s)")
        ax2.set_title("(c) Edge Commissioning", loc="left", fontweight="bold", fontsize=8.2, pad=7)
        ax2.legend(frameon=False, loc="upper left", fontsize=6.5)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.35)

    pdf_path = out_dir / "fig_edge_hardware_comparison.pdf"
    png_path = out_dir / "fig_edge_hardware_comparison.png"
    fig.savefig(pdf_path, dpi=600)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    return pdf_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate cross-board edge Markdown/LaTeX report and vector figure.")
    parser.add_argument("--inputs", nargs="*", default=None, help="Explicit edge benchmark JSON paths.")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "edge_deploy" / "results"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.inputs:
        paths = [Path(p) for p in args.inputs]
    else:
        paths = sorted(out_dir.glob("edge_benchmark_*.json"))
        if not paths:
            fallback = REPO_ROOT / "edge_deploy" / "edge_benchmark_results.json"
            if fallback.exists():
                paths = [fallback]

    if not paths:
        raise FileNotFoundError("No edge benchmark JSON files found under edge_deploy/results/ or edge_deploy/.")

    records: List[Tuple[str, Dict[str, Any]]] = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        records.append((_friendly_board_name(data, p.stem), data))

    md_path = out_dir / "edge_summary.md"
    tex_path = out_dir / "edge_tables_ieeetran.tex"

    md_path.write_text(build_markdown_report(records), encoding="utf-8")
    tex_path.write_text(build_latex_tables(records), encoding="utf-8")
    fig_paths = build_comparison_figure(records, out_dir)

    print(f"[Report] Processed {len(records)} hardware profile(s): {[r[0] for r in records]}")
    print(f"  -> Markdown : {md_path}")
    print(f"  -> LaTeX    : {tex_path}")
    if fig_paths is not None:
        print(f"  -> Vector   : {fig_paths[0]}")
        print(f"  -> PNG 600  : {fig_paths[1]}")


if __name__ == "__main__":
    main()
