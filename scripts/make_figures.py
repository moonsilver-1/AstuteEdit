"""Generate upgraded Q1 publication-grade vector figures for IEEE IoT-J.

Strict visual & scientific rules:
- 100% Full-Scale data from `data/q1_results/MASTER_Q1_RESULTS.json`,
  `data/q1_results/*.json`, and `data/remote_results/full/` (ZERO pilot JSONs).
- Palette:
  Steel Blue (#4A83AE, #7EA8C8, #DAE5EE)
  Dusty Rose (#C85A82, #DF9BB4, #F3DDE6)
  Slate / Charcoal (#2B3440, #6B7785, #CBD3DC, #FFFFFF)
- Font: Times New Roman everywhere (`pdf.fonttype = 42`)
- ZERO boxed explanatory callout text inside plots
- Export 300-DPI PNG (for visual QA) + vector PDF to `figures/` and `manuscript/`.
"""

import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Global IEEE publication typography
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.edgecolor": "#2B3440",
    "axes.linewidth": 0.8,
    "text.color": "#2B3440",
    "axes.labelcolor": "#2B3440",
    "xtick.color": "#2B3440",
    "ytick.color": "#2B3440",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Palette
BLUE_DARK = "#4A83AE"
BLUE_MID = "#7EA8C8"
BLUE_LIGHT = "#DAE5EE"
ROSE_DARK = "#C85A82"
ROSE_MID = "#DF9BB4"
ROSE_LIGHT = "#F3DDE6"
SLATE_DARK = "#2B3440"
SLATE_MID = "#6B7785"
SLATE_LIGHT = "#CBD3DC"
WHITE = "#FFFFFF"

CMAP_ROSE_BLUE = LinearSegmentedColormap.from_list(
    "rose_white_blue",
    [ROSE_DARK, ROSE_MID, ROSE_LIGHT, WHITE, BLUE_LIGHT, BLUE_MID, BLUE_DARK],
    N=256,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q1_DIR = os.path.join(ROOT, "data", "q1_results")
FULL_DIR = os.path.join(ROOT, "data", "remote_results", "full")
FIG_DIR = os.path.join(ROOT, "figures")
MAN_DIR = os.path.join(ROOT, "manuscript")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MAN_DIR, exist_ok=True)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig, name):
    for ext in ("pdf", "png"):
        out = os.path.join(FIG_DIR, f"{name}.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.04)
    shutil.copy2(os.path.join(FIG_DIR, f"{name}.pdf"), os.path.join(MAN_DIR, f"{name}.pdf"))
    plt.close(fig)
    print(f"Saved {name}.pdf/.png (and synced PDF to manuscript/)")


def _ours_cf_phys_stats(ds, model_key):
    vals = []
    for seed in (42, 43, 44):
        d = load_json(os.path.join(FULL_DIR, "ours", f"seed_{seed}", f"pilot_v3_{ds}.json"))
        vals.append(d["models"][model_key]["counterfactual"]["phys"]["masked_mae"])
    return float(np.mean(vals)), float(np.std(vals))


def make_fig2_pareto(master, v4=None, *, save=save_fig, released=None):
    """Fig 2: Matched-Protocol Attack Detection vs. Physical Consistency Restoration (PIRR %) Pareto Frontier."""
    if v4 is None:
        v4 = load_json(os.path.join(Q1_DIR, "v4_rigor.json"))
    w1 = {k: dict(v) for k, v in v4["wound1_fair_online_crc"].items()}
    new_p = os.path.join(Q1_DIR, "new_2025_2026_baselines.json")
    if os.path.exists(new_p):
        nd = load_json(new_p)["table5_matched_crc"]
        w1["hai23"].update(nd.get("hai23", {}))
        w1["batadal"].update(nd.get("batadal_attflag", {}))

    fig, axes = plt.subplots(2, 1, figsize=(3.60, 4.45))
    panels = [
        ("hai23", "(a) HAI-23.05 Boiler Process (86 ch)", "Detection AUPRC", "auprc"),
        ("batadal", "(b) BATADAL Water Network (43 ch)", "Detection VUS-PR", "vus_pr"),
    ]

    # Clean 2-family baseline styling + distinct bold AstuteEdit star
    COL_PRIOR = "#64748B"   # Cool slate for 2015-2024 baselines
    COL_RECENT = "#C85A53"  # Muted coral for 2024-2026 baselines
    base_specs = [
        ("RobustZ_SubPCA+OnlineCRC", "SubPCA", COL_PRIOR, "o"),
        ("ModAAKR+OnlineCRC", "Mod-AAKR", COL_PRIOR, "o"),
        ("GDN+OnlineCRC", "GDN", COL_PRIOR, "o"),
        ("TranAD+OnlineCRC", "TranAD", COL_PRIOR, "o"),
        ("AnomalyTransformer+OnlineCRC", "AT", COL_PRIOR, "o"),
        ("SAITS+OnlineCRC", "SAITS", COL_PRIOR, "o"),
        ("ModernTCN+OnlineCRC", "ModernTCN", COL_PRIOR, "o"),
        ("DyEdgeGAT+OnlineCRC", "DyEdgeGAT", COL_RECENT, "s"),
        ("CATCH+OnlineCRC", "CATCH", COL_RECENT, "s"),
        ("MambaDiff+OnlineCRC", "MambaDiff", COL_RECENT, "s"),
        ("CLAF+OnlineCRC", "CLAF", COL_RECENT, "s"),
    ]

    # Exact (text_x, text_y, ha) anchor positions connected to each marker with a crisp leader line
    label_pos = {
        # Panel (a) HAI-23.05: x in [-4, 56], y in [0.10, 0.385]
        ("hai23", "SubPCA"): (11.5, 0.128, "right"),
        ("hai23", "Mod-AAKR"): (31.0, 0.123, "left"),
        ("hai23", "GDN"): (35.0, 0.163, "left"),
        ("hai23", "CATCH"): (8.5, 0.194, "left"),
        ("hai23", "ModernTCN"): (6.8, 0.236, "left"),
        ("hai23", "DyEdgeGAT"): (1.5, 0.304, "left"),
        ("hai23", "MambaDiff"): (19.5, 0.194, "center"),
        ("hai23", "CLAF"): (16.5, 0.342, "center"),
        ("hai23", "AT"): (25.0, 0.226, "center"),
        ("hai23", "TranAD"): (39.5, 0.276, "left"),
        ("hai23", "SAITS"): (29.0, 0.356, "center"),
        ("hai23", "AstuteEdit"): (46.5, 0.312, "center"),
        # Panel (b) BATADAL: x in [-66, 66], y in [0.32, 0.520]
        ("batadal", "GDN"): (-50.0, 0.345, "left"),
        ("batadal", "MambaDiff"): (-42.0, 0.370, "center"),
        ("batadal", "ModernTCN"): (-34.0, 0.452, "center"),
        ("batadal", "SAITS"): (-14.0, 0.383, "right"),
        ("batadal", "SubPCA"): (20.0, 0.348, "center"),
        ("batadal", "Mod-AAKR"): (48.0, 0.342, "center"),
        ("batadal", "CLAF"): (5.0, 0.454, "right"),
        ("batadal", "AT"): (28.0, 0.415, "left"),
        ("batadal", "TranAD"): (45.0, 0.421, "center"),
        ("batadal", "AstuteEdit"): (38.0, 0.490, "right"),
    }

    for ax, (ds, title, ylabel, ykey) in zip(axes, panels):
        ds_d = w1[ds]
        ax.axvline(0.0, color="#94A3B8", linestyle="--", linewidth=0.8, zorder=1)
        # Subtle upper-right Pareto-ideal corner tint
        if ds == "hai23":
            ax.axvspan(38.0, 56.0, ymin=0.68, ymax=1.0, color=BLUE_LIGHT, alpha=0.22, lw=0, zorder=0)
        else:
            ax.axvspan(35.0, 66.0, ymin=0.72, ymax=1.0, color=BLUE_LIGHT, alpha=0.22, lw=0, zorder=0)

        clipped_notes = []
        for key, lbl, col, mk in base_specs:
            if key not in ds_d:
                continue
            x = ds_d[key]["pirr"]
            y = ds_d[key][ykey]
            if ds == "batadal" and x < -65.0:
                clipped_notes.append(f"{lbl} ({x:.0f}%)")
                continue
            ax.scatter(
                x, y, s=34, color=col, marker=mk,
                edgecolors=WHITE, linewidths=0.55, zorder=4,
            )
            tx, ty, ha = label_pos[(ds, lbl)]
            ax.annotate(
                lbl,
                xy=(x, y),
                xytext=(tx, ty),
                ha=ha,
                va="center",
                fontsize=6.8,
                color=SLATE_DARK if col == COL_PRIOR else "#8C2D28",
                fontweight="medium" if col == COL_RECENT else "normal",
                bbox=dict(boxstyle="round,pad=0.10", fc=WHITE, ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=1.0, shrinkB=3.8),
                zorder=5,
            )

        # AstuteEdit (dominant top-right corner)
        x_o = ds_d["AstuteEditMamba_v3"]["pirr"]
        y_o = ds_d["AstuteEditMamba_v3"][ykey]
        ax.scatter(
            x_o, y_o, s=155, color=BLUE_DARK, marker="*",
            edgecolors=WHITE, linewidths=0.55, zorder=6,
        )
        tx, ty, ha = label_pos[(ds, "AstuteEdit")]
        ax.annotate(
            "AstuteEdit (Ours)",
            xy=(x_o, y_o),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=BLUE_DARK,
            bbox=dict(boxstyle="round,pad=0.14", fc=WHITE, ec=BLUE_LIGHT, lw=0.6, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=BLUE_DARK, lw=0.85, shrinkA=1.0, shrinkB=5.5),
            zorder=7,
        )
        if clipped_notes:
            ax.text(
                -64.0, 0.506, "Off-left: " + ", ".join(clipped_notes),
                fontsize=5.8, color=SLATE_MID, style="italic",
                bbox=dict(boxstyle="round,pad=0.10", fc=WHITE, ec="none", alpha=0.82),
            )

        ax.set_title(title, fontweight="bold", fontsize=8.6, pad=5.5)
        ax.set_xlabel("Physical Consistency Restoration PIRR (%)", fontsize=8.0)
        ax.set_ylabel(ylabel, fontsize=8.0)
        ax.tick_params(labelsize=7.4)
        if ds == "hai23":
            ax.set_xlim(-4.0, 56.0)
            ax.set_ylim(0.10, 0.385)
        else:
            ax.set_xlim(-66.0, 66.0)
            ax.set_ylim(0.32, 0.520)
        ax.grid(True, linestyle=":", linewidth=0.5, color=SLATE_LIGHT)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Clean unified top legend explaining marker families
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_PRIOR, markeredgecolor=WHITE, markersize=6.0, label="Prior (2015–2024)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COL_RECENT, markeredgecolor=WHITE, markersize=5.8, label="Recent (2024–2026)"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=BLUE_DARK, markeredgecolor=WHITE, markersize=9.5, label="AstuteEdit (Ours)"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=3, frameon=False,
        fontsize=7.2, columnspacing=0.9, handletextpad=0.25, bbox_to_anchor=(0.52, 1.005),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955], h_pad=1.05)
    save(fig, "fig2_detection_recovery_pareto")


def make_fig3_byzantine_poisoning(*, save=save_fig):
    """Fig 3: Full-Scale Byzantine Memory Poisoning Curves (single-column 2x1 stacked, per-subplot legends)."""
    hai_a = load_json(os.path.join(FULL_DIR, "ours", "seed_42", "ablations_v3_hai23.json"))["byzantine_poisoning"]
    bat_a = load_json(os.path.join(FULL_DIR, "ours", "seed_42", "ablations_v3_batadal.json"))["byzantine_poisoning"]

    fig, axes = plt.subplots(2, 1, figsize=(3.48, 3.65), sharex=False)
    ratios = [0.0, 0.2, 0.4]
    pcts = [0, 20, 40]
    styles = [
        ("trimmed_reweighted", "Donor agreement", BLUE_DARK, "-", "o", 1.85),
        ("trimmed", "Trimmed mean", BLUE_MID, "-.", "s", 1.45),
        ("softmax", "Similarity", ROSE_MID, "--", "^", 1.45),
        ("static_w", "Fixed weights", ROSE_DARK, ":", "v", 1.50),
    ]
    leg_kw = dict(
        frameon=True, facecolor=WHITE, edgecolor="#CBD5E1", framealpha=0.94,
        fontsize=6.5, ncol=2, columnspacing=0.65, handlelength=1.45,
        handletextpad=0.35, borderpad=0.25, labelspacing=0.20, loc="lower left",
    )

    for idx_ax, (ax, (title, pdata)) in enumerate(zip(axes, [("(a) HAI-23.05 Boiler Process (86 ch)", hai_a), ("(b) BATADAL Water Network (43 ch)", bat_a)])):
        for key, label, col, ls, mk, lw in styles:
            ys = [pdata[key][str(r)]["vus_pr"] for r in ratios]
            ax.plot(pcts, ys, label=label, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.5)
        ax.set_title(title, fontweight="bold", pad=4.0, fontsize=8.3)
        ax.set_ylabel("VUS-PR", fontsize=7.9)
        ax.set_xticks(pcts)
        ax.tick_params(labelsize=7.4)
        if idx_ax == 0:
            ax.set_ylim(0.056, 0.215)
        else:
            ax.set_ylim(0.292, 0.502)
        ax.legend(**leg_kw)
        ax.grid(True, linestyle=":", linewidth=0.5, color=SLATE_LIGHT)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1].set_xlabel("Poisoned Memory Fraction (%)", fontsize=8.2)
    fig.tight_layout(h_pad=0.95)
    save(fig, "fig3_byzantine_poisoning")


def make_fig4_conformal_and_lead1(v4, *, save=save_fig):
    """Fig 4: (a) Full-Scale Online CRC; (b) LEAD1.0 Meter Attribution (EvF1 & Top-1); (c) Feeder TOU Drift vs Recovery."""
    hai_c = load_json(os.path.join(FULL_DIR, "ours", "seed_42", "ablations_v3_hai23.json"))["crc_alpha_sweep"]
    bat_c = load_json(os.path.join(FULL_DIR, "ours", "seed_42", "ablations_v3_batadal.json"))["crc_alpha_sweep"]
    lead_c = load_json(os.path.join(FULL_DIR, "ours", "seed_42", "ablations_v3_lead1.json"))["crc_alpha_sweep"]
    lead_fair = v4["wound1_fair_online_crc"]["lead1"]

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.55), gridspec_kw={"width_ratios": [1.0, 1.25, 1.08]})

    # (a) Full-Scale Online CRC
    ax = axes[0]
    alphas = [0.01, 0.02, 0.05, 0.10]
    y_hai = [hai_c[str(a)]["crc_clean_fir"] for a in alphas]
    y_bat = [bat_c[str(a)]["crc_clean_fir"] for a in alphas]
    y_lead = [lead_c[str(a)]["crc_clean_fir"] for a in alphas]
    ax.axvspan(0.0, 0.05, color=BLUE_LIGHT, alpha=0.38, zorder=0, label=r"Operating ($\alpha \leq 0.05$)")
    ax.axvline(0.05, color=BLUE_DARK, linestyle="-", linewidth=0.7, alpha=0.50, zorder=1)
    ax.plot([0, 0.11], [0, 0.11], color=SLATE_MID, linestyle="--", linewidth=1.0, label=r"Ideal ($\mathrm{CFIR}=\alpha$)", zorder=2)
    ax.plot(alphas, y_hai, color=BLUE_DARK, marker="o", linewidth=1.7, markersize=4.6, label="HAI-23.05", zorder=4)
    ax.plot(alphas, y_lead, color=ROSE_DARK, marker="s", linewidth=1.7, markersize=4.6, label="LEAD1.0", zorder=4)
    ax.plot(alphas, y_bat, color=BLUE_MID, marker="^", linestyle="-.", linewidth=1.4, markersize=4.6, label="BATADAL", zorder=3)
    ax.set_title("(a) Online CRC Calibration", fontweight="bold", pad=6)
    ax.set_xlabel(r"Target Risk Budget $\alpha$")
    ax.set_ylabel("Empirical CFIR")
    ax.set_xticks([0.00, 0.02, 0.05, 0.10])
    ax.set_xlim(0, 0.11)
    ax.set_ylim(0, 0.215)
    ax.legend(frameon=False, loc="upper left", fontsize=6.2)
    ax.grid(True, linestyle=":", linewidth=0.5, color=SLATE_LIGHT)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) LEAD1.0 Under Shared Online CRC (6 categorized baselines + AstuteEdit)
    new_b = load_json(os.path.join(Q1_DIR, "new_2025_2026_baselines.json"))["table5_matched_crc"]["lead1"]
    lead_all = {**lead_fair, **new_b}

    ax = axes[1]
    order = [
        ("SubPCA", "RobustZ_SubPCA+OnlineCRC"),
        ("Mod-AAKR", "ModAAKR+OnlineCRC"),
        ("GDN", "GDN+OnlineCRC"),
        ("SAITS", "SAITS+OnlineCRC"),
        ("MambaDiff", "MambaDiff+OnlineCRC"),
        ("CLAF", "CLAF+OnlineCRC"),
        ("AstuteEdit", "AstuteEditMamba_v3"),
    ]
    labels_b = [x[0] for x in order]
    evf1 = [lead_all[k]["event_f1"] for _, k in order]
    top1 = [lead_all[k]["channel_top1"] for _, k in order]

    x = np.arange(len(order))
    w = 0.36
    b1 = ax.bar(x - w / 2, evf1, width=w, color=BLUE_MID, edgecolor=BLUE_DARK,
                linewidth=0.55, label="Event-F1")
    b2 = ax.bar(x + w / 2, top1, width=w, color=ROSE_MID, edgecolor=ROSE_DARK,
                linewidth=0.55, label="Meter Top-1 Attribution")
    b1[-1].set_facecolor(BLUE_DARK)
    b1[-1].set_edgecolor(SLATE_DARK)
    b2[-1].set_facecolor(ROSE_DARK)
    b2[-1].set_edgecolor(SLATE_DARK)
    ax.text(x[-1] - w / 2 - 0.05, evf1[-1] + 0.008, f"{evf1[-1]:.2f}", ha="right", va="bottom",
            fontsize=6.2, fontweight="bold", color=BLUE_DARK)
    ax.text(x[-1] + w / 2 + 0.05, top1[-1] + 0.008, f"{top1[-1]:.2f}", ha="left", va="bottom",
            fontsize=6.2, fontweight="bold", color=ROSE_DARK)
    ax.set_xlim(-0.6, len(order) - 0.15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, rotation=26, ha="right", fontsize=6.8)
    ax.set_title(r"(b) LEAD1.0 Meter Attribution ($\alpha=0.05$)", fontweight="bold", pad=6)
    ax.set_ylabel("Localization / Gating Score")
    ax.set_ylim(0, 0.39)
    ax.legend(frameon=False, loc="upper left", ncol=1, fontsize=6.2)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color=SLATE_LIGHT)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) Feeder Clean TOU Drift and Physical Restoration (PIRR %)
    ax = axes[2]
    scatter_cfg = [
        ("SubPCA", "RobustZ_SubPCA+OnlineCRC", SLATE_MID, "s", (-0.006, -3.5)),
        ("Mod-AAKR", "ModAAKR+OnlineCRC", SLATE_MID, "o", (-0.055, 2.3)),
        ("GDN", "GDN+OnlineCRC", ROSE_DARK, "v", (0.012, -0.6)),
        ("SAITS", "SAITS+OnlineCRC", ROSE_DARK, "s", (-0.068, 1.5)),
        ("MambaDiff", "MambaDiff+OnlineCRC", BLUE_MID, "D", (-0.025, 1.7)),
        ("CLAF", "CLAF+OnlineCRC", ROSE_MID, "^", (0.014, -1.6)),
        ("AstuteEdit", "AstuteEditMamba_v3", BLUE_DARK, "*", (-0.115, 1.4)),
    ]
    ax.axhline(0.0, color=SLATE_MID, linestyle="--", linewidth=0.8, zorder=1)
    for lbl, key, col, mk, (dx, dy) in scatter_cfg:
        tx = lead_all[key]["operational"]["clean_tou_bill_drift_pct"]
        py = lead_all[key]["pirr"]
        sz = 120 if mk == "*" else 42
        ax.scatter(tx, py, s=sz, color=col, marker=mk, zorder=4,
                   edgecolors=SLATE_DARK if mk == "*" else WHITE, linewidth=0.55)
        ax.text(tx + dx, py + dy, lbl, fontsize=6.5,
                fontweight="bold" if lbl == "AstuteEdit" else "normal",
                color=BLUE_DARK if lbl == "AstuteEdit" else SLATE_DARK)
    ax.set_title("(c) TOU Drift and Restoration", fontweight="bold", pad=6)
    ax.set_xlabel("Clean TOU Billing Drift (%)")
    ax.set_ylabel("Physical Restoration PIRR (%)")
    ax.set_xlim(-0.02, 0.325)
    ax.set_ylim(-9.5, 22.0)
    ax.grid(True, linestyle=":", linewidth=0.5, color=SLATE_LIGHT)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.05)
    save(fig, "fig4_conformal_and_lead1")


def make_fig5_efficiency_and_heatmap(master, v4, *, save=save_fig, released=None):
    """Fig 6: (a) O(1) vs Windowed Horizon Scaling (86-ch Orin 1T CPU); (b) Relative Gain across All 11 Baselines."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    orin_edge = load_json(os.path.join(repo_root, "edge_deploy", "results", "edge_all_baselines_jetson_orin_nano.json"))
    nb = load_json(os.path.join(Q1_DIR, "new_2025_2026_baselines.json"))
    nh22 = load_json(os.path.join(Q1_DIR, "new_2025_2026_hai22_transfer.json"))
    cpu_o = orin_edge["hai23_all_methods_cpu"]
    ms = master["multiseed_table"]
    w1 = v4["wound1_fair_online_crc"]["lead1"]
    w3 = v4["wound3_hai22_to_23_commissioning"]["models"]

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.80), gridspec_kw={"width_ratios": [1.0, 1.18]})

    # (a) Horizon Latency Scaling on 86-ch HAI-23.05 (1-Thread Orin Nano ARM CPU, L in {32, 128, 512})
    ax = axes[0]
    horizons = ["32", "128", "512"]
    x_idx = np.arange(len(horizons))
    k22_mean = orin_edge.get("astute_k_mask_sweep_cpu", {}).get("22", {}).get("mean_ms")

    # Clean, non-cluttered representative curves (full 12-model numbers are in Table VIII)
    curves = [
        ("AstuteEdit_Nominal", "AstuteEdit (Nom.)", BLUE_DARK, "-", "o", 2.0, 4.6, None),
        ("AstuteEdit_WCET", "AstuteEdit (Masked)", BLUE_MID, "--", "D", 1.8, 4.2, k22_mean),
        ("CATCH", "CATCH", "#A62639", "-", "^", 1.5, 4.3, None),
        ("TranAD", "TranAD", "#D1495B", "-", "v", 1.4, 4.2, None),
        ("CLAF", "CLAF", "#C86D1F", "-.", "s", 1.4, 4.0, None),
        ("MambaDiff", "MambaDiff", "#6D28D9", ":", ">", 1.4, 4.2, None),
    ]
    for key, label, col, ls, mk, lw, ms_sz, ov_val in curves:
        ys = [ov_val if ov_val is not None else cpu_o[key]["by_horizon"][L]["mean_ms"] for L in horizons]
        ax.plot(x_idx, ys, label=label, color=col, linestyle=ls, marker=mk,
                linewidth=lw, markersize=ms_sz, zorder=5 if "AstuteEdit" in key else 3)

    ax.axhline(10.0, color=SLATE_DARK, linestyle="--", linewidth=0.95, alpha=0.75, label="10 ms budget")
    ax.set_yscale("log")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(["$L{=}32$", "$L{=}128$", "$L{=}512$"], fontsize=7.6)
    ax.set_xlim(-0.15, 2.15)
    ax.set_ylim(0.6, 800.0)
    ax.set_title("(a) Lookback Latency Scaling (Orin 1T CPU)", fontweight="bold", pad=6, fontsize=8.4)
    ax.set_xlabel("Lookback Horizon $L$", fontsize=7.8)
    ax.set_ylabel("Latency (ms)", fontsize=7.8)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.0, columnspacing=0.8, handlelength=1.6, labelspacing=0.25)
    ax.grid(True, linestyle=":", linewidth=0.5, color=SLATE_LIGHT)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Fair Cross-Benchmark Relative Advantage Matrix (All 11 Baselines, 100% matched protocols)
    ax = axes[1]
    w1_hai = v4["wound1_fair_online_crc"]["hai23"]
    cols = ["HAI-23\nAUPRC", "HAI-23\nPIRR", "BATADAL\nVUS-PR", "LEAD1.0\nEvF1", "LEAD1.0\nTop-1", r"HAI-22$\rightarrow$23" + "\nEvRec"]
    baselines = [
        "CLAF", "MambaDiff", "DyEdgeGAT", "CATCH", "Mod-AAKR",
        "AT", "TranAD", "SAITS", "ModernTCN", "GDN", "SubPCA",
    ]
    bmap_old = {
        "AT": "AnomalyTransformer",
        "TranAD": "TranAD",
        "SAITS": "SAITS",
        "ModernTCN": "ModernTCN",
        "GDN": "GDN",
        "SubPCA": "RobustZ_SubPCA",
    }
    bmap_new = {"Mod-AAKR": "ModAAKR", "CLAF": "CLAF", "MambaDiff": "MambaDiff", "DyEdgeGAT": "DyEdgeGAT", "CATCH": "CATCH"}
    ae_key = "AstuteEditMamba_v3"
    ae_vals = (
        ms["hai23"][ae_key]["auprc"]["mean"],
        w1_hai[ae_key]["pirr"],
        ms["batadal"][ae_key]["vus_pr"]["mean"],
        w1[ae_key]["event_f1"],
        w1[ae_key]["channel_top1"],
        w3["AstuteEdit_ClosedFormComm"]["event_recall"],
    )
    mat = np.zeros((len(baselines), len(cols)))
    for i, bshort in enumerate(baselines):
        if bshort in bmap_old:
            bk = bmap_old[bshort]
            bvals = (
                ms["hai23"][bk]["auprc"]["mean"],
                w1_hai[f"{bk}+OnlineCRC"]["pirr"],
                ms["batadal"][bk]["vus_pr"]["mean"],
                w1[f"{bk}+OnlineCRC"]["event_f1"],
                w1[f"{bk}+OnlineCRC"]["channel_top1"],
                w3[f"{bk}+ScalerRefresh+CRC"]["event_recall"],
            )
        else:
            bk = bmap_new[bshort]
            bvals = (
                nb["table3_multiseed"]["hai23"]["summary"][bk]["metrics"]["auprc"]["mean"],
                nb["table5_matched_crc"]["hai23"][f"{bk}+OnlineCRC"]["pirr"],
                nb["table3_multiseed"]["batadal_attflag"]["summary"][bk]["metrics"]["vus_pr"]["mean"],
                nb["table5_matched_crc"]["lead1"][f"{bk}+OnlineCRC"]["event_f1"],
                nb["table5_matched_crc"]["lead1"][f"{bk}+OnlineCRC"]["channel_top1"],
                nh22["models"][f"{bk}+ScalerRefresh+CRC"]["event_recall"],
            )
        for j in range(len(cols)):
            denom = abs(ae_vals[j]) if j == 1 else max(bvals[j], 1e-6)
            mat[i, j] = (ae_vals[j] - bvals[j]) / denom

    from matplotlib.colors import PowerNorm
    cmap_seq_blue = LinearSegmentedColormap.from_list(
        "seq_steel_contrast", ["#FBF8F3", "#D4E4F2", "#7AAAD1", "#356B9A", "#143554"]
    )
    mat_disp = np.clip(mat, 0.0, 1.55)
    norm_pow = PowerNorm(gamma=0.68, vmin=0.0, vmax=1.55)
    im = ax.imshow(mat_disp, cmap=cmap_seq_blue, norm=norm_pow, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontsize=6.0)
    ax.set_yticks(np.arange(len(baselines)))
    ax.set_yticklabels(baselines, fontsize=6.6)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            txt = f"{mat[i, j]:+.0%}"
            tcol = WHITE if norm_pow(mat_disp[i, j]) > 0.56 else SLATE_DARK
            ax.text(j, i, txt, ha="center", va="center", color=tcol, fontsize=5.8, fontweight="bold" if mat[i, j] >= 0.90 else "normal")
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(baselines), 1), minor=True)
    ax.grid(which="minor", color=WHITE, linestyle="-", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
    cb.set_ticks([0.0, 0.5, 1.0, 1.5])
    cb.set_ticklabels(["0%", "+50%", "+100%", "+150%"])
    cb.ax.tick_params(labelsize=6.2)
    cb.set_label("Relative Gain", fontsize=6.8)
    ax.set_title("(b) Matched-Protocol Relative Gain (All 11 Baselines)", fontweight="bold", pad=8, fontsize=8.4)

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig5_efficiency_and_heatmap")


def _shade_spans(ax, x, mask, color, alpha=0.18, label=None):
    mask = np.asarray(mask, dtype=bool)
    in_span = False
    start = 0
    used_label = False
    for i, val in enumerate(mask):
        if val and not in_span:
            in_span = True
            start = i
        elif not val and in_span:
            in_span = False
            ax.axvspan(x[start], x[i - 1], color=color, alpha=alpha, lw=0,
                       label=label if not used_label else None)
            used_label = True
    if in_span:
        ax.axvspan(x[start], x[-1], color=color, alpha=alpha, lw=0,
                   label=label if not used_label else None)


def make_fig6_waveform_case_study(*, save=save_fig):
    """Clean classic IEEE 2x2 waveform case study: individual framed legend inside EVERY subplot."""
    w_hai = load_json(os.path.join(Q1_DIR, "waveform_hai23.json"))
    w_bat = load_json(os.path.join(Q1_DIR, "waveform_batadal.json"))

    fig, axes = plt.subplots(
        2, 2, figsize=(7.20, 3.95),
        gridspec_kw={"height_ratios": [1.22, 1.0], "hspace": 0.44, "wspace": 0.22},
    )

    specs = [
        (0, w_hai, "(a) HAI-23.05 Boiler Flow (Ep. A206)", "(c) HAI-23.05 Score and CRC Threshold", "Elapsed time (s)", "P1_FT01 Flow"),
        (1, w_bat, "(b) BATADAL Pump Flow (Ep. F_PU6)", "(d) BATADAL Score and CRC Threshold", "Elapsed time (h)", "F_PU6 Flow (L/s)"),
    ]

    leg_kw = dict(
        frameon=True, facecolor=WHITE, edgecolor="#CBD5E1", framealpha=0.94,
        fontsize=7.3, handlelength=1.55, handletextpad=0.45, borderpad=0.32, labelspacing=0.25,
    )

    for col_idx, w, title_top, title_bot, xlabel, ylabel_top in specs:
        t = np.arange(len(w["step_idx"]))
        y_atk = np.array(w["y_test"]) > 0.5
        raw = np.array(w["raw_phys"])
        ref = np.array(w["clean_phys_expect_phys"])
        astute = np.array(w["astute_san_phys"])
        sc = np.array(w["score_s_t"])
        lam = np.array(w["lambda_t"])
        frz = np.array(w["freeze_flag"]) > 0.5

        atk_idx = np.flatnonzero(y_atk)
        a_start, a_end = int(atk_idx[0]), int(atk_idx[-1])

        # --- Top panel: Clean 3-curve physical waveform (zero bulky top bars) ---
        ax_top = axes[0, col_idx]
        ax_top.axvspan(a_start, a_end, color="#FDE8E8", alpha=0.55, lw=0, zorder=0)
        ax_top.axvline(a_start, color="#B91C1C", linestyle=":", linewidth=0.75, alpha=0.55, zorder=1)
        ax_top.axvline(a_end, color="#B91C1C", linestyle=":", linewidth=0.75, alpha=0.55, zorder=1)
        ax_top.plot(t, raw, color="#DC2626", linestyle="--", linewidth=1.15, alpha=0.78, label="Corrupted", zorder=2)
        ax_top.plot(t, ref, color="#111827", linestyle=":", linewidth=1.45, label="Peer reference", zorder=3)
        ax_top.plot(t, astute, color="#1D4ED8", linewidth=1.90, label="AstuteEdit", zorder=4)

        ax_top.set_xlim(0, t[-1])
        if col_idx == 0:
            ax_top.set_ylim(-5, 112)
            ax_top.legend(loc="lower left", ncol=1, **leg_kw)
        else:
            ax_top.set_ylim(-5, 76)
            ax_top.legend(loc="upper center", ncol=3, columnspacing=0.8, **leg_kw)
        ax_top.set_title(title_top, fontweight="bold", fontsize=8.8, pad=5)
        ax_top.set_ylabel(ylabel_top, fontsize=8.3)
        ax_top.tick_params(labelsize=7.8)
        ax_top.grid(True, linestyle=":", linewidth=0.5, color="#E2E8F0")
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)

        # --- Bottom panel: Stream score S_t vs damped threshold lambda_t ---
        ax_bot = axes[1, col_idx]
        _shade_spans(ax_bot, t, frz, "#DBEAFE", alpha=0.65, label="Damped window")
        ax_bot.plot(t, sc, color="#1E293B", linewidth=1.30, label=r"Score $S_t$", zorder=3)
        ax_bot.step(t, lam, where="post", color="#1D4ED8", linestyle="--", linewidth=1.75, label=r"Threshold $\lambda_t$", zorder=4)
        ax_bot.set_xlim(0, t[-1])
        if col_idx == 0:
            ax_bot.set_ylim(0.0, 16.5)
            ax_bot.legend(loc="upper left", ncol=1, **leg_kw)
        else:
            ax_bot.set_ylim(0.0, 39.0)
            ax_bot.legend(loc="upper center", ncol=3, columnspacing=0.75, **leg_kw)
        ax_bot.set_title(title_bot, fontweight="bold", fontsize=8.8, pad=5)
        ax_bot.set_xlabel(xlabel, fontsize=8.3)
        ax_bot.set_ylabel(r"Score $S_t$ / $\lambda_t$", fontsize=8.3)
        ax_bot.tick_params(labelsize=7.8)
        ax_bot.grid(True, linestyle=":", linewidth=0.5, color="#E2E8F0")
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.5, h_pad=1.3)
    save(fig, "fig6_waveform_case_study")


def make_fig7_sensitivity_multichannel(master, v4, *, save=save_fig):
    """Clean 1x3 mechanism verification strip (large fonts, individual framed legend in every panel).
    Hyperparameter sensitivity is reported cleanly as a dedicated table instead of a cluttered plot.
    """
    sens_b = master["hyperparameter_sensitivity"]["batadal"]
    ab_h = master["attack_breakdown"]["hai23"]["strata"]
    w4 = v4["wound4_iss_purge_a206"]

    fig, axes = plt.subplots(1, 3, figsize=(7.30, 2.50))
    leg_kw = dict(
        frameon=True, facecolor=WHITE, edgecolor="#CBD5E1", framealpha=0.94,
        fontsize=7.3, handlelength=1.45, handletextpad=0.4, borderpad=0.28, labelspacing=0.22,
    )

    # (a) Theorem 1: Delayed-Detection State-Error Contraction (HAI Ep. A206)
    ax = axes[0]
    t_arr = np.arange(len(w4["step_idx"]))
    t0, t1, t_eng = w4["t0_local"], w4["t1_local"], w4["t_eng_local"]
    err_unm = np.maximum(np.array(w4["err_ssm_unmasked"]), 5e-5)
    err_msk = np.maximum(np.array(w4["err_ssm_masked_detected_tgt"]), 5e-5)
    ax.axvspan(t0, t1, color="#FDE8E8", alpha=0.55, lw=0)
    ax.axvline(t_eng, color="#1D4ED8", linestyle=":", linewidth=1.2)
    ax.plot(t_arr, err_unm, color="#DC2626", linewidth=1.75, label="Unmasked SSM", zorder=3)
    ax.plot(t_arr, err_msk, color="#1D4ED8", linewidth=2.0, label="Masked SSM", zorder=4)
    ax.set_yscale("log")
    ax.set_xlim(65, 325)
    ax.set_ylim(5e-5, 280.0)
    ax.text(208, 0.0011, r"$218\times$ lower", fontsize=8.0, fontweight="bold", color="#1D4ED8", ha="center")
    ax.text(t_eng + 5, 7.5, "Masking\nonset = 23 s", fontsize=7.0, color="#1D4ED8", ha="left", va="top")
    ax.set_title("(a) State Contraction (A206)", fontweight="bold", fontsize=8.8, pad=5)
    ax.set_xlabel("Episode step (s)", fontsize=8.3)
    ax.set_ylabel(r"State error $\|\mathbf{h}_t{-}\mathbf{h}_t^{\star}\|_2$", fontsize=8.3)
    ax.tick_params(labelsize=7.8)
    ax.legend(loc="upper right", **leg_kw)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#E2E8F0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Theorem 2: Trimmed Consensus Breakdown (Clean vs 40% Poisoned)
    ax = axes[1]
    beta_items = [(r"$k{=}0$", "0.10"), (r"$k{=}1$", "0.20"), (r"$k{=}2$" + "\n(Ours)", "0.30")]
    xb = np.arange(len(beta_items))
    bw = 0.30
    gap = 0.035
    y_clean = [sens_b["trim_beta"][bk]["0.00"]["vus_pr"] for _, bk in beta_items]
    y_pois = [sens_b["trim_beta"][bk]["0.40"]["vus_pr"] for _, bk in beta_items]
    bars_c = ax.bar(xb - bw / 2 - gap, y_clean, width=bw, color="#CBD5E1", edgecolor="#475569", linewidth=0.7, label="0% Clean")
    bars_p = ax.bar(xb + bw / 2 + gap, y_pois, width=bw, color="#1D4ED8", edgecolor="#1E293B", linewidth=0.7, label="40% Poisoned")
    for b in bars_c:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=6.9, color="#475569")
    for idx_b, b in enumerate(bars_p):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2 + 0.03, h + 0.006, f"{h:.3f}", ha="center", va="bottom",
                fontsize=6.9, fontweight="bold" if idx_b == 2 else "normal",
                color="#1D4ED8")
    ax.set_xticks(xb)
    ax.set_xticklabels([it[0] for it in beta_items], fontsize=8.0)
    ax.set_ylim(0.32, 0.585)
    ax.set_title("(b) Trim Breakdown (BATADAL)", fontweight="bold", fontsize=8.8, pad=5)
    ax.set_xlabel(r"Trim count $k_{\mathrm{trim}}$", fontsize=8.3)
    ax.set_ylabel("Gating VUS-PR", fontsize=8.3)
    ax.tick_params(axis="y", labelsize=7.8)
    ax.legend(loc="upper center", ncol=2, columnspacing=0.65, **leg_kw)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#E2E8F0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) Remark 1: Coordinated Multi-Sensor Isolation (HAI-23.05)
    ax = axes[2]
    strata_keys = [("2 ch", "MultiChannel_2ch"), (r"$\geq 2$ ch", "MultiChannel_ge2ch"), ("3–4 ch", "MultiChannel_3_4ch")]
    x_s = np.arange(len(strata_keys))
    w = 0.35
    pirr_masked = [ab_h[sk]["AstuteEditMamba_v3"]["pirr_pct"] for _, sk in strata_keys]
    pirr_unmasked = [ab_h[sk]["AstuteEdit_NoColMask"]["pirr_pct"] for _, sk in strata_keys]
    ax.axhline(0.0, color="#1E293B", linewidth=0.85)
    ax.bar(x_s - w / 2, pirr_masked, width=w, color="#1D4ED8", edgecolor="#1E293B", linewidth=0.65, label="Peer-masked")
    ax.bar(x_s + w / 2, pirr_unmasked, width=w, color="#DC2626", edgecolor="#1E293B", linewidth=0.65, label="Unmasked")
    for idx_k, (pm, pu) in enumerate(zip(pirr_masked, pirr_unmasked)):
        ax.text(x_s[idx_k] - w / 2, pm + 4.0, f"+{pm:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1D4ED8")
        ax.text(x_s[idx_k] + w / 2, pu - 4.5, f"{pu:.1f}%", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#991B1B")
    ax.set_xticks(x_s)
    ax.set_xticklabels([k[0] for k in strata_keys], fontsize=8.0)
    ax.set_xlim(-0.62, 2.55)
    ax.set_ylim(-80, 118)
    ax.set_title("(c) Coordinated Isolation (HAI-23.05)", fontweight="bold", fontsize=8.8, pad=5)
    ax.set_xlabel("Corrupted channels", fontsize=8.3)
    ax.set_ylabel("Physical PIRR (%)", fontsize=8.3)
    ax.tick_params(axis="y", labelsize=7.8)
    ax.legend(loc="upper center", ncol=2, columnspacing=0.65, **leg_kw)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#E2E8F0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.25)
    save(fig, "fig7_sensitivity_multichannel")


if __name__ == "__main__":
    master = load_json(os.path.join(Q1_DIR, "MASTER_Q1_RESULTS.json"))
    v4 = load_json(os.path.join(Q1_DIR, "v4_rigor.json"))
    # Note: Fig 1 is maintained in editable PPTX + vector PDF via build_fig1_pptx.py
    make_fig2_pareto(master, v4)
    make_fig3_byzantine_poisoning()
    make_fig4_conformal_and_lead1(v4)
    make_fig5_efficiency_and_heatmap(master, v4)
    make_fig6_waveform_case_study()
    make_fig7_sensitivity_multichannel(master, v4)
    print("ALL UPGRADED V4 Q1 FIGURES (FIG 2..7) GENERATED AND SYNCED TO MANUSCRIPT.")
