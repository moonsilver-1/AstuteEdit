"""Export compact FP32 state-dict checkpoints & frozen TorchScript edge bundles
for all 4 IEEE IoT-J benchmark sensor configurations:
  - hai23   (86 channels)
  - batadal (43 channels)
  - lead1   (84 channels)
  - skab    (8 channels)

Each dataset bundle writes to `checkpoints/`:
  - `astute_edit_<ds>.pt`          (FP32 state dict + bank + calibration stats)
  - `astute_edit_<ds>_nom_jit.pt`  (Frozen TorchScript Nominal step, g_t=0)
  - `astute_edit_<ds>_wcet_jit.pt` (Frozen TorchScript Attack-WCET step, g_t=1)
  - `astute_edit_<ds>_config.json` (Channel dim, FLOPs, params, bank RAM, checksum)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edge_deploy.edge_runtime import AttackWCETEdgeStep, NominalEdgeStep
from src.models.models_v3 import build_model_v3, make_causal_windows

DATASET_CHANNELS: Dict[str, int] = {
    "hai23": 86,
    "batadal": 43,
    "lead1": 84,
    "skab": 8,
}


def _synthesize_coupled_plant(n_steps: int, n_channels: int, seed: int = 42) -> np.ndarray:
    """Generate smooth coupled multi-channel physical dynamics for calibration/export."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 24.0 * np.pi, n_steps, dtype=np.float32)
    latent = np.stack(
        [
            np.sin(0.5 * t),
            np.cos(0.7 * t + 0.4),
            np.sin(1.3 * t + 1.1),
            np.cos(0.25 * t),
        ],
        axis=1,
    )
    proj = rng.normal(0.0, 0.55, size=(4, n_channels)).astype(np.float32)
    noise = rng.normal(0.0, 0.05, size=(n_steps, n_channels)).astype(np.float32)
    return (latent @ proj + noise).astype(np.float32)


def export_dataset_bundle(
    ds_name: str,
    n_channels: int,
    out_dir: Path,
    seed: int = 42,
    from_existing_pt: Optional[Path] = None,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    if from_existing_pt is not None and from_existing_pt.exists():
        ckpt = torch.load(str(from_existing_pt), map_location="cpu", weights_only=False)
        n_channels = int(ckpt["n_channels"])
        d_joint = int(ckpt.get("d_joint", 24))
        n_layers = int(ckpt.get("n_layers", 2))
        bank_size = int(ckpt.get("bank_size", 256))
        top_k = int(ckpt.get("top_k", 7))
        trim_beta = float(ckpt.get("trim_beta", 0.30))
        mod = build_model_v3(
            "AstuteEditMamba_v3",
            n_channels=n_channels,
            d_joint=d_joint,
            n_layers=n_layers,
            bank_size=bank_size,
            top_k=top_k,
            trim_beta=trim_beta,
            aggregation_mode="trimmed_reweighted",
        ).cpu()
        mod.load_state_dict(ckpt["model_state_dict"])
        mod.ch_stats = ckpt["ch_stats"]
        mod.ch_edit_thresh = ckpt["ch_edit_thresh"]
        mod.eval()
        val_scores_sample = np.asarray(ckpt["val_scores_sample"], dtype=np.float32)
        val_phys_sample = np.asarray(ckpt["val_phys_sample"], dtype=np.float32)
        trained_on = ckpt.get("trained_on", f"real_{ds_name}_full")
        train_sec = ckpt.get("train_sec")
    else:
        d_joint, n_layers, bank_size, top_k, trim_beta = 24, 2, 256, 7, 0.30
        mod = build_model_v3(
            "AstuteEditMamba_v3",
            n_channels=n_channels,
            d_joint=d_joint,
            n_layers=n_layers,
            bank_size=bank_size,
            top_k=top_k,
            trim_beta=trim_beta,
            aggregation_mode="trimmed_reweighted",
        ).cpu()

        x_train = _synthesize_coupled_plant(512, n_channels, seed=seed)
        x_val = _synthesize_coupled_plant(256, n_channels, seed=seed + 100)
        mod.backbone.init_linear_invariant(x_train, ridge_alpha=1.0)

        wins_tr = make_causal_windows(x_train, window_len=32)
        wins_val = make_causal_windows(x_val, window_len=32)

        mod.train()
        opt = torch.optim.AdamW(mod.parameters(), lr=1e-3, weight_decay=1e-4)
        idx_steps = np.linspace(0, len(wins_tr) - 32, 16, dtype=int)
        for idx in idx_steps:
            xb = wins_tr[idx : idx + 32]
            opt.zero_grad()
            loss, _ = mod.compute_loss(xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()

        mod.eval()
        mod.build_bank_from_windows(wins_tr, max_entries=256)
        mod.fit_channel_calibration(wins_val, batch_size=128)
        val_out = mod.predict_windows(wins_val, batch_size=128)
        val_scores_sample = val_out["stream_scores"].astype(np.float32)
        val_phys_sample = val_out["phys_scores"].astype(np.float32)
        trained_on = "synthetic_commissioning_fallback"
        train_sec = None

    # Build frozen TorchScript O(1) edge bundles
    nom_wrap = NominalEdgeStep(mod).cpu().eval()
    wcet_wrap = AttackWCETEdgeStep(mod).cpu().eval()

    x_t = torch.randn(1, n_channels)
    mask_atk = torch.ones(1, n_channels)
    mask_atk[0, : max(1, min(4, n_channels // 2))] = 0.0
    prev_h = torch.zeros(1, 24)
    h0 = torch.zeros(1, 48)
    cb0 = torch.zeros(1, 48, 3)
    h1 = torch.zeros(1, 48)
    cb1 = torch.zeros(1, 48, 3)
    qt = torch.tensor([[1000.0]], dtype=torch.float32)

    nom_args = (x_t, prev_h, h0, cb0, h1, cb1, qt)
    wcet_args = (x_t, mask_atk, prev_h, h0, cb0, h1, cb1, qt)

    with torch.inference_mode():
        nom_jit = torch.jit.freeze(torch.jit.trace(nom_wrap, nom_args, check_trace=False))
        wcet_jit = torch.jit.freeze(torch.jit.trace(wcet_wrap, wcet_args, check_trace=False))

        ref_nom = nom_wrap(*nom_args)[0]
        jit_nom = nom_jit(*nom_args)[0]
        ref_wcet = wcet_wrap(*wcet_args)[0]
        jit_wcet = wcet_jit(*wcet_args)[0]
        diff_nom = float((ref_nom - jit_nom).abs().max().item())
        diff_wcet = float((ref_wcet - jit_wcet).abs().max().item())

    try:
        from thop import profile as thop_profile

        macs_nom, _ = thop_profile(copy.deepcopy(nom_wrap), inputs=nom_args, verbose=False)
        macs_wcet, _ = thop_profile(copy.deepcopy(wcet_wrap), inputs=wcet_args, verbose=False)
        flops_nom = float(macs_nom * 2.0)
        flops_wcet = float(macs_wcet * 2.0)
    except Exception:
        flops_nom = float("nan")
        flops_wcet = float("nan")

    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"astute_edit_{ds_name}.pt"
    nom_path = out_dir / f"astute_edit_{ds_name}_nom_jit.pt"
    wcet_path = out_dir / f"astute_edit_{ds_name}_wcet_jit.pt"
    cfg_path = out_dir / f"astute_edit_{ds_name}_config.json"

    if from_existing_pt is None or not from_existing_pt.exists():
        torch.save(
            {
                "dataset": ds_name,
                "model_name": "AstuteEditMamba_v3",
                "n_channels": n_channels,
                "d_joint": 24,
                "n_layers": 2,
                "bank_size": 256,
                "top_k": 7,
                "trim_beta": 0.30,
                "trained_on": trained_on,
                "model_state_dict": mod.state_dict(),
                "ch_stats": mod.ch_stats,
                "ch_edit_thresh": mod.ch_edit_thresh,
                "val_scores_sample": val_scores_sample,
                "val_phys_sample": val_phys_sample,
                "note": (
                    "Compact FP32 edge-deployment bundle. Re-commission on target clean plant "
                    "windows via backbone.init_linear_invariant() + build_bank_from_windows()."
                ),
            },
            str(pt_path),
        )
    torch.jit.save(nom_jit, str(nom_path))
    torch.jit.save(wcet_jit, str(wcet_path))

    params = int(sum(p.numel() for p in mod.parameters()))
    bank_kb = float(
        (mod.memory.bank_keys.numel() + mod.memory.bank_vals.numel() + mod.memory.bank_times.numel()) * 4 / 1024.0
    )
    cfg = {
        "dataset": ds_name,
        "model_name": "AstuteEditMamba_v3",
        "trained_on": trained_on,
        "train_sec": train_sec,
        "n_channels": n_channels,
        "d_joint": 24,
        "n_layers": 2,
        "bank_size": 256,
        "top_k": 7,
        "trim_beta": 0.30,
        "params": params,
        "flops_nominal": flops_nom,
        "flops_wcet": flops_wcet,
        "bank_ram_kb": bank_kb,
        "jit_verify_max_diff_nom": diff_nom,
        "jit_verify_max_diff_wcet": diff_wcet,
        "files": {
            "state_dict_pt": pt_path.name,
            "nom_jit_pt": nom_path.name,
            "wcet_jit_pt": wcet_path.name,
        },
        "sizes_kb": {
            "state_dict_kb": round(pt_path.stat().st_size / 1024.0, 2),
            "nom_jit_kb": round(nom_path.stat().st_size / 1024.0, 2),
            "wcet_jit_kb": round(wcet_path.stat().st_size / 1024.0, 2),
        },
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FP32 checkpoints & frozen TorchScript edge bundles.")
    parser.add_argument(
        "--from-checkpoints",
        action="store_true",
        help="Trace frozen TorchScript bundles from existing checkpoints/astute_edit_<ds>.pt files.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "checkpoints"
    summary = {}
    for ds_name, n_ch in DATASET_CHANNELS.items():
        existing = (out_dir / f"astute_edit_{ds_name}.pt") if args.from_checkpoints else None
        cfg = export_dataset_bundle(ds_name, n_ch, out_dir=out_dir, from_existing_pt=existing)
        summary[ds_name] = cfg
        print(
            f"[exported] {ds_name:8s} (C={n_ch:2d}, src={cfg['trained_on']}): params={cfg['params']:,}, "
            f"FLOPs_nom={cfg['flops_nominal']/1e6:.2f}M, FLOPs_wcet={cfg['flops_wcet']/1e6:.2f}M, "
            f"sizes_kb={cfg['sizes_kb']}, jit_diff=({cfg['jit_verify_max_diff_nom']:.1e}, {cfg['jit_verify_max_diff_wcet']:.1e})"
        )
    (out_dir / "model_configs.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tot_kb = sum(sum(v["sizes_kb"].values()) for v in summary.values())
    print(f"Total checkpoint bundle size: {tot_kb/1024.0:.2f} MB in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
