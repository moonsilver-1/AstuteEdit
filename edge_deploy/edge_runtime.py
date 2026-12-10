"""Self-contained O(1) Edge Runtime for AstuteEdit-Mamba (CPU / ARM / Jetson).

Provides:
  - `NominalEdgeStep`: Cached O(1) nominal-state step (g_t = 0) compatible with
    `torch.jit.trace` and `torch.jit.freeze`.
  - `AttackWCETEdgeStep`: Cached O(1) attack-state worst-case execution step
    (g_t = 1) with dynamic column-masked zero-diagonal peer physics + masked SSM
    state update.
  - `trace_edge_bundles`: Local cross-version TorchScript trace + freeze helper
    for ARM64 / Raspberry Pi / Jetson PyTorch runtimes.
  - `AstuteEdgeDeployer`: Stateful tick-by-tick streaming sanitizer combining
    the frozen TorchScript bundles (or eager checkpoint) with Online CRC gating.
"""

from __future__ import annotations

import inspect
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.conformal_edit import ConformalKeepEditGate
from src.models.models_v3 import build_model_v3


def load_checkpoint_compat(path: str | Path, map_location: str = "cpu") -> Any:
    """Load PyTorch checkpoints safely across PyTorch 1.12 (JetPack 5) -> 2.x
    and NumPy 1.x <-> 2.x pickle namespaces.
    """
    if "numpy._core" not in sys.modules:
        try:
            __import__("numpy._core")
        except Exception:
            import numpy.core as _np_core
            import numpy.core.multiarray as _np_ma
            import numpy.core.numeric as _np_num

            sys.modules["numpy._core"] = _np_core
            sys.modules["numpy._core.multiarray"] = _np_ma
            sys.modules["numpy._core.numeric"] = _np_num

    kwargs: Dict[str, Any] = {"map_location": map_location}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(str(path), **kwargs)


class NominalEdgeStep(nn.Module):
    """Inference-cached O(1) nominal step (g_t=0): zero Python overhead, TorchScript-ready."""

    def __init__(self, mod: nn.Module) -> None:
        super().__init__()
        b = mod.backbone
        self.joint_in = b.joint_in
        self.peer_mlp = b.peer_mlp
        self.phys_dec = b.phys_dec
        self.joint_rec_head = b.joint_rec_head
        self.temp_h1_head = b.temp_h1_head
        self.ssm0 = b.ssm_layers[0]
        self.ssm1 = b.ssm_layers[1]
        self.memory = mod.memory

        with torch.no_grad():
            self.register_buffer("w_eff", (b.lin_inv_weight * b.off_diag_mask).detach().clone())
            self.register_buffer("lin_bias", b.lin_inv_bias.detach().clone())
            logits = (torch.matmul(b.u_graph, b.v_graph.t()) / math.sqrt(b.d_rank)).masked_fill(
                b.off_diag_mask < 0.5, -1e9
            )
            self.register_buffer("a_phys_nom", torch.softmax(logits, dim=-1).detach().clone())
            self.register_buffer("ce_1", b.chan_emb.squeeze(0).squeeze(0).detach().clone())
            self.register_buffer("a_neg_0", (-torch.exp(self.ssm0.a_log)).view(1, -1).detach().clone())
            self.register_buffer("a_neg_1", (-torch.exp(self.ssm1.a_log)).view(1, -1).detach().clone())
            self.register_buffer("d_skip_0", self.ssm0.d_skip.view(1, -1).detach().clone())
            self.register_buffer("d_skip_1", self.ssm1.d_skip.view(1, -1).detach().clone())
            self.register_buffer("cw_0", self.ssm0.conv.conv.weight.squeeze(1).unsqueeze(0).detach().clone())
            self.register_buffer("cb_0", self.ssm0.conv.conv.bias.unsqueeze(0).detach().clone())
            self.register_buffer("cw_1", self.ssm1.conv.conv.weight.squeeze(1).unsqueeze(0).detach().clone())
            self.register_buffer("cb_1", self.ssm1.conv.conv.bias.unsqueeze(0).detach().clone())

    def _ssm_step(
        self,
        layer: nn.Module,
        x_t: torch.Tensor,
        h_prev: torch.Tensor,
        conv_buf: torch.Tensor,
        a_neg: torch.Tensor,
        d_skip: torch.Tensor,
        cw: torch.Tensor,
        conv_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = x_t
        x_norm = layer.norm(x_t)
        u_raw, z_gate = layer.in_proj(x_norm).chunk(2, dim=-1)
        win = torch.cat([conv_buf, u_raw.unsqueeze(-1)], dim=-1)
        u_conv = (win * cw).sum(dim=-1) + conv_b
        new_cbuf = win[:, :, 1:]
        u = F.silu(u_conv)
        dt = F.softplus(layer.dt_proj(u)).clamp(min=1e-4, max=5.0)
        a_bar = torch.exp(dt * a_neg)
        b_t = torch.tanh(layer.b_proj(u))
        c_t = layer.c_proj(u)
        h_t = a_bar * h_prev + dt * b_t * u
        y = c_t * h_t + d_skip * u
        y = y * F.silu(z_gate)
        return residual + layer.out_proj(y), h_t, new_cbuf

    def forward(
        self,
        x_t: torch.Tensor,
        prev_h: torch.Tensor,
        h0: torch.Tensor,
        cb0: torch.Tensor,
        h1: torch.Tensor,
        cb1: torch.Tensor,
        qt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_lin = F.linear(x_t, self.w_eff, self.lin_bias)
        ce = self.ce_1.unsqueeze(0).expand(x_t.shape[0], -1, -1)
        phi = self.peer_mlp(torch.cat([x_t.unsqueeze(-1), ce], dim=-1))
        ctx = torch.matmul(self.a_phys_nom, phi)
        x_phys = x_lin + self.phys_dec(torch.cat([ctx, ce], dim=-1)).squeeze(-1)

        h = self.joint_in(x_t)
        h, nh0, ncb0 = self._ssm_step(self.ssm0, h, h0, cb0, self.a_neg_0, self.d_skip_0, self.cw_0, self.cb_0)
        h, nh1, ncb1 = self._ssm_step(self.ssm1, h, h1, cb1, self.a_neg_1, self.d_skip_1, self.cw_1, self.cb_1)
        x_joint_rec = self.joint_rec_head(h)
        x_temp = self.temp_h1_head(prev_h)

        x_int = 0.85 * x_phys + 0.15 * x_joint_rec
        phys_res = (x_t - x_phys).abs()
        mem_o = self.memory(h.unsqueeze(1), x_int.unsqueeze(1), phys_res.unsqueeze(1), query_times=qt)
        return mem_o["x_arb"].squeeze(1), x_phys, x_temp, h, nh0, ncb0, nh1, ncb1


class AttackWCETEdgeStep(NominalEdgeStep):
    """Inference-cached O(1) attack-state WCET step (g_t=1):
    pass-1 + memory consensus + 2nd-pass dynamic column-masked peer physics + masked SSM update.
    """

    def __init__(self, mod: nn.Module) -> None:
        super().__init__(mod)
        b = mod.backbone
        with torch.no_grad():
            logits = (torch.matmul(b.u_graph, b.v_graph.t()) / math.sqrt(b.d_rank)).masked_fill(
                b.off_diag_mask < 0.5, -1e9
            )
            self.register_buffer("logits_nom", logits.detach().clone())
            self.register_buffer("off_diag_mask", b.off_diag_mask.detach().clone())

    def _masked_peer_phys(self, x_t: torch.Tensor, mask_atk: torch.Tensor) -> torch.Tensor:
        x_m = x_t * mask_atk
        x_lin = F.linear(x_m, self.w_eff, self.lin_bias)
        ce = self.ce_1.unsqueeze(0).expand(x_t.shape[0], -1, -1)
        phi = self.peer_mlp(torch.cat([x_m.unsqueeze(-1), ce], dim=-1))
        peer_bad = (mask_atk < 0.5).unsqueeze(1)
        valid_cnt = (mask_atk.unsqueeze(1) * self.off_diag_mask.unsqueeze(0)).sum(dim=-1, keepdim=True)
        safe_mask = (valid_cnt > 0.5) & peer_bad
        logits = self.logits_nom.unsqueeze(0).masked_fill(safe_mask, -1e9)
        a_phys = torch.softmax(logits, dim=-1)
        ctx = torch.matmul(a_phys, phi)
        return x_lin + self.phys_dec(torch.cat([ctx, ce], dim=-1)).squeeze(-1)

    def forward(
        self,
        x_t: torch.Tensor,
        mask_atk: torch.Tensor,
        prev_h: torch.Tensor,
        h0: torch.Tensor,
        cb0: torch.Tensor,
        h1: torch.Tensor,
        cb1: torch.Tensor,
        qt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_lin1 = F.linear(x_t, self.w_eff, self.lin_bias)
        ce = self.ce_1.unsqueeze(0).expand(x_t.shape[0], -1, -1)
        phi1 = self.peer_mlp(torch.cat([x_t.unsqueeze(-1), ce], dim=-1))
        x_phys1 = x_lin1 + self.phys_dec(torch.cat([torch.matmul(self.a_phys_nom, phi1), ce], dim=-1)).squeeze(-1)

        h_tmp = self.joint_in(x_t)
        h_tmp, _, _ = self._ssm_step(self.ssm0, h_tmp, h0, cb0, self.a_neg_0, self.d_skip_0, self.cw_0, self.cb_0)
        h_tmp, _, _ = self._ssm_step(self.ssm1, h_tmp, h1, cb1, self.a_neg_1, self.d_skip_1, self.cw_1, self.cb_1)
        x_j1 = self.joint_rec_head(h_tmp)
        mem_o = self.memory(
            h_tmp.unsqueeze(1),
            (0.85 * x_phys1 + 0.15 * x_j1).unsqueeze(1),
            (x_t - x_phys1).abs().unsqueeze(1),
            query_times=qt,
        )

        x_phys2 = self._masked_peer_phys(x_t, mask_atk)
        x_rec = 0.5 * mem_o["x_ret"].squeeze(1) + 0.5 * x_phys2
        x_san = x_t * mask_atk + x_rec * (1.0 - mask_atk)
        x_in2 = x_san * mask_atk + x_phys2 * (1.0 - mask_atk)
        h_out = self.joint_in(x_in2)
        h_out, nh0, ncb0 = self._ssm_step(self.ssm0, h_out, h0, cb0, self.a_neg_0, self.d_skip_0, self.cw_0, self.cb_0)
        h_out, nh1, ncb1 = self._ssm_step(self.ssm1, h_out, h1, cb1, self.a_neg_1, self.d_skip_1, self.cw_1, self.cb_1)
        return x_san, h_out, nh0, ncb0, nh1, ncb1


def trace_edge_bundles(
    mod: nn.Module,
    n_channels: int,
    d_joint: int = 24,
    device: str = "cpu",
) -> Tuple[torch.jit.ScriptModule, torch.jit.ScriptModule]:
    """Locally trace and freeze O(1) Nominal & Attack-WCET TorchScript bundles
    on the target device/PyTorch runtime (ensures cross-version ARM/Jetson compatibility).
    """
    dev = torch.device(device)
    mod_dev = mod.to(dev).eval()
    nom_w = NominalEdgeStep(mod_dev).to(dev).eval()
    wcet_w = AttackWCETEdgeStep(mod_dev).to(dev).eval()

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
        nom_jit = torch.jit.freeze(torch.jit.trace(nom_w, nom_args, check_trace=False))
        wcet_jit = torch.jit.freeze(torch.jit.trace(wcet_w, wcet_args, check_trace=False))
    return nom_jit, wcet_jit


class AstuteEdgeDeployer:
    """Tick-by-tick O(1) edge deployment wrapper using frozen TorchScript bundles + Online CRC."""

    def __init__(
        self,
        ckpt_path: str | Path,
        nom_jit_path: Optional[str | Path] = None,
        wcet_jit_path: Optional[str | Path] = None,
        alpha: float = 0.05,
        eta: float = 0.05,
        num_threads: int = 1,
        retrace_local: bool = False,
    ) -> None:
        torch.set_num_threads(num_threads)
        ckpt = load_checkpoint_compat(ckpt_path, map_location="cpu")
        self.n_channels: int = int(ckpt["n_channels"])
        self.d_joint: int = int(ckpt.get("d_joint", 24))
        self.n_layers: int = int(ckpt.get("n_layers", 2))
        self.d_state: int = self.d_joint * 2
        self.k_pool: int = min(self.n_channels, max(2, int(math.ceil(0.05 * self.n_channels))))
        self.k_cap: int = min(self.n_channels, max(5, int(math.ceil(0.25 * self.n_channels))))

        self.ch_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = ckpt["ch_stats"]
        self.ch_edit_thresh = np.asarray(ckpt["ch_edit_thresh"], dtype=np.float32)

        val_scores = np.asarray(ckpt["val_scores_sample"], dtype=np.float32)
        val_phys = np.asarray(ckpt["val_phys_sample"], dtype=np.float32)
        self.tau_phys = float(np.quantile(val_phys, 0.99)) if val_phys.size > 0 else float(np.quantile(val_scores, 0.98) * 1.5)
        self.gate = ConformalKeepEditGate(alpha=alpha, eta=eta)
        self._initial_val_scores = val_scores.copy()

        loaded_jit = False
        if (not retrace_local) and nom_jit_path is not None and wcet_jit_path is not None:
            try:
                self.nom_fn = torch.jit.load(str(nom_jit_path), map_location="cpu").eval()
                self.wcet_fn = torch.jit.load(str(wcet_jit_path), map_location="cpu").eval()
                loaded_jit = True
            except Exception as exc:
                print(
                    f"[AstuteEdgeDeployer] Pre-exported TorchScript incompatible with PyTorch {torch.__version__} "
                    f"({exc}); tracing locally from checkpoint..."
                )

        if not loaded_jit:
            mod = build_model_v3(
                "AstuteEditMamba_v3",
                n_channels=self.n_channels,
                d_joint=self.d_joint,
                n_layers=self.n_layers,
                bank_size=int(ckpt.get("bank_size", 256)),
                top_k=int(ckpt.get("top_k", 7)),
                trim_beta=float(ckpt.get("trim_beta", 0.30)),
            ).cpu().eval()
            mod.load_state_dict(ckpt["model_state_dict"])
            if retrace_local or (nom_jit_path is not None and wcet_jit_path is not None):
                self.nom_fn, self.wcet_fn = trace_edge_bundles(
                    mod, n_channels=self.n_channels, d_joint=self.d_joint, device="cpu"
                )
            else:
                self.nom_fn = NominalEdgeStep(mod).eval()
                self.wcet_fn = AttackWCETEdgeStep(mod).eval()

        self.reset_state()

    def reset_state(self) -> None:
        self.gate.calibrate(self._initial_val_scores)
        self.prev_h = torch.zeros(1, self.d_joint)
        self.h0 = torch.zeros(1, self.d_state)
        self.cb0 = torch.zeros(1, self.d_state, 3)
        self.h1 = torch.zeros(1, self.d_state)
        self.cb1 = torch.zeros(1, self.d_state, 3)
        self.t_step = 0

    @torch.inference_mode()
    def step(self, x_t_np: np.ndarray, update_crc: bool = True) -> Dict[str, Any]:
        x_np = np.asarray(x_t_np, dtype=np.float32).reshape(1, self.n_channels)
        x_t = torch.from_numpy(x_np)
        qt = torch.tensor([[float(self.t_step + 1000)]], dtype=torch.float32)

        x_arb, x_phys, x_temp, nh, nh0, ncb0, nh1, ncb1 = self.nom_fn(
            x_t, self.prev_h, self.h0, self.cb0, self.h1, self.cb1, qt
        )
        err_phys = np.abs(x_np[0] - x_phys.numpy()[0])
        err_temp = np.abs(x_np[0] - x_temp.numpy()[0])
        err_rag = np.abs(x_np[0] - x_arb.numpy()[0])

        pm, ps = self.ch_stats.get("phys", (np.zeros(self.n_channels, np.float32), np.ones(self.n_channels, np.float32)))
        tm, ts = self.ch_stats.get("temp_mh", (np.zeros(self.n_channels, np.float32), np.ones(self.n_channels, np.float32)))
        rm, rs = self.ch_stats.get("rag", (np.zeros(self.n_channels, np.float32), np.ones(self.n_channels, np.float32)))

        phys_norm = np.maximum(0.0, (err_phys - pm) / ps)
        ch_sc = (
            0.50 * phys_norm
            + 0.25 * np.maximum(0.0, (err_temp - tm) / ts)
            + 0.25 * np.maximum(0.0, (err_rag - rm) / rs)
        ).astype(np.float32)

        part_s = np.partition(ch_sc, -self.k_pool)[-self.k_pool :]
        s_t = float(0.65 * np.mean(part_s) + 0.35 * np.mean(ch_sc))
        part_p = np.partition(phys_norm, -self.k_pool)[-self.k_pool :]
        phys_ok = float(0.65 * np.mean(part_p) + 0.35 * np.mean(phys_norm)) <= self.tau_phys

        g_t, pval_t, lam_t = self.gate.step(s_t, phys_clean_proxy=phys_ok, update_crc=update_crc)

        if g_t == 1:
            above = ch_sc > self.ch_edit_thresh
            sel = np.zeros(self.n_channels, dtype=np.float32)
            if np.any(above):
                for idx_c in np.argsort(ch_sc)[-self.k_cap :]:
                    if above[idx_c]:
                        sel[idx_c] = 1.0
            if sel.sum() == 0:
                sel[int(np.argmax(ch_sc))] = 1.0
            keep_mask = torch.from_numpy((1.0 - sel)[None, :])
            x_san, nh, nh0, ncb0, nh1, ncb1 = self.wcet_fn(
                x_t, keep_mask, self.prev_h, self.h0, self.cb0, self.h1, self.cb1, qt
            )
            x_out = x_san.numpy()[0]
        else:
            sel = np.zeros(self.n_channels, dtype=np.float32)
            x_out = x_np[0].copy()

        self.prev_h, self.h0, self.cb0, self.h1, self.cb1 = nh, nh0, ncb0, nh1, ncb1
        self.t_step += 1
        return {
            "x_sanitized": x_out,
            "gate": int(g_t),
            "channel_gate": sel,
            "score": s_t,
            "p_value": float(pval_t),
            "lambda_t": float(lam_t),
        }


def load_config(config_path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(config_path).read_text(encoding="utf-8"))
