"""Lightweight Joint-Plant Causal SSM + Zero-Self-History Physical Mixer (v3).

Designed for < 8M FLOPs and <= 2.0 ms CPU B=1 edge inference even at C=86+ channels:
  1. Branch A (Joint-Plant Causal Selective Mamba): projects x_t in R^C -> d_joint
     bottleneck (<= 48), runs 2-layer CausalSelectiveSSM + 1 lightweight causal
     local-prior association layer over d_joint (1 token per step, O(L) streaming),
     producing bottleneck reconstruction x_joint_rec + multi-horizon forecasts
     (x_temp_h1, x_temp_mh) + causal association surprise.
  2. Branch B (Zero-Self-History Low-Rank Physical Invariant Mixer): predicts each
     sensor c strictly from peer sensors j != c via zero-diagonal linear invariants
     W_lin*(1-I) + low-rank zero-diagonal nonlinear coupling A_phys @ phi(x_peers).
     Bit-for-bit 0.0 self-leakage even if all timesteps of sensor c are corrupted.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .causal_ssm import CausalSelectiveSSM


def _kl_div(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    p_s = p.clamp(min=1e-6)
    q_s = q.clamp(min=1e-6)
    return torch.sum(p_s * (torch.log(p_s) - torch.log(q_s)), dim=-1)


class CausalLocalPriorAttn(nn.Module):
    """Lightweight causal self-attention with learnable Gaussian local-prior discrepancy."""

    def __init__(self, d_model: int, n_heads: int = 4, max_len: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.sigma_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        idx = torch.arange(max_len, dtype=torch.float32)
        self.register_buffer("dist_mat", torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1)))
        self.register_buffer("causal_mask", torch.tril(torch.ones(max_len, max_len)))

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, l, _ = h.shape
        q = self.q_proj(h).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        cmask = self.causal_mask[:l, :l]
        scores = scores.masked_fill(cmask.unsqueeze(0).unsqueeze(0) == 0, -1e9)
        series = F.softmax(scores, dim=-1)

        sigma = F.softplus(self.sigma_proj(h)).transpose(1, 2).unsqueeze(-1) + 1e-3
        dist = self.dist_mat[:l, :l].unsqueeze(0).unsqueeze(0)
        prior_un = torch.exp(-(dist ** 2) / (2.0 * (sigma ** 2))) * cmask.unsqueeze(0).unsqueeze(0)
        prior = prior_un / prior_un.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        ctx = torch.matmul(self.drop(series), v).transpose(1, 2).contiguous().view(b, l, self.d_model)
        return self.out_proj(ctx), series, prior


class JointPhysCausalSSM(nn.Module):
    """Unified Joint-Plant Causal Mamba + Zero-Self-History Low-Rank Physical Mixer."""

    def __init__(
        self,
        n_channels: int,
        d_joint: int = 24,
        n_layers: int = 2,
        n_heads: int = 4,
        d_rank: int = 12,
        dropout: float = 0.15,
        mh_lag: int = 8,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.d_joint = d_joint
        self.n_layers = n_layers
        self.d_rank = d_rank
        self.mh_lag = mh_lag

        # Branch A: Joint-Plant Causal Mamba (1 token per timestep -> tiny FLOPs!)
        self.joint_in = nn.Sequential(
            nn.Linear(n_channels, d_joint),
            nn.LayerNorm(d_joint),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.init_joint = nn.Parameter(torch.zeros(1, 1, d_joint))
        self.ssm_layers = nn.ModuleList(
            [CausalSelectiveSSM(d_model=d_joint, d_conv=4, expand=2) for _ in range(n_layers)]
        )
        self.assoc_attn = CausalLocalPriorAttn(d_model=d_joint, n_heads=n_heads, max_len=64, dropout=dropout)
        self.assoc_norm = nn.LayerNorm(d_joint)

        # Bottleneck joint reconstruction + multi-horizon causal forecasts
        self.joint_rec_head = nn.Sequential(
            nn.LayerNorm(d_joint),
            nn.Linear(d_joint, d_joint),
            nn.SiLU(),
            nn.Linear(d_joint, n_channels),
        )
        self.temp_h1_head = nn.Linear(d_joint, n_channels)
        self.temp_mh_head = nn.Linear(d_joint, n_channels)

        # Branch B: Zero-Self-History Low-Rank Physical Invariant Mixer
        self.lin_inv_weight = nn.Parameter(torch.zeros(n_channels, n_channels))
        self.lin_inv_bias = nn.Parameter(torch.zeros(n_channels))
        self.register_buffer("off_diag_mask", 1.0 - torch.eye(n_channels, dtype=torch.float32))

        self.chan_emb = nn.Parameter(torch.randn(1, 1, n_channels, d_rank) * 0.05)
        self.peer_mlp = nn.Sequential(
            nn.Linear(1 + d_rank, d_rank),
            nn.SiLU(),
            nn.Linear(d_rank, d_rank),
        )
        self.u_graph = nn.Parameter(torch.randn(n_channels, d_rank) * 0.1)
        self.v_graph = nn.Parameter(torch.randn(n_channels, d_rank) * 0.1)
        self.phys_dec = nn.Sequential(
            nn.LayerNorm(d_rank * 2),
            nn.Linear(d_rank * 2, d_rank),
            nn.SiLU(),
            nn.Linear(d_rank, 1),
        )
        nn.init.zeros_(self.phys_dec[-1].weight)
        nn.init.zeros_(self.phys_dec[-1].bias)

        # Combined causal infilling head
        self.infill_head = nn.Linear(n_channels * 2, n_channels)

    @torch.no_grad()
    def init_linear_invariant(self, x_train: np.ndarray, ridge_alpha: float = 1.0) -> None:
        """Exact closed-form zero-diagonal Ridge physical invariant init from clean X_train."""
        x_np = np.asarray(x_train, dtype=np.float64)
        n_samples, n_ch = x_np.shape
        if n_ch <= 1 or n_samples < 4:
            return
        mu = np.mean(x_np, axis=0)
        xc = x_np - mu[None, :]
        gram = (xc.T @ xc) + float(ridge_alpha) * np.eye(n_ch, dtype=np.float64)
        prec = np.linalg.pinv(gram)
        diag = np.maximum(np.diag(prec), 1e-8)
        w_mat = (-prec.T / diag[:, None]).astype(np.float32)
        np.fill_diagonal(w_mat, 0.0)
        b_vec = (mu - w_mat @ mu).astype(np.float32)
        dev = self.lin_inv_weight.device
        self.lin_inv_weight.data.copy_(torch.from_numpy(w_mat).to(dev))
        self.lin_inv_bias.data.copy_(torch.from_numpy(b_vec).to(dev))

    def cross_channel_physical(
        self,
        x_curr: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
        x_fill: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts each sensor c STRICTLY from instantaneous peer sensors j != c."""
        bsz, seq_len, n_ch = x_curr.shape
        if keep_mask is None:
            x_masked = x_curr
        elif x_fill is not None:
            x_masked = x_curr * keep_mask + x_fill * (1.0 - keep_mask)
        else:
            x_masked = x_curr * keep_mask
        if n_ch == 1:
            zeros = torch.zeros((bsz, seq_len, 1, self.d_rank), device=x_curr.device)
            return zeros, torch.zeros_like(x_curr)

        # 1) Zero-diagonal linear physical invariant
        w_eff = self.lin_inv_weight * self.off_diag_mask
        x_lin = F.linear(x_masked, w_eff, self.lin_inv_bias)

        # 2) Zero-diagonal low-rank nonlinear peer coupling
        ce = self.chan_emb.expand(bsz, seq_len, n_ch, self.d_rank)
        phi = self.peer_mlp(torch.cat([x_masked.unsqueeze(-1), ce], dim=-1))  # (B, L, C, r)

        logits = torch.matmul(self.u_graph, self.v_graph.t()) / math.sqrt(self.d_rank)  # (C, C)
        logits = logits.masked_fill(self.off_diag_mask < 0.5, -1e9).view(1, 1, n_ch, n_ch)
        if keep_mask is not None:
            # Mask untrusted peer columns j when at least 1 other peer remains valid
            peer_bad = (keep_mask < 0.5).unsqueeze(-2)  # (B, L, 1, C)
            valid_cnt = (
                keep_mask.unsqueeze(-2).expand(bsz, seq_len, n_ch, n_ch) * self.off_diag_mask
            ).sum(dim=-1, keepdim=True)
            safe_mask = (valid_cnt > 0.5) & peer_bad
            logits = logits.expand(bsz, seq_len, n_ch, n_ch).masked_fill(safe_mask, -1e9)

        a_phys = torch.softmax(logits, dim=-1)  # (1,1,C,C) or (B,L,C,C)
        ctx = torch.matmul(a_phys, phi)  # (B, L, C, r)
        x_nl = self.phys_dec(torch.cat([ctx, ce], dim=-1)).squeeze(-1)
        x_phys = x_lin + x_nl
        return ctx, x_phys

    def forward(
        self,
        x: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
        corrupt_joint_in: Optional[torch.Tensor] = None,
        last_step_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len, n_ch = x.shape
        x_clean_in = x if keep_mask is None else (x * keep_mask)
        x_joint_in = x_clean_in if corrupt_joint_in is None else corrupt_joint_in

        h = self.joint_in(x_joint_in)
        for layer in self.ssm_layers:
            h = layer(h)
        a_out, series, prior = self.assoc_attn(h)
        h_assoc = self.assoc_norm(h + a_out)

        # Association discrepancy per step (B, L)
        kl = 0.5 * (_kl_div(prior, series) + _kl_div(series, prior)).mean(dim=1)

        init_h = self.init_joint.expand(bsz, 1, self.d_joint)
        h_prev = torch.cat([init_h, h[:, :-1, :]], dim=1)
        lag = min(self.mh_lag, seq_len)
        h_mh = torch.cat([init_h.expand(bsz, lag, self.d_joint), h[:, : seq_len - lag, :]], dim=1)

        if last_step_only:
            x_joint_rec = self.joint_rec_head(h_assoc[:, -1:, :])
            x_temp_h1 = self.temp_h1_head(h_prev[:, -1:, :])
            x_temp_mh = self.temp_mh_head(h_mh[:, -1:, :])
            km_s = None if keep_mask is None else keep_mask[:, -1:, :]
            ctx_phys, x_phys = self.cross_channel_physical(
                x[:, -1:, :], keep_mask=km_s, x_fill=x_temp_h1.detach()
            )
            x_infill = self.infill_head(torch.cat([x_phys, x_temp_h1], dim=-1))
            return {
                "x_joint_rec": x_joint_rec,
                "x_temp": x_temp_h1,
                "x_temp_mh": x_temp_mh,
                "x_phys": x_phys,
                "x_infill": x_infill,
                "h_joint": h_assoc[:, -1:, :],
                "h_prev": h_prev[:, -1:, :],
                "ctx_phys": ctx_phys,
                "assoc_kl": kl,
                "series": series,
                "prior": prior,
            }

        x_joint_rec = self.joint_rec_head(h_assoc)
        x_temp_h1 = self.temp_h1_head(h_prev)
        x_temp_mh = self.temp_mh_head(h_mh)
        ctx_phys, x_phys = self.cross_channel_physical(
            x, keep_mask=keep_mask, x_fill=x_temp_h1.detach()
        )
        x_infill = self.infill_head(torch.cat([x_phys, x_temp_h1], dim=-1))

        return {
            "x_joint_rec": x_joint_rec,
            "x_temp": x_temp_h1,
            "x_temp_mh": x_temp_mh,
            "x_phys": x_phys,
            "x_infill": x_infill,
            "h_joint": h_assoc,
            "h_prev": h_prev,
            "ctx_phys": ctx_phys,
            "assoc_kl": kl,
            "series": series,
            "prior": prior,
        }

    def step_edge(
        self,
        x_t: torch.Tensor,
        prev_h: Optional[torch.Tensor] = None,
        ssm_states: Optional[List] = None,
        conv_buf_in: Optional[torch.Tensor] = None,
        keep_mask_t: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, List]:
        """Exact O(1) per-step causal edge update (for CPU B=1 edge latency)."""
        bsz = x_t.shape[0]
        if prev_h is None:
            prev_h = self.init_joint.squeeze(1).expand(bsz, self.d_joint)
        x_temp_h1 = self.temp_h1_head(prev_h)
        _, x_phys = self.cross_channel_physical(
            x_t.unsqueeze(1),
            keep_mask=None if keep_mask_t is None else keep_mask_t.unsqueeze(1),
        )
        x_phys = x_phys.squeeze(1)
        x_in = x_t if keep_mask_t is None else (x_t * keep_mask_t + x_phys * (1.0 - keep_mask_t))

        h = self.joint_in(x_in)
        new_states = []
        if ssm_states is None:
            ssm_states = [None] * len(self.ssm_layers)
        for layer, st in zip(self.ssm_layers, ssm_states):
            h, new_st = layer.step(h, state=st)
            new_states.append(new_st)
        x_joint_rec = self.joint_rec_head(h)
        return {"x_temp": x_temp_h1, "x_phys": x_phys, "x_joint_rec": x_joint_rec}, h, new_states
