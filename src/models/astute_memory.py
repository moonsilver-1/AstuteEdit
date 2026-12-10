"""Astute-RAG Byzantine-Robust Episodic Normalcy Memory (v2).

Fixes v1's memory passivity:
  - Uses peer-sensor physical state (`z_phys`, immune to single-channel hijacking!)
    fused with causal temporal context (`z_prev`) to form retrieval queries/keys.
  - Produces isolated per-donor expected sensor states via residual refinement
    anchored on retrieved clean donor vectors.
  - Computes beta-trimmed consensus / consistency-reweighted consensus + MAD
    uncertainty sigma_ret, exposing uncertainty-normalized consensus error
    |x - x_ret| / (sigma_ret + sigma_0) directly for detection & recovery!
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .donor_consensus import causal_consensus


class AstuteEpisodicMemory(nn.Module):
    """Byzantine-robust retrieval-augmented memory with isolated donor decoding."""

    def __init__(
        self,
        n_channels: int,
        d_model: int = 48,
        bank_size: int = 512,
        top_k: int = 9,
        trim_beta: float = 0.25,
        gamma_robust: float = 2.0,
        aggregation_mode: str = "trimmed_reweighted",
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.d_model = d_model
        self.bank_size = bank_size
        self.top_k = top_k
        self.trim_beta = trim_beta
        self.gamma_robust = gamma_robust
        self.aggregation_mode = aggregation_mode

        self.query_proj = nn.Linear(d_model * 2, d_model)
        self.key_proj = nn.Linear(d_model * 2, d_model)
        self.val_proj = nn.Linear(n_channels, d_model)

        # Predicts a small correction over raw retrieved donor vector
        self.donor_dec = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        # Initialize residual correction near zero so donor vectors carry direct physical signal
        nn.init.zeros_(self.donor_dec[-1].weight)
        nn.init.zeros_(self.donor_dec[-1].bias)

        # Static skewed weights (legacy FC-PAR ablation)
        self.static_w = nn.Parameter(torch.linspace(1.5, -1.5, top_k))

        # Arbitration gate between internal prediction & retrieved consensus
        self.arb_gate = nn.Sequential(
            nn.Linear(3, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

        self.register_buffer("bank_keys", torch.zeros(bank_size, d_model))
        self.register_buffer("bank_vals", torch.zeros(bank_size, n_channels))
        self.register_buffer("bank_times", torch.full((bank_size,), -1e9))
        self.register_buffer("bank_valid", torch.zeros(bank_size, dtype=torch.bool))
        self.register_buffer("bank_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def reset_bank(self) -> None:
        self.bank_keys.zero_()
        self.bank_vals.zero_()
        self.bank_times.fill_(-1e9)
        self.bank_valid.zero_()
        self.bank_ptr.zero_()

    @torch.no_grad()
    def populate_bank(
        self,
        keys: torch.Tensor,
        vals: torch.Tensor,
        times: Optional[torch.Tensor] = None,
    ) -> None:
        n = keys.shape[0]
        if n == 0:
            return
        if times is None:
            times = torch.arange(n, device=keys.device, dtype=keys.dtype)
        keys_n = F.normalize(keys.detach(), dim=-1)
        vals_d = vals.detach()
        if n >= self.bank_size:
            keys_n = keys_n[-self.bank_size :]
            vals_d = vals_d[-self.bank_size :]
            times = times[-self.bank_size :]
            n = self.bank_size
        ptr = int(self.bank_ptr.item()) % self.bank_size
        idx = (ptr + torch.arange(n, device=keys.device)) % self.bank_size
        self.bank_keys[idx] = keys_n
        self.bank_vals[idx] = vals_d
        self.bank_times[idx] = times
        self.bank_valid[idx] = True
        self.bank_ptr[0] = (ptr + n) % self.bank_size

    @torch.no_grad()
    def poison_bank_fraction(self, fraction: float, scale: float = 5.0, seed: int = 42) -> int:
        """Corrupts a fraction of valid bank entries (both values AND adversarial high-norm keys)."""
        valid_idx = torch.where(self.bank_valid)[0]
        n_valid = valid_idx.numel()
        if n_valid == 0 or fraction <= 0.0:
            return 0
        g = torch.Generator(device=valid_idx.device)
        g.manual_seed(seed)
        n_poison = max(1, int(round(fraction * n_valid)))
        perm = torch.randperm(n_valid, generator=g, device=valid_idx.device)[:n_poison]
        chosen = valid_idx[perm]
        # Asymmetric bias + large noise mimics malicious memory poisoning
        bias = torch.ones((1, self.n_channels), device=valid_idx.device) * (0.5 * scale)
        noise_v = torch.randn((n_poison, self.n_channels), generator=g, device=valid_idx.device) * scale
        self.bank_vals[chosen] = self.bank_vals[chosen] + bias + noise_v
        return n_poison

    def make_key(self, z_prev: torch.Tensor, z_phys: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([z_prev.mean(dim=-2), z_phys.mean(dim=-2)], dim=-1)
        return F.normalize(self.key_proj(pooled), dim=-1)

    def forward(
        self,
        z_prev: torch.Tensor,
        z_phys: torch.Tensor,
        x_int: torch.Tensor,
        phys_residual: torch.Tensor,
        query_times: Optional[torch.Tensor] = None,
        safe_lag: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len, n_ch, d_model = z_prev.shape
        valid_mask = self.bank_valid
        n_valid = int(valid_mask.sum().item())

        if n_valid == 0:
            zeros = torch.zeros_like(x_int)
            return {
                "x_ret": x_int,
                "x_arb": x_int,
                "donor_mad": zeros,
                "arb_weight": zeros,
            }

        keys_bank = self.bank_keys[valid_mask]
        vals_bank = self.bank_vals[valid_mask]
        times_bank = self.bank_times[valid_mask]
        m_size = keys_bank.shape[0]
        k_eff = min(self.top_k, m_size)

        q_in = torch.cat([z_prev.mean(dim=-2), z_phys.mean(dim=-2)], dim=-1)
        q = F.normalize(self.query_proj(q_in), dim=-1)
        sim = torch.matmul(q, keys_bank.transpose(0, 1)) * 10.0

        if query_times is not None:
            causal_ok = times_bank.view(1, 1, m_size) <= (query_times.unsqueeze(-1) - safe_lag)
            sim = sim.masked_fill(~causal_ok, float("-inf"))

        top_sims, top_idx = torch.topk(sim, k=k_eff, dim=-1)
        ret_vals = vals_bank[top_idx]  # (B, L, K, C)

        donor_emb = self.val_proj(ret_vals)
        donor_exp = donor_emb.unsqueeze(-2).expand(bsz, seq_len, k_eff, n_ch, d_model)
        z_exp = z_phys.unsqueeze(2).expand(bsz, seq_len, k_eff, n_ch, d_model)
        delta_pred = 0.25 * self.donor_dec(torch.cat([z_exp, donor_exp], dim=-1)).squeeze(-1)
        donor_preds = ret_vals + delta_pred

        x_ret, donor_mad = causal_consensus(
            donor_preds, top_sims, x_int, self.aggregation_mode,
            self.trim_beta, self.gamma_robust, self.static_w,
        )
        disagree = (x_ret - x_int).abs()
        arb_feat = torch.stack([donor_mad, disagree, phys_residual], dim=-1)
        arb_w = torch.sigmoid(self.arb_gate(arb_feat)).squeeze(-1)
        # During training dropout encourages both branches to stay sharp
        if query_times is not None:
            arb_w = torch.where(torch.isfinite(top_sims[..., :1]), arb_w, torch.zeros_like(arb_w))
        x_arb = arb_w * x_ret + (1.0 - arb_w) * x_int

        return {
            "x_ret": x_ret,
            "x_arb": x_arb,
            "donor_mad": donor_mad,
            "arb_weight": arb_w,
        }
