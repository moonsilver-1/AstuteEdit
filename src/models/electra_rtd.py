"""ELECTRA Counterfactual Span-Generator & All-Token RTD Attribution (v2).

Vectorized hard-negative sampling for fast GPU training + zero-self-history
physical invariant discrepancy features.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class ElectraCPSModule(nn.Module):
    """Counterfactual Span Generator + 3-Expert RTD Origin Router."""

    def __init__(self, n_channels: int, d_model: int = 48) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.d_model = d_model

        self.span_gen = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

        # Discrepancy features: [res_temp, res_temp_mh, res_phys, |res_temp|, |res_temp_mh|, |res_phys|, dx]
        in_dim = 7 + d_model * 2
        self.router = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 3),
        )

        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, d_model // 2),
                    nn.SiLU(),
                    nn.Linear(d_model // 2, 3),
                )
                for _ in range(3)
            ]
        )

    @torch.no_grad()
    def sample_hard_negatives(
        self,
        x_clean: torch.Tensor,
        x_gen: torch.Tensor,
        fault_prob: float = 0.25,
        attack_prob: float = 0.25,
        min_span: int = 4,
        max_span: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-sync vectorized generation of Normal (0), Fault (1), and Stealth-Attack (2) spans."""
        import numpy as np

        bsz, seq_len, n_ch = x_clean.shape
        device = x_clean.device
        max_s = min(max_span, max(2, seq_len // 2))
        min_s = min(min_span, max_s)

        u = np.random.rand(bsz)
        is_flt = u < fault_prob
        is_atk = (u >= fault_prob) & (u < fault_prob + attack_prob)

        spans = np.random.randint(min_s, max_s + 1, size=bsz)
        starts = np.minimum(
            np.random.randint(0, max(1, seq_len - min_s + 1), size=bsz),
            np.maximum(0, seq_len - spans),
        )
        t_grid = np.arange(seq_len)[None, :]
        t_mask = (t_grid >= starts[:, None]) & (t_grid < (starts + spans)[:, None])

        # Fault channel masks (single channel per faulted sample)
        flt_ch = np.random.randint(0, n_ch, size=bsz)
        flt_cmask = np.zeros((bsz, n_ch), dtype=bool)
        flt_cmask[np.arange(bsz), flt_ch] = True
        flt_mask_np = is_flt[:, None, None] & t_mask[:, :, None] & flt_cmask[:, None, :]

        # Attack channel masks (1..min(3, n_ch) channels per attacked sample)
        k_atk = np.random.randint(1, min(4, n_ch + 1), size=bsz)
        ranks = np.argsort(np.argsort(np.random.rand(bsz, n_ch), axis=1), axis=1)
        atk_cmask = ranks >= (n_ch - k_atk[:, None])
        atk_mask_np = is_atk[:, None, None] & t_mask[:, :, None] & atk_cmask[:, None, :]

        # Build fault values (mixture of step bias and ramp)
        signs = np.where(np.random.rand(bsz, 1, n_ch) > 0.5, 1.0, -1.0).astype(np.float32)
        mags = np.random.uniform(0.6, 2.5, size=(bsz, 1, n_ch)).astype(np.float32)
        ramp_mask = (np.random.rand(bsz) > 0.5)[:, None, None]
        rel_t = np.clip((t_grid - starts[:, None]) / np.maximum(spans[:, None] - 1, 1), 0.0, 1.0)[:, :, None].astype(np.float32)
        flt_delta = np.where(ramp_mask, signs * mags * rel_t, signs * mags)

        # Build stealth attack values (counterfactual generator + subtle offset)
        atk_off = np.random.uniform(0.5, 1.8, size=(bsz, 1, n_ch)).astype(np.float32) * np.where(
            np.random.rand(bsz, 1, n_ch) > 0.5, 1.0, -1.0
        ).astype(np.float32)

        flt_mask = torch.from_numpy(flt_mask_np).to(device)
        atk_mask = torch.from_numpy(atk_mask_np).to(device)
        flt_delta_t = torch.from_numpy(flt_delta).to(device)
        atk_off_t = torch.from_numpy(atk_off).to(device)

        x_corrupt = torch.where(flt_mask, x_clean + flt_delta_t, x_clean)
        x_corrupt = torch.where(atk_mask, x_gen + atk_off_t, x_corrupt)

        labels = torch.zeros((bsz, seq_len, n_ch), device=device, dtype=torch.long)
        labels = torch.where(flt_mask, torch.ones_like(labels), labels)
        labels = torch.where(atk_mask, torch.full_like(labels, 2), labels)
        return x_corrupt, labels

    def generate_counterfactual(self, z_prev: torch.Tensor, z_phys: torch.Tensor) -> torch.Tensor:
        return self.span_gen(torch.cat([z_prev, z_phys], dim=-1)).squeeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        x_temp: torch.Tensor,
        x_temp_mh: torch.Tensor,
        x_phys: torch.Tensor,
        z_prev: torch.Tensor,
        z_phys: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        res_temp = x - x_temp
        res_mh = x - x_temp_mh
        res_phys = x - x_phys
        dx = torch.zeros_like(x)
        if x.shape[1] > 1:
            dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]

        disc_feats = torch.stack(
            [
                res_temp,
                res_mh,
                res_phys,
                res_temp.abs(),
                res_mh.abs(),
                res_phys.abs(),
                dx,
            ],
            dim=-1,
        )
        feat = torch.cat([disc_feats, z_prev, z_phys], dim=-1)

        route_probs = torch.softmax(self.router(feat), dim=-1)
        expert_logits = torch.stack([exp(feat) for exp in self.experts], dim=-2)
        rtd_logits = (route_probs.unsqueeze(-1) * expert_logits).sum(dim=-2)

        probs = torch.softmax(rtd_logits, dim=-1)
        anomaly_prob = 1.0 - probs[..., 0]

        return {
            "rtd_logits": rtd_logits,
            "rtd_probs": probs,
            "route_probs": route_probs,
            "anomaly_prob": anomaly_prob,
            "res_temp": res_temp,
            "res_phys": res_phys,
        }
