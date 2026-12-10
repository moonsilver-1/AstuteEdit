"""Strictly causal SAITS (Diagonally-Masked Self-Attention Imputer) baseline."""

from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.baselines.base import (
    BaseStreamingBaseline,
    CausalWindowDataset,
    causal_stream_predict,
    set_seed,
)


class CausalDMSABlock(nn.Module):
    """Causal Diagonally-Masked Self-Attention block with BOS token to prevent empty-row NaNs."""

    def __init__(self, d_model: int, n_heads: int, window_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.bos = nn.Parameter(torch.zeros(1, 1, d_model))

        # For L real tokens + 1 BOS (total L+1), query t in 0..L-1 attends to keys in [BOS, 0..t-1]
        # i.e. key index <= row index (strictly j < t among real tokens, plus BOS at 0).
        mask = torch.tril(torch.ones(window_size, window_size + 1))
        self.register_buffer("dmsa_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        kv_in = torch.cat([self.bos.expand(b, 1, self.d_model), x], dim=1)  # (B, L+1, D)
        q = self.q_proj(x).view(b, l, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(kv_in).view(b, l + 1, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(kv_in).view(b, l + 1, self.n_heads, self.d_head).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        m = self.dmsa_mask[:l, : l + 1].unsqueeze(0).unsqueeze(0)
        logits = logits.masked_fill(m == 0, -1e9)
        attn = self.drop(F.softmax(logits, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, l, self.d_model)
        h = self.norm1(x + self.out_proj(out))
        return self.norm2(h + self.ffn(h))


class CausalSAITSNet(nn.Module):
    """Two-stage causal DMSA blocks + learned weighted combination."""

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.emb1 = nn.Linear(n_channels * 2, d_model)
        self.emb2 = nn.Linear(n_channels * 2, d_model)
        self.pos = nn.Parameter(torch.randn(1, window_size, d_model) * 0.02)
        self.dmsa1 = CausalDMSABlock(d_model, n_heads, window_size, dropout)
        self.dmsa2 = CausalDMSABlock(d_model, n_heads, window_size, dropout)
        self.head1 = nn.Linear(d_model, n_channels)
        self.head2 = nn.Linear(d_model, n_channels)
        self.weight_proj = nn.Linear(n_channels + d_model, n_channels)

    def forward_masked(
        self, x_masked: torch.Tensor, obs_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, l, _ = x_masked.shape
        pos = self.pos[:, :l, :]
        h1 = self.dmsa1(self.emb1(torch.cat([x_masked, obs_mask], dim=-1)) + pos)
        x_tilde1 = self.head1(h1)

        # Replace missing values with x_tilde1 for stage 2
        x_inter = obs_mask * x_masked + (1.0 - obs_mask) * x_tilde1
        h2 = self.dmsa2(self.emb2(torch.cat([x_inter, obs_mask], dim=-1)) + pos)
        x_tilde2 = self.head2(h2)

        eta = torch.sigmoid(self.weight_proj(torch.cat([obs_mask, h2], dim=-1)))
        x_tilde3 = eta * x_tilde1 + (1.0 - eta) * x_tilde2
        return x_tilde1, x_tilde2, x_tilde3

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        # At causal inference, mask the current step t = L-1 so it is imputed purely from < t.
        obs = torch.ones_like(windows)
        obs[:, -1, :] = 0.0
        x_in = windows * obs
        _, _, x3 = self.forward_masked(x_in, obs)
        return x3[:, -1, :]


class SAITSBaseline(BaseStreamingBaseline):
    name = "SAITS"

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 64,
        n_heads: int = 4,
        mask_ratio: float = 0.2,
        epochs: int = 15,
        batch_size: int = 256,
        lr: float = 1e-3,
        seed: int = 42,
        device: Optional[str] = None,
        train_stride: int = 1,
    ) -> None:
        super().__init__(n_channels=n_channels, window_size=window_size, seed=seed, device=device, train_stride=train_stride)
        set_seed(seed)
        self.net = CausalSAITSNet(
            n_channels=n_channels,
            window_size=window_size,
            d_model=d_model,
            n_heads=n_heads,
        ).to(self.device)
        self.mask_ratio = float(mask_ratio)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)

    def fit(
        self,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "SAITSBaseline":
        t0 = time.perf_counter()
        set_seed(self.seed)
        ds = CausalWindowDataset(x_train, window_size=self.window_size, stride=self.train_stride)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))

        self.net.train()
        for _ in range(self.epochs):
            for win in loader:
                win = win.to(self.device)
                # Random MIT mask + always mask final step on 50% of batch to match streaming inference
                obs = (torch.rand_like(win) > self.mask_ratio).float()
                half = win.size(0) // 2
                obs[:half, -1, :] = 0.0
                art_mask = 1.0 - obs

                x_in = win * obs
                x1, x2, x3 = self.net.forward_masked(x_in, obs)
                mit_loss = (
                    torch.sum(torch.abs(x1 - win) * art_mask)
                    + torch.sum(torch.abs(x2 - win) * art_mask)
                    + torch.sum(torch.abs(x3 - win) * art_mask)
                ) / (3.0 * torch.clamp(art_mask.sum(), min=1.0))
                ort_loss = torch.sum(torch.abs(x3 - win) * obs) / torch.clamp(obs.sum(), min=1.0)
                loss = mit_loss + 0.5 * ort_loss

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            sched.step()

        self._calibrate_channel_stats(lambda arr: self._raw_predict(arr)["raw_err"], x_train, x_val, y_val)
        self.train_time_s = time.perf_counter() - t0
        return self

    def _raw_predict(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        self.net.eval()

        def step_fn(win: torch.Tensor):
            rec = self.net(win)
            err = torch.abs(win[:, -1, :] - rec)
            sc = err.mean(dim=1)
            return sc, err, rec

        _, ch_err, recon = causal_stream_predict(step_fn, x, self.window_size, self.device, batch_size=512)
        return {"raw_err": ch_err, "recon": recon}

    def predict(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        raw = self._raw_predict(x)
        scores, ch_scores = self._normalize_channel_errors(raw["raw_err"])
        return {"scores": scores, "channel_scores": ch_scores, "recon": raw["recon"]}

    def get_torch_module(self) -> nn.Module:
        return self.net
