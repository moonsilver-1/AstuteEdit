"""Causal Anomaly Transformer (ICLR 2022) with Association Discrepancy."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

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


def _kl_div(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    # p, q: (B, H, L, L)
    p_safe = torch.clamp(p, min=1e-6)
    q_safe = torch.clamp(q, min=1e-6)
    return torch.sum(p_safe * (torch.log(p_safe) - torch.log(q_safe)), dim=-1)  # (B, H, L)


class CausalAnomalyAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.sigma_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        idx = torch.arange(window_size, dtype=torch.float32)
        dist = torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1))  # (L, L)
        causal_mask = torch.tril(torch.ones(window_size, window_size))
        self.register_buffer("dist_mat", dist)
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, l, _ = x.shape
        q = self.q_proj(x).view(b, l, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(b, l, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(b, l, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        cmask = self.causal_mask[:l, :l]
        scores = scores.masked_fill(cmask.unsqueeze(0).unsqueeze(0) == 0, -1e9)
        series = F.softmax(scores, dim=-1)

        sigma = F.softplus(self.sigma_proj(x)).transpose(1, 2).unsqueeze(-1) + 1e-3  # (B, H, L, 1)
        dist = self.dist_mat[:l, :l].unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)
        prior_unnorm = torch.exp(-(dist ** 2) / (2.0 * (sigma ** 2))) * cmask.unsqueeze(0).unsqueeze(0)
        prior = prior_unnorm / torch.clamp(prior_unnorm.sum(dim=-1, keepdim=True), min=1e-6)

        out = torch.matmul(self.drop(series), v)
        out = out.transpose(1, 2).contiguous().view(b, l, self.d_model)
        return self.out_proj(out), series, prior


class AnomalyTransformerNet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 48,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(n_channels, d_model)
        self.pos = nn.Parameter(torch.randn(1, window_size, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [CausalAnomalyAttention(d_model, n_heads, window_size, dropout) for _ in range(n_layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_model * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 2, d_model),
                )
                for _ in range(n_layers)
            ]
        )
        self.ffn_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.out_proj = nn.Linear(d_model, n_channels)

    def forward_with_assoc(
        self, windows: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        # Mask current step in input or apply dropout bottleneck; here we keep bottleneck + dropout
        # and evaluate association discrepancy at the causal frontier.
        b, l, _ = windows.shape
        h = self.in_proj(windows) + self.pos[:, :l, :]
        series_list, prior_list = [], []
        for attn, n1, ffn, n2 in zip(self.layers, self.norms, self.ffns, self.ffn_norms):
            a_out, s, p = attn(h)
            h = n1(h + a_out)
            h = n2(h + ffn(h))
            series_list.append(s)
            prior_list.append(p)
        recon = self.out_proj(h)
        return recon, series_list, prior_list

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        recon, _, _ = self.forward_with_assoc(windows)
        return recon[:, -1, :]


class AnomalyTransformerBaseline(BaseStreamingBaseline):
    name = "AnomalyTransformer"

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 48,
        n_heads: int = 4,
        n_layers: int = 2,
        k_reg: float = 1.0,
        temp: float = 50.0,
        epochs: int = 15,
        batch_size: int = 256,
        lr: float = 1e-3,
        seed: int = 42,
        device: Optional[str] = None,
        train_stride: int = 1,
    ) -> None:
        super().__init__(n_channels=n_channels, window_size=window_size, seed=seed, device=device, train_stride=train_stride)
        set_seed(seed)
        eff_d = min(d_model, max(16, (n_channels * 2 // n_heads) * n_heads))
        self.net = AnomalyTransformerNet(
            n_channels=n_channels,
            window_size=window_size,
            d_model=eff_d,
            n_heads=n_heads,
            n_layers=n_layers,
        ).to(self.device)
        self.k_reg = float(k_reg)
        self.temp = float(temp)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)

    def fit(
        self,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "AnomalyTransformerBaseline":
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
                recon, s_list, p_list = self.net.forward_with_assoc(win)
                rec_loss = F.mse_loss(recon, win)

                series_loss = 0.0
                prior_loss = 0.0
                for s, p in zip(s_list, p_list):
                    series_loss = series_loss + (_kl_div(p, s.detach()) + _kl_div(s.detach(), p)).mean()
                    prior_loss = prior_loss + (_kl_div(p.detach(), s) + _kl_div(s, p.detach())).mean()
                series_loss = series_loss / len(s_list)
                prior_loss = prior_loss / len(s_list)

                loss1 = rec_loss - self.k_reg * series_loss
                loss2 = rec_loss + self.k_reg * prior_loss

                opt.zero_grad()
                loss1.backward(retain_graph=True)
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            sched.step()

        self._calibrate_channel_stats(lambda arr: self._raw_predict(arr)["raw_err"], x_train, x_val, y_val)
        self.train_time_s = time.perf_counter() - t0
        return self

    def _raw_predict(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        self.net.eval()

        def step_fn(win: torch.Tensor):
            recon, s_list, p_list = self.net.forward_with_assoc(win)
            ass_dis = 0.0
            for s, p in zip(s_list, p_list):
                ass_dis = ass_dis + (_kl_div(p, s) + _kl_div(s, p)).mean(dim=1)  # (B, L)
            ass_dis = ass_dis / len(s_list)
            metric = F.softmax((-ass_dis) * self.temp, dim=-1)[:, -1:]  # (B, 1)
            ch_err = torch.abs(win[:, -1, :] - recon[:, -1, :]) * (1.0 + metric)
            sc = ch_err.mean(dim=1)
            return sc, ch_err, recon[:, -1, :]

        _, ch_err, recon = causal_stream_predict(step_fn, x, self.window_size, self.device, batch_size=512)
        return {"raw_err": ch_err, "recon": recon}

    def predict(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        raw = self._raw_predict(x)
        scores, ch_scores = self._normalize_channel_errors(raw["raw_err"])
        return {"scores": scores, "channel_scores": ch_scores, "recon": raw["recon"]}

    def get_torch_module(self) -> nn.Module:
        return self.net
