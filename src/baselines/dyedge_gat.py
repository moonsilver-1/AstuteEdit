"""Strictly causal DyEdgeGAT (IEEE IoT-J 2024) streaming baseline.

Implements Dynamic Edge via Graph Attention for IIoT telemetry following:
  M. Zhao and O. Fink, "DyEdgeGAT: Dynamic Edge via Graph Attention for Early
  Fault Detection in IIoT Systems," IEEE Internet Things J., vol. 11, no. 13,
  pp. 22950-22965, Jul. 2024.

Key architectural mechanisms:
  1. Per-sensor temporal encoder over causal past window x_{t-L+1:t-1}.
  2. Operating-condition context extraction modulating dynamic inter-sensor
     edge attention weights at every step t.
  3. Multi-head dynamic edge-conditioned Graph Attention with residual node
     update predicting x_t.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional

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


class DynamicEdgeGATLayer(nn.Module):
    """Multi-head dynamic edge-conditioned graph attention modulated by operating context."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        # Dynamic operating-condition gate modulates edge affinity across regimes
        self.cond_q = nn.Linear(d_model, d_model)
        self.cond_k = nn.Linear(d_model, d_model)
        self.edge_bias_src = nn.Linear(d_model, n_heads)
        self.edge_bias_dst = nn.Linear(d_model, n_heads)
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

    def forward(self, h: torch.Tensor, op_cond: torch.Tensor) -> torch.Tensor:
        # h: (B, C, D), op_cond: (B, D)
        b, c, d = h.shape
        # Condition-modulated queries and keys form dynamic time-varying edges
        cq = torch.tanh(self.cond_q(op_cond)).unsqueeze(1)  # (B, 1, D)
        ck = torch.tanh(self.cond_k(op_cond)).unsqueeze(1)  # (B, 1, D)
        q = (self.q_proj(h) * (1.0 + cq)).view(b, c, self.n_heads, self.d_head).transpose(1, 2)
        k = (self.k_proj(h) * (1.0 + ck)).view(b, c, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(b, c, self.n_heads, self.d_head).transpose(1, 2)

        # Dynamic edge logits = bilinear interaction + additive GAT edge terms
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, C, C)
        es = self.edge_bias_src(h).transpose(1, 2).unsqueeze(-1)  # (B, H, C, 1)
        ed = self.edge_bias_dst(h).transpose(1, 2).unsqueeze(-2)  # (B, H, 1, C)
        logits = F.leaky_relu(logits + es + ed, negative_slope=0.2)

        attn = self.drop(F.softmax(logits, dim=-1))
        agg = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, c, d)
        x = self.norm1(h + self.out_proj(agg))
        return self.norm2(x + self.ffn(x))


class DyEdgeGATNet(nn.Module):
    """Causal DyEdgeGAT predicting x_t from past dynamics and dynamic inter-sensor edges."""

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
        self.window_size = window_size
        self.d_model = d_model

        # Temporal node encoder over past (L-1) ticks per sensor
        self.temp_conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.node_proj = nn.Linear(16 * max(1, window_size - 1), d_model)
        self.sensor_emb = nn.Parameter(torch.randn(1, n_channels, d_model) * 0.05)

        # Operating-condition context extractor from plantwide temporal statistics
        self.cond_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.gat1 = DynamicEdgeGATLayer(d_model, n_heads=n_heads, dropout=dropout)
        self.gat2 = DynamicEdgeGATLayer(d_model, n_heads=n_heads, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        # windows: (B, L, C) -> strictly causal past (B, L-1, C)
        past = windows[:, :-1, :]
        b, lm1, c = past.shape
        x_node = past.transpose(1, 2).reshape(b * c, 1, lm1)
        feat = self.temp_conv(x_node).reshape(b, c, -1)
        h = self.node_proj(feat) + self.sensor_emb  # (B, C, D)

        # Operating condition context = mean & std pooling across sensors
        op_mean = h.mean(dim=1)
        op_std = h.std(dim=1, unbiased=False)
        op_cond = self.cond_net(torch.cat([op_mean, op_std], dim=-1))  # (B, D)

        h1 = self.gat1(h, op_cond)
        h2 = self.gat2(h1, op_cond)
        out = self.head(torch.cat([h2, op_cond.unsqueeze(1).expand(-1, c, -1)], dim=-1)).squeeze(-1)
        return out  # (B, C)


class DyEdgeGATBaseline(BaseStreamingBaseline):
    name = "DyEdgeGAT"

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 64,
        n_heads: int = 4,
        epochs: int = 15,
        batch_size: int = 256,
        lr: float = 1e-3,
        seed: int = 42,
        device: Optional[str] = None,
        train_stride: int = 1,
    ) -> None:
        super().__init__(
            n_channels=n_channels,
            window_size=window_size,
            seed=seed,
            device=device,
            train_stride=train_stride,
        )
        set_seed(seed)
        self.net = DyEdgeGATNet(
            n_channels=n_channels,
            window_size=window_size,
            d_model=d_model,
            n_heads=n_heads,
        ).to(self.device)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)

    def fit(
        self,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "DyEdgeGATBaseline":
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
                target = win[:, -1, :]
                pred = self.net(win)
                loss = F.mse_loss(pred, target)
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
            pred = self.net(win)
            err = torch.abs(win[:, -1, :] - pred)
            sc = err.mean(dim=1)
            return sc, err, pred

        _, ch_err, recon = causal_stream_predict(step_fn, x, self.window_size, self.device, batch_size=512)
        return {"raw_err": ch_err, "recon": recon}

    def predict(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        raw = self._raw_predict(x)
        scores, ch_scores = self._normalize_channel_errors(raw["raw_err"])
        return {"scores": scores, "channel_scores": ch_scores, "recon": raw["recon"]}

    def get_torch_module(self) -> nn.Module:
        return self.net
