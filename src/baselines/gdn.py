"""Causal GDN (AAAI 2021 Graph Deviation Network) streaming baseline."""

from __future__ import annotations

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


class GDNNet(nn.Module):
    """Graph Deviation Network predicting `x_t` from causal past `x_{t-L+1:t-1}` via Top-K GAT."""

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 64,
        top_k: int = 15,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.window_size = window_size
        self.d_model = d_model
        self.top_k = min(top_k, max(1, n_channels))

        self.emb = nn.Parameter(torch.randn(n_channels, d_model) * 0.1)
        self.in_proj = nn.Linear(max(1, window_size - 1), d_model)
        self.w_node = nn.Linear(d_model, d_model, bias=False)
        self.att_src = nn.Linear(d_model * 2, 1, bias=False)
        self.att_dst = nn.Linear(d_model * 2, 1, bias=False)
        self.out_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def _top_k_adj(self) -> torch.Tensor:
        emb_norm = F.normalize(self.emb, p=2, dim=-1)
        sim = torch.matmul(emb_norm, emb_norm.t())  # (C, C)
        if self.n_channels > 1:
            sim = sim - torch.eye(self.n_channels, device=sim.device) * 1e6
        k = min(self.top_k, self.n_channels)
        _, top_idx = torch.topk(sim, k=k, dim=-1)
        mask = torch.full_like(sim, -1e9)
        mask.scatter_(1, top_idx, 0.0)
        return mask  # 0 for allowed neighbors, -1e9 otherwise

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        # windows: (B, L, C) -> past (B, C, L-1)
        past = windows[:, :-1, :].permute(0, 2, 1)  # (B, C, L-1)
        h = F.relu(self.in_proj(past))  # (B, C, D)
        wh = self.w_node(h)  # (B, C, D)

        b, c, d = wh.shape
        emb_b = self.emb.unsqueeze(0).expand(b, c, d)
        g = torch.cat([wh, emb_b], dim=-1)  # (B, C, 2D)

        e_src = self.att_src(g)  # (B, C, 1)
        e_dst = self.att_dst(g).transpose(1, 2)  # (B, 1, C)
        attn_logits = F.leaky_relu(e_src + e_dst, negative_slope=0.2)  # (B, C, C)
        attn_logits = attn_logits + self._top_k_adj().unsqueeze(0)
        alpha = F.softmax(attn_logits, dim=-1)  # (B, C, C)

        agg = F.relu(torch.bmm(alpha, wh))  # (B, C, D)
        fused = agg * emb_b
        pred = self.out_mlp(fused).squeeze(-1)  # (B, C)
        return pred


class GDNBaseline(BaseStreamingBaseline):
    name = "GDN"

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 64,
        top_k: int = 15,
        epochs: int = 15,
        batch_size: int = 256,
        lr: float = 1e-3,
        seed: int = 42,
        device: Optional[str] = None,
        train_stride: int = 1,
    ) -> None:
        super().__init__(n_channels=n_channels, window_size=window_size, seed=seed, device=device, train_stride=train_stride)
        set_seed(seed)
        self.net = GDNNet(
            n_channels=n_channels,
            window_size=window_size,
            d_model=d_model,
            top_k=top_k,
        ).to(self.device)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)

    def fit(
        self,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "GDNBaseline":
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
