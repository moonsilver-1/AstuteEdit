"""Causal ModernTCN (ICLR 2024) streaming anomaly detector and reconstructor."""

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


class CausalDepthwiseConv1d(nn.Module):
    """Strictly causal 1D depthwise convolution via left-only padding."""

    def __init__(self, channels: int, kernel_size: int = 9, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=channels,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class ModernTCNBlock(nn.Module):
    """Decoupled temporal depthwise conv + ConvFFN1 (feature) + ConvFFN2 (variable)."""

    def __init__(self, n_vars: int, d_model: int, kernel_size: int = 9, dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model
        cd = n_vars * d_model
        self.dw_conv = CausalDepthwiseConv1d(cd, kernel_size=kernel_size, dilation=dilation)
        self.norm = nn.GroupNorm(n_vars, cd)

        # ConvFFN1: per-variable feature mixing (grouped by n_vars)
        self.ffn1 = nn.Sequential(
            nn.Conv1d(cd, cd * 2, kernel_size=1, groups=n_vars),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(cd * 2, cd, kernel_size=1, groups=n_vars),
        )
        # ConvFFN2: cross-variable mixing (grouped by d_model after transpose)
        self.ffn2 = nn.Sequential(
            nn.Conv1d(cd, cd * 2, kernel_size=1, groups=d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(cd * 2, cd, kernel_size=1, groups=d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, M, D, L)
        b, m, d, l = x.shape
        res = x
        z = x.reshape(b, m * d, l)
        z = self.dw_conv(z)
        z = self.norm(z)
        z = self.ffn1(z)

        # Transpose (B, M, D, L) -> (B, D, M, L) for variable-wise ConvFFN2
        z = z.reshape(b, m, d, l).permute(0, 2, 1, 3).reshape(b, d * m, l)
        z = self.ffn2(z)
        z = z.reshape(b, d, m, l).permute(0, 2, 1, 3)
        return res + z


class ModernTCNNet(nn.Module):
    """Causal ModernTCN predicting current step `t` strictly from `[t-L+1 .. t-1]`."""

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 16,
        n_layers: int = 2,
        kernel_size: int = 9,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.window_size = window_size
        self.d_model = d_model
        self.in_proj = nn.Conv1d(n_channels, n_channels * d_model, kernel_size=1, groups=n_channels)
        self.blocks = nn.ModuleList(
            [
                ModernTCNBlock(
                    n_vars=n_channels,
                    d_model=d_model,
                    kernel_size=kernel_size,
                    dilation=2 ** i,
                    dropout=dropout,
                )
                for i in range(n_layers)
            ]
        )
        self.head = nn.Conv1d(n_channels * d_model, n_channels, kernel_size=1, groups=n_channels)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        # windows: (B, L, C) -> use strictly past windows[:, :-1, :] to predict step -1
        past = windows[:, :-1, :].permute(0, 2, 1)  # (B, C, L-1)
        b, c, l = past.shape
        z = self.in_proj(past).reshape(b, c, self.d_model, l)
        for blk in self.blocks:
            z = blk(z)
        last = z[:, :, :, -1:].reshape(b, c * self.d_model, 1)
        pred = self.head(last).squeeze(-1)  # (B, C)
        return pred


class ModernTCNBaseline(BaseStreamingBaseline):
    name = "ModernTCN"

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 16,
        n_layers: int = 2,
        kernel_size: int = 9,
        epochs: int = 15,
        batch_size: int = 256,
        lr: float = 1e-3,
        seed: int = 42,
        device: Optional[str] = None,
        train_stride: int = 1,
    ) -> None:
        super().__init__(n_channels=n_channels, window_size=window_size, seed=seed, device=device, train_stride=train_stride)
        set_seed(seed)
        # Keep total width bounded for high-C datasets like HAI (C~80)
        eff_d = min(d_model, max(4, 256 // max(1, n_channels)))
        self.net = ModernTCNNet(
            n_channels=n_channels,
            window_size=window_size,
            d_model=eff_d,
            n_layers=n_layers,
            kernel_size=kernel_size,
        ).to(self.device)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)

    def fit(
        self,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "ModernTCNBaseline":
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
                loss = F.smooth_l1_loss(pred, target)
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
