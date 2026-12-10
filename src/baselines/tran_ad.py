"""Causal TranAD (VLDB 2022) streaming anomaly detector and reconstructor."""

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


class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TranADNet(nn.Module):
    """Two-phase self-conditioned causal Transformer over window `W`."""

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

        self.in_proj = nn.Linear(n_channels * 2, d_model)
        self.pe = SinusoidalPE(d_model, max_len=max(128, window_size + 8))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)

        dec_layer1 = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        dec_layer2 = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.dec1 = nn.TransformerDecoder(dec_layer1, num_layers=1)
        self.dec2 = nn.TransformerDecoder(dec_layer2, num_layers=1)

        self.bos_mem = nn.Parameter(torch.zeros(1, 1, d_model))
        self.tgt_query = nn.Parameter(torch.randn(1, window_size, d_model) * 0.02)
        self.head1 = nn.Linear(d_model, n_channels)
        self.head2 = nn.Linear(d_model, n_channels)

    def _strict_past_mem_mask(self, l: int, device: torch.device) -> torch.Tensor:
        # Query t in [0..l-1] attends to memory [BOS, 0..t-1] (length l+1): allow col <= row
        mask = torch.triu(torch.ones(l, l + 1, device=device), diagonal=1)
        return mask.masked_fill(mask == 1, float("-inf"))

    def _causal_tgt_mask(self, l: int, device: torch.device) -> torch.Tensor:
        mask = torch.triu(torch.ones(l, l, device=device), diagonal=1)
        return mask.masked_fill(mask == 1, float("-inf"))

    def forward_phases(self, windows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # windows: (B, L, C)
        b, l, _ = windows.shape
        device = windows.device
        tgt_mask = self._causal_tgt_mask(l, device)
        mem_mask = self._strict_past_mem_mask(l, device)
        bos = self.bos_mem.expand(b, 1, self.d_model)
        tgt = self.tgt_query[:, :l, :].expand(b, l, self.d_model)

        # Phase 1: zero focus
        z1 = self.pe(self.in_proj(torch.cat([windows, torch.zeros_like(windows)], dim=-1)))
        mem1 = torch.cat([bos, self.encoder(z1, mask=tgt_mask)], dim=1)
        o1 = self.head1(self.dec1(tgt, mem1, tgt_mask=tgt_mask, memory_mask=mem_mask))

        # Phase 2: self-conditioned focus score F = (O1 - W)^2
        focus = (o1 - windows) ** 2
        z2 = self.pe(self.in_proj(torch.cat([windows, focus], dim=-1)))
        mem2 = torch.cat([bos, self.encoder(z2, mask=tgt_mask)], dim=1)
        o2 = self.head2(self.dec2(tgt, mem2, tgt_mask=tgt_mask, memory_mask=mem_mask))
        return o1, o2

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        o1, o2 = self.forward_phases(windows)
        return 0.5 * (o1[:, -1, :] + o2[:, -1, :])


class TranADBaseline(BaseStreamingBaseline):
    name = "TranAD"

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
        super().__init__(n_channels=n_channels, window_size=window_size, seed=seed, device=device, train_stride=train_stride)
        set_seed(seed)
        self.net = TranADNet(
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
    ) -> "TranADBaseline":
        t0 = time.perf_counter()
        set_seed(self.seed)
        ds = CausalWindowDataset(x_train, window_size=self.window_size, stride=self.train_stride)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))

        self.net.train()
        for ep in range(1, self.epochs + 1):
            w_adv = 1.0 / float(ep)
            for win in loader:
                win = win.to(self.device)
                o1, o2 = self.net.forward_phases(win)
                l1 = F.mse_loss(o1, win)
                l2 = F.mse_loss(o2, win)
                loss = w_adv * l1 + (1.0 - w_adv) * l2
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
            o1, o2 = self.net.forward_phases(win)
            rec = 0.5 * (o1[:, -1, :] + o2[:, -1, :])
            err = 0.5 * torch.abs(win[:, -1, :] - o1[:, -1, :]) + 0.5 * torch.abs(win[:, -1, :] - o2[:, -1, :])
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
