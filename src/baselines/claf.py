"""Strictly causal CLAF (Chebyshev Low-Pass Attention Filter, IEEE IoT-J 2026) baseline.

Implements Chebyshev Low-Pass Attention Filtering for MTSAD following:
  P. Sun, D. Sun, X. Liu, and L. Han, "Chebyshev Low-Pass Attention Filter for
  Multivariate Time Series Anomaly Detection," IEEE Internet Things J.,
  vol. 13, no. 15, pp. 33526-33537, Aug. 2026.

Key mechanisms:
  1. Causal multi-head self-attention forms a normalized temporal transition
     operator A_t over [t-L+1..t].
  2. K-order Chebyshev polynomial expansion T_k(L_tilde) of the rescaled
     Laplacian L_tilde = I - 2*A_t (or -A_t centered in [-1, 1]) acts as a
     learnable low-pass spectral filter suppressing high-frequency anomalies
     and noise before reconstructing x_t.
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


class ChebyshevLowPassAttentionLayer(nn.Module):
    """Causal attention operator wrapped with K-order Chebyshev low-pass spectral filter."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int,
        cheb_k: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.cheb_k = int(cheb_k)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        # Learnable Chebyshev coefficients initialized with decaying low-pass profile
        init_theta = torch.tensor([0.6 / (1.5 ** k) for k in range(self.cheb_k + 1)], dtype=torch.float32)
        self.cheb_theta = nn.Parameter(init_theta.view(1, 1, self.cheb_k + 1).repeat(1, n_heads, 1))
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
        self.register_buffer("causal_mask", torch.tril(torch.ones(window_size, window_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        q = self.q_proj(x).view(b, l, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(b, l, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(b, l, self.n_heads, self.d_head).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        m = self.causal_mask[:l, :l].unsqueeze(0).unsqueeze(0)
        logits = logits.masked_fill(m == 0, -1e9)
        attn = self.drop(F.softmax(logits, dim=-1))  # Row-stochastic causal adjacency (B, H, L, L)

        # Rescaled operator L_tilde = I - 2 * A in [-1, 1] for stable Chebyshev recurrence
        eye = torch.eye(l, device=x.device, dtype=x.dtype).view(1, 1, l, l)
        l_tilde = eye - 2.0 * attn

        # T_0(L)V = V, T_1(L)V = L_tilde V, T_k(L)V = 2 L_tilde T_{k-1} - T_{k-2}
        theta = F.softmax(self.cheb_theta, dim=-1)  # normalized low-pass filter weights (1, H, K+1)
        t_prev2 = v
        out = theta[:, :, 0].unsqueeze(-1).unsqueeze(-1) * t_prev2
        if self.cheb_k >= 1:
            t_prev1 = torch.matmul(l_tilde, v)
            # Low-pass sign: attenuate high-frequency odd/Laplacian components
            out = out - theta[:, :, 1].unsqueeze(-1).unsqueeze(-1) * t_prev1
            for k_idx in range(2, self.cheb_k + 1):
                t_curr = 2.0 * torch.matmul(l_tilde, t_prev1) - t_prev2
                sign = -1.0 if (k_idx % 2 == 1) else 1.0
                out = out + sign * theta[:, :, k_idx].unsqueeze(-1).unsqueeze(-1) * t_curr
                t_prev2, t_prev1 = t_prev1, t_curr

        out = out.transpose(1, 2).contiguous().view(b, l, d)
        h = self.norm1(x + self.out_proj(out))
        return self.norm2(h + self.ffn(h))


class CLAFNet(nn.Module):
    """Two-layer Chebyshev Low-Pass Attention Filter for causal MTSAD & reconstruction."""

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 64,
        n_heads: int = 4,
        cheb_k: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.window_size = window_size
        self.in_proj = nn.Linear(n_channels, d_model)
        self.pos = nn.Parameter(torch.randn(1, window_size, d_model) * 0.02)
        self.layer1 = ChebyshevLowPassAttentionLayer(d_model, n_heads, window_size, cheb_k=cheb_k, dropout=dropout)
        self.layer2 = ChebyshevLowPassAttentionLayer(d_model, n_heads, window_size, cheb_k=cheb_k, dropout=dropout)
        self.head = nn.Linear(d_model, n_channels)

    def forward_seq(self, windows: torch.Tensor) -> torch.Tensor:
        b, l, _ = windows.shape
        h = self.in_proj(windows) + self.pos[:, :l, :]
        h = self.layer1(h)
        h = self.layer2(h)
        return self.head(h)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        # Causal reconstruction at t = L-1 using strictly past+current low-pass filtered context
        rec_seq = self.forward_seq(windows)
        return rec_seq[:, -1, :]


class CLAFBaseline(BaseStreamingBaseline):
    name = "CLAF"

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 64,
        n_heads: int = 4,
        cheb_k: int = 4,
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
        self.net = CLAFNet(
            n_channels=n_channels,
            window_size=window_size,
            d_model=d_model,
            n_heads=n_heads,
            cheb_k=cheb_k,
        ).to(self.device)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)

    def fit(
        self,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "CLAFBaseline":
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
                # Denoising reconstruction: add small high-freq noise so Chebyshev filter learns low-pass restoration
                noise = torch.randn_like(win) * 0.05
                rec = self.net.forward_seq(win + noise)
                loss = F.mse_loss(rec, win)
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
