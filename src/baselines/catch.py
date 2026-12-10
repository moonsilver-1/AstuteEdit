"""Strictly causal CATCH (ICLR 2025) streaming baseline.

Implements Channel-Aware Multivariate Time Series Anomaly Detection via
Frequency Patching following:
  X. Wu, X. Qiu, Z. Li, Y. Wang, J. Hu, C. Guo, H. Xiong, and B. Yang,
  "CATCH: Channel-Aware Multivariate Time Series Anomaly Detection via
  Frequency Patching," Proc. Int. Conf. Learn. Represent. (ICLR), 2025.

Key mechanisms adapted for strictly causal online windows [t-L+1..t]:
  1. Real FFT spectrum patching into localized frequency bands.
  2. Channel Fusion Module (CFM): patch-wise dynamic channel mask generator
     + channel-masked attention across variables per frequency patch.
  3. Dual time- and frequency-domain reconstruction objective & scoring.
"""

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


class FrequencyChannelFusionBlock(nn.Module):
    """Patch-wise Channel Fusion Module (dynamic channel mask + masked attention)."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Patch-wise dynamic channel affinity mask generator
        self.mask_q = nn.Linear(d_model, d_model // 2)
        self.mask_k = nn.Linear(d_model, d_model // 2)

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

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B*P, C, D)
        bp, c, d = x.shape
        mq = self.mask_q(x)
        mk = self.mask_k(x)
        mask_logits = torch.matmul(mq, mk.transpose(-2, -1)) / math.sqrt(max(1, d // 2))
        chan_mask = torch.sigmoid(mask_logits)  # (BP, C, C) soft channel-relevance mask

        q = self.q_proj(x).view(bp, c, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bp, c, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bp, c, self.n_heads, self.d_head).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        # Apply patch-wise channel mask to suppress irrelevant channels
        logits = logits + torch.log(chan_mask.clamp(min=1e-4)).unsqueeze(1)
        attn = self.drop(F.softmax(logits, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bp, c, d)
        h = self.norm1(x + self.out_proj(out))
        return self.norm2(h + self.ffn(h)), chan_mask


class CATCHNet(nn.Module):
    """Frequency-patching channel-aware dual-domain reconstructor."""

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 48,
        n_heads: int = 4,
        patch_len: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.window_size = window_size
        self.n_freq = window_size // 2 + 1
        self.patch_len = min(patch_len, self.n_freq)
        self.n_patches = math.ceil(self.n_freq / self.patch_len)
        self.pad_freq = self.n_patches * self.patch_len - self.n_freq

        # Real + Imag concatenated per frequency patch
        self.patch_in = nn.Linear(self.patch_len * 2, d_model)
        self.patch_pos = nn.Parameter(torch.randn(1, self.n_patches, 1, d_model) * 0.02)
        self.cfm1 = FrequencyChannelFusionBlock(d_model, n_heads=n_heads, dropout=dropout)
        self.cfm2 = FrequencyChannelFusionBlock(d_model, n_heads=n_heads, dropout=dropout)
        self.patch_out = nn.Linear(d_model, self.patch_len * 2)

        # Lightweight temporal linear projection to sharpen causal endpoint reconstruction
        self.temp_head = nn.Linear(window_size, window_size)

    def forward_dual(self, windows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # windows: (B, L, C) already globally scaled by the causal train-fitted scaler
        b, l, c = windows.shape

        # Real FFT along time axis -> (B, F, C)
        spec = torch.fft.rfft(windows, dim=1)
        spec_ri = torch.stack([spec.real, spec.imag], dim=-1)  # (B, F, C, 2)
        if self.pad_freq > 0:
            spec_ri = F.pad(spec_ri, (0, 0, 0, 0, 0, self.pad_freq))

        # Patchify frequency axis -> (B, P, C, patch_len*2)
        patches = (
            spec_ri.view(b, self.n_patches, self.patch_len, c, 2)
            .permute(0, 1, 3, 2, 4)
            .reshape(b, self.n_patches, c, self.patch_len * 2)
        )
        h = self.patch_in(patches) + self.patch_pos  # (B, P, C, D)
        h_flat = h.reshape(b * self.n_patches, c, -1)
        h_flat, m1 = self.cfm1(h_flat)
        h_flat, m2 = self.cfm2(h_flat)
        rec_patches = self.patch_out(h_flat).view(b, self.n_patches, c, self.patch_len, 2)
        rec_ri = rec_patches.permute(0, 1, 3, 2, 4).reshape(b, self.n_patches * self.patch_len, c, 2)
        rec_ri = rec_ri[:, : self.n_freq, :, :]

        rec_spec = torch.complex(rec_ri[..., 0], rec_ri[..., 1])
        rec_time = torch.fft.irfft(rec_spec, n=l, dim=1)
        rec_time = rec_time + 0.25 * self.temp_head(rec_time.transpose(1, 2)).transpose(1, 2)

        # Frequency-domain amplitude error per channel (B, C)
        freq_err = torch.mean(torch.abs(spec - rec_spec), dim=1)
        mask_reg = 0.5 * (m1.mean() + m2.mean())
        return rec_time, freq_err, mask_reg

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        rec_time, _, _ = self.forward_dual(windows)
        return rec_time[:, -1, :]


class CATCHBaseline(BaseStreamingBaseline):
    name = "CATCH"

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 48,
        n_heads: int = 4,
        patch_len: int = 4,
        freq_weight: float = 0.3,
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
        self.net = CATCHNet(
            n_channels=n_channels,
            window_size=window_size,
            d_model=d_model,
            n_heads=n_heads,
            patch_len=patch_len,
        ).to(self.device)
        self.freq_weight = float(freq_weight)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)

    def fit(
        self,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "CATCHBaseline":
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
                # Mask 15% of channels at the final step during training to prevent identity pass-through
                obs = torch.ones_like(win)
                drop_ch = (torch.rand(win.size(0), 1, win.size(2), device=win.device) < 0.15).float()
                obs[:, -1:, :] = 1.0 - drop_ch
                rec_time, freq_err, mask_reg = self.net.forward_dual(win * obs)
                loss_time = F.mse_loss(rec_time, win)
                loss_freq = freq_err.mean()
                loss = loss_time + self.freq_weight * loss_freq + 0.01 * mask_reg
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
            rec_time, freq_err, _ = self.net.forward_dual(win)
            rec = rec_time[:, -1, :]
            time_err = torch.abs(win[:, -1, :] - rec)
            err = time_err + self.freq_weight * freq_err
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
