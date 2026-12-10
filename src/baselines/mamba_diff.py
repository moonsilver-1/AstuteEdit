"""Strictly causal Spatiotemporal Causal Mamba-Diffusion (IEEE IoT-J 2025) baseline.

Implements conditional Mamba-Diffusion imputation/sanitization following:
  X. Tian, L. Zhao, J. Xiong, X. Hao, and Y. Jiang, "IoT Data Imputation
  Accuracy Enhancement: A Spatiotemporal Causal Mamba-Diffusion Imputation
  Model," IEEE Internet Things J., vol. 12, no. 19, pp. 39925-39938, Oct. 2025.

Architecture:
  1. Spatiotemporal causal encoder: cross-sensor linear/MLP spatial mixer
     followed by 2 stacked CausalSelectiveSSM (Mamba) layers over causal past
     x_{t-L+1:t-1}.
  2. Conditional denoising diffusion model (DDPM training, deterministic 8-step
     DDIM reverse sampling at inference for strict causality and reproducibility).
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
from src.models.causal_ssm import CausalSelectiveSSM


class SinusoidalStepEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class MambaDiffNet(nn.Module):
    """Spatiotemporal Causal Mamba encoder + conditional DDIM denoiser for x_t."""

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 64,
        n_diff_steps: int = 20,
        ddim_steps: int = 6,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.window_size = window_size
        self.d_model = d_model
        self.n_diff_steps = int(n_diff_steps)
        self.ddim_steps = int(ddim_steps)

        # Spatial-temporal causal Mamba encoder over past (L-1) ticks
        self.spatial_in = nn.Sequential(
            nn.Linear(n_channels, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.ssm1 = CausalSelectiveSSM(d_model=d_model, d_conv=4, expand=2)
        self.ssm2 = CausalSelectiveSSM(d_model=d_model, d_conv=4, expand=2)
        self.cond_norm = nn.LayerNorm(d_model)
        self.prior_head = nn.Linear(d_model, n_channels)

        # Conditional denoising network eps_theta(x_noisy, k, cond)
        self.t_emb = SinusoidalStepEmbedding(d_model)
        self.t_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.x_in = nn.Linear(n_channels, d_model)
        self.denoise_blk1 = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.denoise_norm = nn.LayerNorm(d_model)
        self.denoise_out = nn.Linear(d_model, n_channels)

        # Cosine diffusion schedule
        steps = torch.arange(n_diff_steps + 1, dtype=torch.float32) / n_diff_steps
        alpha_bar = torch.cos(((steps + 0.008) / 1.008) * math.pi * 0.5) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = (1.0 - (alpha_bar[1:] / alpha_bar[:-1])).clamp(min=1e-4, max=0.5)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        self.register_buffer("alphas_cumprod", abar)

    def encode_context(self, windows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Strictly causal past [t-L+1 .. t-1]
        past = windows[:, :-1, :]
        h = self.spatial_in(past)
        h = self.ssm1(h)
        h = self.ssm2(h)
        cond = self.cond_norm(h[:, -1, :])  # (B, D)
        prior = self.prior_head(cond)       # (B, C)
        return cond, prior

    def predict_eps(self, x_noisy: torch.Tensor, k: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        tk = self.t_mlp(self.t_emb(k))
        hx = self.x_in(x_noisy) + tk
        h = self.denoise_norm(hx + self.denoise_blk1(torch.cat([hx, cond], dim=-1)))
        return self.denoise_out(h)

    def training_loss(self, windows: torch.Tensor) -> torch.Tensor:
        target = windows[:, -1, :]
        cond, prior = self.encode_context(windows)
        # Conditional x0-prediction diffusion refining the causal Mamba forecast
        res_target = target - prior.detach()
        b = target.size(0)
        k = torch.randint(0, self.n_diff_steps, (b,), device=windows.device)
        abar_k = self.alphas_cumprod[k].unsqueeze(-1)
        eps = torch.randn_like(res_target)
        x_noisy = torch.sqrt(abar_k) * res_target + torch.sqrt(1.0 - abar_k) * eps
        x0_hat = self.predict_eps(x_noisy, k, cond)
        loss_diff = F.mse_loss(x0_hat, res_target)
        loss_prior = F.mse_loss(prior, target)
        return loss_prior + 0.5 * loss_diff

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        # Deterministic DDIM refinement from zero-mean prior (strictly causal & reproducible)
        cond, prior = self.encode_context(windows)
        b = windows.size(0)
        x_t = torch.zeros_like(prior)
        step_grid = torch.linspace(self.n_diff_steps - 1, 0, self.ddim_steps, device=windows.device).long()
        for i in range(self.ddim_steps):
            k_val = int(step_grid[i].item())
            k = torch.full((b,), k_val, device=windows.device, dtype=torch.long)
            abar_t = self.alphas_cumprod[k_val]
            x0_hat = self.predict_eps(x_t, k, cond).clamp(-10.0, 10.0)
            if i == self.ddim_steps - 1:
                x_t = x0_hat
            else:
                k_prev = int(step_grid[i + 1].item())
                abar_prev = self.alphas_cumprod[k_prev]
                eps_implied = (x_t - torch.sqrt(abar_t) * x0_hat) / torch.sqrt(1.0 - abar_t).clamp(min=1e-4)
                x_t = torch.sqrt(abar_prev) * x0_hat + torch.sqrt(1.0 - abar_prev) * eps_implied
        return prior + x_t


class MambaDiffBaseline(BaseStreamingBaseline):
    name = "MambaDiff"

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        d_model: int = 64,
        n_diff_steps: int = 20,
        ddim_steps: int = 6,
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
        self.net = MambaDiffNet(
            n_channels=n_channels,
            window_size=window_size,
            d_model=d_model,
            n_diff_steps=n_diff_steps,
            ddim_steps=ddim_steps,
        ).to(self.device)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)

    def fit(
        self,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "MambaDiffBaseline":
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
                loss = self.net.training_loss(win)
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
