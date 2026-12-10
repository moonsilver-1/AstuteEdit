"""Modified Auto-Associative Kernel Regression (Mod-AAKR) streaming baseline.

Implements robust historical kernel signal reconstruction following:
  P. Baraldi, F. Di Maio, P. Turati, and E. Zio, "Robust signal reconstruction
  for condition monitoring of industrial components via a modified Auto
  Associative Kernel Regression method," Mech. Syst. Signal Process., 2015.

Strictly causal (O(1) in lookback L): reconstructs x_t from a clean historical
memory matrix using Huber-trimmed channel distances so isolated sensor attacks
do not collapse kernel similarity weights.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from src.baselines.base import BaseStreamingBaseline, set_seed


class ModAAKRNet(nn.Module):
    """Differentiable/exportable Torch module for Modified AAKR inference."""

    def __init__(self, memory: torch.Tensor, bandwidth: float, huber_delta: float = 1.5) -> None:
        super().__init__()
        self.register_buffer("memory", memory.float())  # (M, C)
        self.bandwidth = float(max(bandwidth, 1e-3))
        self.huber_delta = float(huber_delta)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        # windows: (B, L, C) or (B, C); strictly uses only current reading x_t
        x = windows[:, -1, :] if windows.dim() == 3 else windows  # (B, C)
        # Pairwise channel residuals: (B, M, C)
        diff = torch.abs(x.unsqueeze(1) - self.memory.unsqueeze(0))
        # Baraldi modified robust distance: Huber loss caps single-channel attack pull
        d = self.huber_delta
        huber = torch.where(diff <= d, 0.5 * (diff ** 2), d * (diff - 0.5 * d))
        dist = torch.sqrt(huber.mean(dim=-1) + 1e-8)  # (B, M)
        logits = -0.5 * ((dist / self.bandwidth) ** 2)
        weights = torch.softmax(logits, dim=-1)  # (B, M)
        recon = torch.matmul(weights, self.memory)  # (B, C)
        return recon


class ModAAKRBaseline(BaseStreamingBaseline):
    name = "ModAAKR"

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        memory_size: int = 512,
        huber_delta: float = 1.5,
        bandwidth_scale: float = 1.0,
        epochs: int = 1,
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
        self.memory_size = int(memory_size)
        self.huber_delta = float(huber_delta)
        self.bandwidth_scale = float(bandwidth_scale)
        self.net: Optional[ModAAKRNet] = None

    def fit(
        self,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "ModAAKRBaseline":
        t0 = time.perf_counter()
        set_seed(self.seed)
        arr = np.asarray(x_train, dtype=np.float32)
        n = arr.shape[0]
        m = min(self.memory_size, n)
        # Deterministic stratified sampling across operating chronology + small seed jitter
        rng = np.random.default_rng(self.seed)
        if m == n:
            idx = np.arange(n)
        else:
            edges = np.linspace(0, n, m + 1, dtype=np.int64)
            idx = np.array(
                [int(rng.integers(edges[i], max(edges[i] + 1, edges[i + 1]))) for i in range(m)],
                dtype=np.int64,
            )
        mem = torch.as_tensor(arr[idx], dtype=torch.float32, device=self.device)

        # Calibrate Gaussian kernel bandwidth from median robust nearest-neighbor distance
        with torch.no_grad():
            sub = mem[: min(256, m)]
            diff = torch.abs(sub.unsqueeze(1) - mem.unsqueeze(0))
            d = self.huber_delta
            huber = torch.where(diff <= d, 0.5 * (diff ** 2), d * (diff - 0.5 * d))
            dist = torch.sqrt(huber.mean(dim=-1) + 1e-8)
            # Use 10th-percentile pairwise distance as natural kernel bandwidth
            bw = float(torch.quantile(dist, 0.10).item()) * self.bandwidth_scale
            bw = max(bw, 0.15)

        self.net = ModAAKRNet(memory=mem, bandwidth=bw, huber_delta=self.huber_delta).to(self.device)
        self._calibrate_channel_stats(lambda a: self._raw_predict(a)["raw_err"], x_train, x_val, y_val)
        self.train_time_s = time.perf_counter() - t0
        return self

    def _raw_predict(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        assert self.net is not None
        self.net.eval()
        arr = np.asarray(x, dtype=np.float32)
        n, c = arr.shape
        rec_out = np.empty((n, c), dtype=np.float64)
        err_out = np.empty((n, c), dtype=np.float64)
        bs = 1024
        with torch.no_grad():
            for s in range(0, n, bs):
                e = min(n, s + bs)
                xb = torch.as_tensor(arr[s:e], device=self.device)
                rb = self.net(xb)
                rec_out[s:e] = rb.cpu().numpy()
                err_out[s:e] = torch.abs(xb - rb).cpu().numpy()
        return {"raw_err": err_out, "recon": rec_out}

    def predict(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        raw = self._raw_predict(x)
        scores, ch_scores = self._normalize_channel_errors(raw["raw_err"])
        return {"scores": scores, "channel_scores": ch_scores, "recon": raw["recon"]}

    def get_torch_module(self) -> Optional[nn.Module]:
        return self.net
