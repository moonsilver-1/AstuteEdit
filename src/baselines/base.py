"""Shared base class, causal sliding-window dataset, and batched inference for baselines."""

from __future__ import annotations

import abc
import math
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CausalWindowDataset(Dataset):
    """Memory-efficient sliding window dataset over a 2D stream `(N, C)`.

    Each item `i` returns `window = x[i : i + window_size]` of shape `(window_size, C)`.
    """

    def __init__(self, x: np.ndarray, window_size: int = 32, stride: int = 1) -> None:
        self.x = torch.as_tensor(np.asarray(x, dtype=np.float32))
        self.window_size = int(window_size)
        self.stride = max(1, int(stride))
        n = self.x.shape[0]
        if n < self.window_size:
            pad = self.x[:1].repeat(self.window_size - n, 1)
            self.x = torch.cat([pad, self.x], dim=0)
            n = self.x.shape[0]
        self.indices = np.arange(0, n - self.window_size + 1, self.stride, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = int(self.indices[idx])
        return self.x[start : start + self.window_size]


def build_causal_padded_stream(x: np.ndarray, window_size: int) -> torch.Tensor:
    """Left-pad stream by `window_size - 1` copies of `x[0]` so every step `t` has window `[t-L+1..t]`."""
    arr = torch.as_tensor(np.asarray(x, dtype=np.float32))
    if window_size <= 1:
        return arr
    pad = arr[:1].repeat(window_size - 1, 1)
    return torch.cat([pad, arr], dim=0)


@torch.no_grad()
def causal_stream_predict(
    step_fn,
    x: np.ndarray,
    window_size: int,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run strictly causal step-by-step batched inference over `(N, C)` stream.

    `step_fn(windows)` takes `(B, L, C)` tensor on `device` and returns:
      `(scores_b, ch_scores_b, recon_b)` with shapes `(B,)`, `(B, C)`, `(B, C)`.
    """
    n, c = x.shape
    padded = build_causal_padded_stream(x, window_size)  # (N + L - 1, C)
    # unfold(dim=0, size=L, step=1) -> (N, C, L) -> permute -> (N, L, C)
    all_scores = np.empty(n, dtype=np.float64)
    all_ch = np.empty((n, c), dtype=np.float64)
    all_rec = np.empty((n, c), dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        chunk = padded[start : end + window_size - 1].to(device)
        windows = chunk.unfold(0, window_size, 1).permute(0, 2, 1).contiguous()
        sc, ch, rec = step_fn(windows)
        all_scores[start:end] = sc.detach().cpu().numpy()
        all_ch[start:end] = ch.detach().cpu().numpy()
        all_rec[start:end] = rec.detach().cpu().numpy()

    return all_scores, all_ch, all_rec


class BaseStreamingBaseline(abc.ABC):
    """Unified interface for strictly causal streaming baselines."""

    name: str = "base"

    def __init__(self, n_channels: int, window_size: int = 32, seed: int = 42, device: Optional[str] = None, train_stride: int = 1) -> None:
        self.n_channels = int(n_channels)
        self.window_size = int(window_size)
        self.seed = int(seed)
        self.train_stride = max(1, int(train_stride))
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.train_time_s: float = 0.0
        self.ch_med_: Optional[np.ndarray] = None
        self.ch_iqr_: Optional[np.ndarray] = None

    @abc.abstractmethod
    def fit(
        self,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "BaseStreamingBaseline":
        raise NotImplementedError

    @abc.abstractmethod
    def predict(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Return dict with keys `scores` (N,), `channel_scores` (N, C), `recon` (N, C)."""
        raise NotImplementedError

    def _calibrate_channel_stats(
        self,
        err_fn,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> None:
        """Fit channel median/IQR on clean validation steps (or clean train fallback)."""
        if x_val is not None:
            raw_val = err_fn(x_val)
            if y_val is not None:
                clean_mask = np.asarray(y_val).reshape(-1) == 0
                if np.any(clean_mask):
                    self._fit_channel_error_stats(raw_val[clean_mask])
                    return
            else:
                self._fit_channel_error_stats(raw_val)
                return
        raw_tr = err_fn(x_train)
        self._fit_channel_error_stats(raw_tr)

    def _fit_channel_error_stats(self, err_val: np.ndarray) -> None:
        """Fit per-channel median & IQR strictly on validation/clean residuals (GDN normalization)."""
        med = np.median(err_val, axis=0)
        q75 = np.percentile(err_val, 75, axis=0)
        q25 = np.percentile(err_val, 25, axis=0)
        iqr = np.maximum(q75 - q25, 1e-3)
        self.ch_med_ = med
        self.ch_iqr_ = iqr

    def _normalize_channel_errors(self, err: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.ch_med_ is not None and self.ch_iqr_ is not None:
            norm_ch = np.maximum(0.0, (err - self.ch_med_) / self.ch_iqr_)
        else:
            norm_ch = err
        # Combine max-channel spike and mean-channel energy for robust multivariate detection
        score = 0.5 * np.max(norm_ch, axis=1) + 0.5 * np.mean(norm_ch, axis=1)
        return score, norm_ch

    def sanitize(
        self,
        x: np.ndarray,
        threshold: float,
        pred: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Selectively sanitize only flagged timesteps (`score >= threshold`)."""
        if pred is None:
            pred = self.predict(x)
        x_arr = np.asarray(x, dtype=np.float64)
        mask = (pred["scores"] >= float(threshold)).astype(np.int64)
        x_san = x_arr.copy()
        if np.any(mask == 1):
            x_san[mask == 1] = pred["recon"][mask == 1]
        return x_san, mask, pred

    def get_torch_module(self) -> Optional[nn.Module]:
        return None

    def get_sample_input(self) -> Optional[torch.Tensor]:
        return torch.randn(1, self.window_size, self.n_channels)
