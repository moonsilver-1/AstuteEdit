"""NaiveOnlineTTA: causal ModernTCN + unguarded online TTA (tests Plasticity-Poisoning Paradox)."""

from __future__ import annotations

import copy
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baselines.base import build_causal_padded_stream, set_seed
from src.baselines.modern_tcn import ModernTCNBaseline


class NaiveOnlineTTABaseline(ModernTCNBaseline):
    """Causal ModernTCN augmented with unguarded online self-supervised test-time adaptation.

    At test time, each causal chunk `[s:e]` is first scored with the current online model
    (strictly causal), and then the model takes 1 gradient step on that chunk's raw stream
    with NO poison-proof / anchor gate. This directly tests the TTA Plasticity-Poisoning Paradox.
    """

    name = "NaiveOnlineTTA"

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
        tta_lr: float = 5e-4,
        tta_chunk: int = 32,
        seed: int = 42,
        device: Optional[str] = None,
        train_stride: int = 1,
    ) -> None:
        super().__init__(
            n_channels=n_channels,
            window_size=window_size,
            d_model=d_model,
            n_layers=n_layers,
            kernel_size=kernel_size,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            device=device,
            train_stride=train_stride,
        )
        self.tta_lr = float(tta_lr)
        self.tta_chunk = max(1, int(tta_chunk))
        self.base_state_: Optional[Dict[str, torch.Tensor]] = None

    def fit(
        self,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "NaiveOnlineTTABaseline":
        super().fit(x_train, x_val=x_val, y_val=y_val)
        self.base_state_ = copy.deepcopy(self.net.state_dict())
        return self

    def _raw_predict(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        if self.base_state_ is None:
            return super()._raw_predict(x)

        # Clone base model so each stream (val vs test) starts cleanly from the trained checkpoint
        set_seed(self.seed)
        online_net = copy.deepcopy(self.net).to(self.device)
        online_net.load_state_dict(self.base_state_)
        opt = torch.optim.Adam(online_net.parameters(), lr=self.tta_lr)

        n, c = x.shape
        padded = build_causal_padded_stream(x, self.window_size)
        all_err = np.empty((n, c), dtype=np.float64)
        all_rec = np.empty((n, c), dtype=np.float64)

        for start in range(0, n, self.tta_chunk):
            end = min(n, start + self.tta_chunk)
            chunk = padded[start : end + self.window_size - 1].to(self.device)
            windows = chunk.unfold(0, self.window_size, 1).permute(0, 2, 1).contiguous()
            target = windows[:, -1, :]

            # 1) Strictly causal score BEFORE adapting on this chunk
            online_net.eval()
            with torch.no_grad():
                pred = online_net(windows)
                err = torch.abs(target - pred)
                all_err[start:end] = err.cpu().numpy()
                all_rec[start:end] = pred.cpu().numpy()

            # 2) Unguarded online TTA update on the observed chunk
            online_net.train()
            pred_train = online_net(windows)
            loss = F.smooth_l1_loss(pred_train, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(online_net.parameters(), 1.0)
            opt.step()

        return {"raw_err": all_err, "recon": all_rec}
