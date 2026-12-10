"""Strong statistical floor: Causal Robust-Z + Subspace PCA (NeurIPS 2024 TSB-AD)."""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np

from src.baselines.base import BaseStreamingBaseline


class RobustZSubPCA(BaseStreamingBaseline):
    """Causal Robust-Z (level + first-difference) fused with PCA residual subspace (SPE).

    Fast, closed-form, zero deep parameters — acts as the mandatory statistical floor
    recommended by NeurIPS 2024 TSB-AD.
    """

    name = "RobustZ_SubPCA"

    def __init__(
        self,
        n_channels: int,
        window_size: int = 32,
        pca_var: float = 0.95,
        seed: int = 42,
        device: Optional[str] = None,
        train_stride: int = 1,
    ) -> None:
        super().__init__(n_channels=n_channels, window_size=window_size, seed=seed, device=device, train_stride=train_stride)
        self.pca_var = float(pca_var)
        self.med_: Optional[np.ndarray] = None
        self.mad_: Optional[np.ndarray] = None
        self.dmed_: Optional[np.ndarray] = None
        self.dmad_: Optional[np.ndarray] = None
        self.pca_mean_: Optional[np.ndarray] = None
        self.major_basis_: Optional[np.ndarray] = None  # (C, K)
        self.minor_basis_: Optional[np.ndarray] = None  # (C, C - K)
        self.stat_med_: Optional[np.ndarray] = None
        self.stat_iqr_: Optional[np.ndarray] = None

    def fit(
        self,
        x_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "RobustZSubPCA":
        t0 = time.perf_counter()
        x = np.asarray(x_train, dtype=np.float64)
        self.med_ = np.median(x, axis=0)
        self.mad_ = np.maximum(1.4826 * np.median(np.abs(x - self.med_), axis=0), 1e-3)

        dx = np.vstack([np.zeros((1, self.n_channels), dtype=np.float64), np.diff(x, axis=0)])
        self.dmed_ = np.median(dx, axis=0)
        self.dmad_ = np.maximum(1.4826 * np.median(np.abs(dx - self.dmed_), axis=0), 1e-3)

        if self.n_channels >= 2:
            from sklearn.decomposition import PCA

            pca = PCA(n_components=self.n_channels, random_state=self.seed)
            pca.fit(x)
            cum = np.cumsum(pca.explained_variance_ratio_)
            k_major = int(np.searchsorted(cum, self.pca_var) + 1)
            k_major = min(max(1, k_major), self.n_channels - 1)
            self.pca_mean_ = pca.mean_.copy()
            self.major_basis_ = pca.components_[:k_major].T.copy()
            self.minor_basis_ = pca.components_[k_major:].T.copy()
        else:
            self.pca_mean_ = np.array([float(x.mean())], dtype=np.float64)
            self.major_basis_ = np.zeros((1, 0), dtype=np.float64)
            self.minor_basis_ = np.ones((1, 1), dtype=np.float64)

        self._calibrate_channel_stats(lambda arr: self._raw_components(arr)[0], x_train, x_val, y_val)
        self.train_time_s = time.perf_counter() - t0
        return self

    def _raw_components(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(x, dtype=np.float64)
        z_lvl = np.abs(arr - self.med_) / self.mad_
        dx = np.vstack([np.zeros((1, self.n_channels), dtype=np.float64), np.diff(arr, axis=0)])
        z_diff = np.abs(dx - self.dmed_) / self.dmad_

        if self.n_channels >= 2 and self.major_basis_ is not None and self.pca_mean_ is not None:
            centered = arr - self.pca_mean_
            proj = centered @ self.major_basis_
            recon = self.pca_mean_ + proj @ self.major_basis_.T
            spe_ch = np.abs(arr - recon)
        else:
            recon = np.broadcast_to(self.med_, arr.shape).copy()
            spe_ch = np.abs(arr - recon)

        ch_err = 0.4 * z_lvl + 0.3 * z_diff + 0.3 * spe_ch
        return ch_err, recon

    def predict(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        ch_err, recon = self._raw_components(x)
        scores, ch_scores = self._normalize_channel_errors(ch_err)
        return {
            "scores": scores,
            "channel_scores": ch_scores,
            "recon": recon,
        }
