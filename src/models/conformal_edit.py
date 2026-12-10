"""Adaptive KEEP/EDIT threshold with scale, damping and calibrated clipping."""

from __future__ import annotations

from collections import deque
from typing import Deque, Tuple

import numpy as np
import torch


class ConformalKeepEditGate:
    """Causal Online Conformal Risk Control gate for KEEP/EDIT sanitization."""

    def __init__(
        self,
        alpha: float = 0.05,
        eta: float = 0.08,
        gamma_forget: float = 0.995,
        cal_window: int = 512,
    ) -> None:
        self.alpha = float(alpha)
        self.eta = float(eta)
        self.gamma_forget = float(gamma_forget)
        self.cal_window = int(cal_window)

        self.lambda_t: float = 1.0
        self.lambda_init: float = 1.0
        self.lambda_min: float = 0.1
        self.lambda_max: float = 100.0
        self.cal_buffer: Deque[float] = deque(maxlen=cal_window)
        self.consec_edits: int = 0

    def calibrate(self, val_scores: np.ndarray) -> float:
        """Initializes lambda_t strictly on clean validation/calibration scores."""
        self.consec_edits = 0
        scores = np.asarray(val_scores, dtype=np.float64).ravel()
        scores = scores[np.isfinite(scores)]
        self.cal_buffer.clear()
        if scores.size == 0:
            self.lambda_t = 1.0
            self.lambda_init = 1.0
            self.lambda_min, self.lambda_max = 0.1, 100.0
            return self.lambda_t

        n = scores.size
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.lambda_t = float(np.quantile(scores, q_level))
        self.lambda_init = max(self.lambda_t, 0.25)
        self.lambda_min = max(1e-3, float(np.quantile(scores, 0.25)) * 0.5)
        self.lambda_max = max(self.lambda_min, self.lambda_t * 20.0, float(np.max(scores)) * 4.0)

        for s in scores[-self.cal_window :]:
            self.cal_buffer.append(float(s))
        return self.lambda_t

    def online_p_value(self, score: float) -> float:
        if not self.cal_buffer:
            return 0.5
        buf = np.asarray(self.cal_buffer, dtype=np.float64)
        exponents = np.arange(buf.size - 1, -1, -1, dtype=np.float64)
        weights = self.gamma_forget ** exponents
        num = 1.0 + float(np.sum(weights * (buf >= score)))
        den = 1.0 + float(np.sum(weights))
        return float(num / den)

    def step(
        self,
        score_t: float,
        phys_clean_proxy: bool = True,
        update_crc: bool = True,
    ) -> Tuple[int, float, float]:
        """Makes causal KEEP (0) vs EDIT (1) decision and applies Online CRC."""
        lambda_used = self.lambda_t
        p_val = self.online_p_value(score_t)
        gate = 1 if score_t > lambda_used else 0
        self.consec_edits = (self.consec_edits + 1) if gate == 1 else 0

        if update_crc:
            ell_t = float(gate)
            base_scale = self.lambda_init
            step_delta = self.eta * (ell_t - self.alpha) * base_scale
            # Hold threshold nearly steady during confirmed physical-invariant attack streaks
            # so long-duration cyber attacks (e.g., 60-200 steps) remain sanitized end-to-end,
            # while full ACI adaptation handles gradual/regime shifts.
            severe_atk = (
                (gate == 1)
                and (not phys_clean_proxy)
                and (score_t > 1.8 * base_scale)
                and (self.consec_edits <= 200)
            )
            eff_delta = (0.05 * step_delta) if severe_atk else step_delta
            self.lambda_t = float(
                np.clip(self.lambda_t + eff_delta, self.lambda_min, self.lambda_max)
            )
            if gate == 0 and phys_clean_proxy:
                self.cal_buffer.append(float(score_t))

        return gate, p_val, lambda_used

    def batch_gate_tensor(self, scores: torch.Tensor) -> torch.Tensor:
        return (scores > self.lambda_t).to(scores.dtype)
