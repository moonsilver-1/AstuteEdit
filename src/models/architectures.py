"""Three Ground-Up NLP-Inspired Candidate Architectures (v2) for IEEE IoT-J.

Fixes all v1 defects identified in the HAI-23.05 pilot audit:
  1. Zero-self-history cross-sensor physical stream (`x_phys` never uses channel c).
  2. Multi-horizon causal SSM (`h=1` + `h=8`) breaking 1-step persistence shortcuts.
  3. Clean validation per-channel median/IQR normalization per view + `0.5*max + 0.5*mean`
     aggregation (fair, identical to `src/baselines/base.py:141-157`).
  4. Channel-selective `KEEP`/`EDIT` sanitization replacing ONLY flagged channels
     with physical/arbitrated counterfactuals, minimizing Clean-Drift & maximizing PIRR.
  5. Active Astute-RAG uncertainty-normalized discrepancy |x - x_ret| / (sigma_ret + s0).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .astute_memory import AstuteEpisodicMemory
from .causal_ssm import DualViewCausalSSM
from .conformal_edit import ConformalKeepEditGate
from .electra_rtd import ElectraCPSModule


def make_causal_windows(
    x_seq: np.ndarray,
    window_len: int,
    file_boundaries: Optional[List[Tuple[int, int]]] = None,
) -> torch.Tensor:
    """Builds strictly causal sliding windows (T, L, C), resetting at file boundaries."""
    arr = np.asarray(x_seq, dtype=np.float32)
    t_len, n_ch = arr.shape
    if file_boundaries is None:
        bounds = [(0, t_len)]
    else:
        bounds = file_boundaries

    out_chunks = []
    for s, e in bounds:
        seg = arr[s:e]
        if window_len <= 1:
            out_chunks.append(seg[:, None, :])
            continue
        pad = np.repeat(seg[:1], window_len - 1, axis=0)
        padded = np.concatenate([pad, seg], axis=0)
        win = np.lib.stride_tricks.sliding_window_view(padded, window_shape=window_len, axis=0)
        out_chunks.append(np.transpose(win, (0, 2, 1)).copy())
    return torch.from_numpy(np.concatenate(out_chunks, axis=0))


def _sample_span_keep_mask(
    shape: Tuple[int, int, int],
    device: torch.device,
    mask_prob: float = 0.35,
    min_span: int = 6,
    max_span: int = 18,
) -> torch.Tensor:
    """Zero-sync vectorized sampling of contiguous masked spans (0=masked, 1=KEEP)."""
    bsz, seq_len, n_ch = shape
    active = np.random.rand(bsz) < mask_prob
    if not np.any(active):
        return torch.ones(shape, device=device)
    max_s = min(max_span, max(2, seq_len - 4))
    min_s = min(min_span, max_s)
    spans = np.random.randint(min_s, max_s + 1, size=bsz)
    starts = np.minimum(
        np.random.randint(0, max(1, seq_len - min_s + 1), size=bsz),
        np.maximum(0, seq_len - spans),
    )
    t_grid = np.arange(seq_len)[None, :]
    t_mask = (t_grid >= starts[:, None]) & (t_grid < (starts + spans)[:, None])

    k_ch = np.random.randint(1, min(5, n_ch + 1), size=bsz)
    ranks = np.argsort(np.argsort(np.random.rand(bsz, n_ch), axis=1), axis=1)
    c_mask = ranks >= (n_ch - k_ch[:, None])

    keep = np.ones(shape, dtype=np.float32)
    keep[active[:, None, None] & t_mask[:, :, None] & c_mask[:, None, :]] = 0.0
    return torch.from_numpy(keep).to(device)


class BaseCausalSanitizer(nn.Module):
    """Shared base providing clean channel-IQR calibration and selective sanitization."""

    def __init__(
        self,
        n_channels: int,
        d_model: int = 48,
        n_layers: int = 2,
        causal_norm: bool = False,
        iqr_floor: float = 1e-2,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.d_model = d_model
        self.causal_norm = causal_norm
        self.iqr_floor = iqr_floor
        self.backbone = DualViewCausalSSM(
            n_channels=n_channels, d_model=d_model, n_layers=n_layers, causal_norm=causal_norm
        )
        # Per-view clean median & IQR buffers (fit strictly on clean train/val residuals)
        self.ch_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.ch_edit_thresh: Optional[np.ndarray] = None

    def _raw_view_outputs(
        self,
        x: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
        query_times: Optional[torch.Tensor] = None,
        last_step_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def _view_weights(self) -> Dict[str, float]:
        raise NotImplementedError

    @torch.no_grad()
    def predict_raw_views(
        self,
        x_windows: torch.Tensor,
        batch_size: int = 256,
        keep_masks: Optional[torch.Tensor] = None,
        query_times: Optional[torch.Tensor] = None,
    ) -> Dict[str, np.ndarray]:
        """Runs causal inference over windows (N, L, C), extracting final step t=-1."""
        self.eval()
        device = next(self.parameters()).device
        n = x_windows.shape[0]
        acc: Dict[str, List[np.ndarray]] = {}

        for i in range(0, n, batch_size):
            xb = x_windows[i : i + batch_size].to(device)
            km = None if keep_masks is None else keep_masks[i : i + batch_size].to(device)
            qt = None if query_times is None else query_times[i : i + batch_size][:, -1:].to(device)
            views = self._raw_view_outputs(xb, keep_mask=km, query_times=qt, last_step_only=True)
            for k, v in views.items():
                acc.setdefault(k, []).append(v[:, -1].cpu().numpy())

        return {k: np.concatenate(vs, axis=0) for k, vs in acc.items()}

    def fit_channel_calibration(
        self,
        x_cal_windows: torch.Tensor,
        y_cal: Optional[np.ndarray] = None,
        eval_mask: Optional[np.ndarray] = None,
        batch_size: int = 256,
        ch_quantile: float = 0.985,
    ) -> None:
        """Fits per-channel clean median & IQR strictly on clean val (or train) windows."""
        raw = self.predict_raw_views(x_cal_windows, batch_size=batch_size)
        n = x_cal_windows.shape[0]
        clean = np.ones(n, dtype=bool)
        if y_cal is not None:
            clean &= (np.asarray(y_cal).reshape(-1) == 0)
        if eval_mask is not None:
            clean &= np.asarray(eval_mask, dtype=bool).reshape(-1)
        if int(clean.sum()) < 32:
            clean = np.ones(n, dtype=bool)

        weights = self._view_weights()
        self.ch_stats = {}
        norm_sum = np.zeros((int(clean.sum()), self.n_channels), dtype=np.float64)
        for vname, w in weights.items():
            err = raw[f"err_{vname}"][clean]
            med = np.median(err, axis=0)
            q75 = np.percentile(err, 75, axis=0)
            q25 = np.percentile(err, 25, axis=0)
            iqr = np.maximum(q75 - q25, self.iqr_floor)
            self.ch_stats[vname] = (med.astype(np.float32), iqr.astype(np.float32))
            norm_v = np.maximum(0.0, (err - med) / iqr)
            norm_sum += w * norm_v

        # Per-channel threshold for selective channel editing
        self.ch_edit_thresh = np.quantile(norm_sum, ch_quantile, axis=0).astype(np.float32)

    def _score_from_raw(self, raw: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Normalizes each error view via calibrated (med, iqr) and aggregates stream score."""
        weights = self._view_weights()
        first_err = raw[f"err_{next(iter(weights))}"]
        ch_sc = np.zeros_like(first_err, dtype=np.float32)
        for vname, w in weights.items():
            err = raw[f"err_{vname}"]
            if vname in self.ch_stats:
                med, iqr = self.ch_stats[vname]
                norm_v = np.maximum(0.0, (err - med) / iqr)
            else:
                norm_v = err
            ch_sc += float(w) * norm_v.astype(np.float32)

        # Match baseline aggregation: 0.5 * max_c + 0.5 * mean_c (prevents 1/C dilution)
        stream_sc = 0.5 * np.max(ch_sc, axis=1) + 0.5 * np.mean(ch_sc, axis=1)
        if "err_phys" in self.ch_stats:
            pm, pi = self.ch_stats["phys"]
            phys_norm = np.maximum(0.0, (raw["err_phys"] - pm) / pi)
        else:
            phys_norm = raw["err_phys"]
        phys_stream = 0.5 * np.max(phys_norm, axis=1) + 0.5 * np.mean(phys_norm, axis=1)
        return stream_sc.astype(np.float32), ch_sc, phys_stream.astype(np.float32)

    @torch.no_grad()
    def predict_windows(
        self,
        x_windows: torch.Tensor,
        batch_size: int = 256,
        keep_masks: Optional[torch.Tensor] = None,
        query_times: Optional[torch.Tensor] = None,
    ) -> Dict[str, np.ndarray]:
        raw = self.predict_raw_views(
            x_windows, batch_size=batch_size, keep_masks=keep_masks, query_times=query_times
        )
        stream_sc, ch_sc, phys_sc = self._score_from_raw(raw)
        out: Dict[str, np.ndarray] = {
            "stream_scores": stream_sc,
            "channel_scores": ch_sc,
            "x_hat": raw["x_rec"],
            "phys_scores": phys_sc,
        }
        if "origin_probs" in raw:
            out["origin_probs"] = raw["origin_probs"]
        return out

    @torch.no_grad()
    def sanitize_stream(
        self,
        x_stream: np.ndarray,
        val_scores: np.ndarray,
        alpha: float = 0.05,
        eta: float = 0.08,
        use_anchor_mask: bool = True,
        update_crc: bool = True,
        window_len: int = 32,
        batch_size: int = 256,
        phys_quantile: float = 0.98,
        val_phys_res: Optional[np.ndarray] = None,
        query_times: Optional[np.ndarray] = None,
        file_boundaries: Optional[List[Tuple[int, int]]] = None,
        edit_top_k: int = 3,
    ) -> Dict[str, np.ndarray]:
        """Fast 2-pass Levenshtein causal streaming sanitization with channel-selective EDIT."""
        self.eval()
        t_len, n_ch = x_stream.shape
        x_win = make_causal_windows(x_stream, window_len=window_len, file_boundaries=file_boundaries)

        qt_win = None
        if query_times is not None:
            qt_arr = np.asarray(query_times, dtype=np.float32)
            pad_t = np.repeat(qt_arr[:1], window_len - 1)
            qt_pad = np.concatenate([pad_t, qt_arr])
            qt_win = torch.from_numpy(
                np.lib.stride_tricks.sliding_window_view(qt_pad, window_len).copy()
            )

        pass1 = self.predict_windows(x_win, batch_size=batch_size, query_times=qt_win)
        s1 = pass1["stream_scores"]
        c1 = pass1["channel_scores"]
        p_res1 = pass1["phys_scores"]
        x_hat1 = pass1["x_hat"]

        tau_phys = (
            float(np.quantile(val_phys_res, phys_quantile))
            if val_phys_res is not None and val_phys_res.size > 0
            else float(np.quantile(val_scores, min(0.99, 1.0 - alpha * 0.5)) * 1.5)
        )
        ch_thresh = (
            self.ch_edit_thresh
            if self.ch_edit_thresh is not None
            else np.full(n_ch, np.quantile(val_scores, 0.98), dtype=np.float32)
        )

        def _run_crc_pass(
            scores: np.ndarray, ch_scores: np.ndarray, phys_res: np.ndarray
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            gate_ctrl = ConformalKeepEditGate(alpha=alpha, eta=eta)
            gate_ctrl.calibrate(val_scores)
            gates = np.zeros(t_len, dtype=np.int64)
            chan_gates = np.zeros((t_len, n_ch), dtype=np.float32)
            p_values = np.zeros(t_len, dtype=np.float32)
            lambdas = np.zeros(t_len, dtype=np.float32)

            k_cap = min(n_ch, max(1, edit_top_k if n_ch > 16 else max(1, n_ch // 2)))
            for t in range(t_len):
                phys_ok = float(phys_res[t]) <= tau_phys
                g_t, pval_t, lam_t = gate_ctrl.step(
                    float(scores[t]), phys_clean_proxy=phys_ok, update_crc=update_crc
                )
                gates[t] = g_t
                p_values[t] = pval_t
                lambdas[t] = lam_t
                if g_t == 1:
                    ch_np = ch_scores[t]
                    # Edit ONLY channels exceeding per-channel clean threshold (capped at top_k anomalous)
                    above = ch_np > ch_thresh
                    if np.any(above):
                        top_idx = np.argsort(ch_np)[-k_cap:]
                        sel = np.zeros(n_ch, dtype=np.float32)
                        for idx_c in top_idx:
                            if above[idx_c]:
                                sel[idx_c] = 1.0
                        if sel.sum() == 0:
                            sel[int(np.argmax(ch_np))] = 1.0
                        chan_gates[t] = sel
                    else:
                        chan_gates[t, int(np.argmax(ch_np))] = 1.0
            return gates, chan_gates, p_values, lambdas

        gates, chan_gates, p_values, lambdas = _run_crc_pass(s1, c1, p_res1)
        final_scores, final_ch_scores, final_x_hat = s1, c1, x_hat1

        if use_anchor_mask and np.any(gates > 0):
            keep_seq = (1.0 - chan_gates).astype(np.float32)
            pad_k = np.ones((window_len - 1, n_ch), dtype=np.float32)
            k_padded = np.concatenate([pad_k, keep_seq], axis=0)
            k_win = np.transpose(
                np.lib.stride_tricks.sliding_window_view(k_padded, window_len, axis=0),
                (0, 2, 1),
            ).copy()
            k_win[:, -1, :] = 1.0

            affected = np.flatnonzero(np.any(k_win[:, :-1, :] < 0.5, axis=(1, 2)))
            if affected.size > 0:
                k_sub = torch.from_numpy(k_win[affected])
                x_sub = x_win[affected]
                qt_sub = None if qt_win is None else qt_win[affected]
                pass2 = self.predict_windows(
                    x_sub, batch_size=batch_size, keep_masks=k_sub, query_times=qt_sub
                )
                final_scores = s1.copy()
                final_ch_scores = c1.copy()
                final_x_hat = x_hat1.copy()
                final_scores[affected] = pass2["stream_scores"]
                final_ch_scores[affected] = pass2["channel_scores"]
                final_x_hat[affected] = pass2["x_hat"]
                p_res2 = p_res1.copy()
                p_res2[affected] = pass2["phys_scores"]
                gates, chan_gates, p_values, lambdas = _run_crc_pass(
                    final_scores, final_ch_scores, p_res2
                )

        x_san = (1.0 - chan_gates) * x_stream.astype(np.float32) + chan_gates * final_x_hat
        out = {
            "stream_scores": final_scores,
            "channel_scores": final_ch_scores,
            "gates": gates,
            "channel_gates": chan_gates,
            "p_values": p_values,
            "lambdas": lambdas,
            "x_hat": final_x_hat,
            "x_sanitized": x_san,
        }
        if "origin_probs" in pass1:
            out["origin_probs"] = pass1["origin_probs"]
        return out


class ConformalLevMamba(BaseCausalSanitizer):
    """Candidate A: Dual-View Multi-Horizon Causal SSM + Online CRC KEEP/EDIT."""

    def __init__(
        self, n_channels: int, d_model: int = 48, n_layers: int = 2, causal_norm: bool = False
    ) -> None:
        super().__init__(
            n_channels=n_channels, d_model=d_model, n_layers=n_layers, causal_norm=causal_norm
        )

    def _view_weights(self) -> Dict[str, float]:
        return {"temp_h1": 0.25, "temp_mh": 0.25, "phys": 0.50}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x, last_step_only=True)
        return out["x_phys"]

    def compute_loss(self, x_clean: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        out_full = self.backbone(x_clean)
        loss_temp = F.smooth_l1_loss(out_full["x_temp"], x_clean, beta=0.5)
        mh_lag = min(self.backbone.mh_lag, x_clean.shape[1])
        loss_mh = F.smooth_l1_loss(
            out_full["x_temp_mh"][:, mh_lag:], x_clean[:, mh_lag:], beta=0.5
        )
        loss_phys = F.smooth_l1_loss(out_full["x_phys"], x_clean, beta=0.5)

        keep_mask = _sample_span_keep_mask(x_clean.shape, x_clean.device)
        out_masked = self.backbone(x_clean, keep_mask=keep_mask)
        mask_weight = 1.0 + 3.0 * (1.0 - keep_mask)
        loss_infill = (
            mask_weight
            * F.smooth_l1_loss(out_masked["x_infill"], x_clean, beta=0.5, reduction="none")
        ).mean()

        loss = loss_temp + loss_mh + 1.5 * loss_phys + loss_infill
        return loss, {
            "loss": float(loss.item()),
            "l_temp": float(loss_temp.item()),
            "l_mh": float(loss_mh.item()),
            "l_phys": float(loss_phys.item()),
            "l_infill": float(loss_infill.item()),
        }

    def _raw_view_outputs(
        self,
        x: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
        query_times: Optional[torch.Tensor] = None,
        last_step_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        out = self.backbone(x, keep_mask=keep_mask, last_step_only=last_step_only)
        x_ref = x[:, -1:, :] if last_step_only else x
        # Recovery uses peer-invariant physical prediction blended with anchor-masked infill
        x_rec = 0.7 * out["x_phys"] + 0.3 * out["x_infill"]
        return {
            "err_temp_h1": (x_ref - out["x_temp"]).abs(),
            "err_temp_mh": (x_ref - out["x_temp_mh"]).abs(),
            "err_phys": (x_ref - out["x_phys"]).abs(),
            "x_rec": x_rec,
        }


class AstuteEditMamba(BaseCausalSanitizer):
    """Candidate B (Flagship): ConformalLevMamba + Astute-RAG Byzantine Memory."""

    def __init__(
        self,
        n_channels: int,
        d_model: int = 48,
        n_layers: int = 2,
        bank_size: int = 512,
        top_k: int = 9,
        trim_beta: float = 0.25,
        aggregation_mode: str = "trimmed_reweighted",
        causal_norm: bool = False,
    ) -> None:
        super().__init__(
            n_channels=n_channels, d_model=d_model, n_layers=n_layers, causal_norm=causal_norm
        )
        self.memory = AstuteEpisodicMemory(
            n_channels=n_channels,
            d_model=d_model,
            bank_size=bank_size,
            top_k=top_k,
            trim_beta=trim_beta,
            aggregation_mode=aggregation_mode,
        )

    def _view_weights(self) -> Dict[str, float]:
        return {"temp_h1": 0.20, "temp_mh": 0.20, "phys": 0.35, "rag": 0.25}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x, last_step_only=True)
        phys_res = (x[:, -1:, :] - out["x_phys"]).abs()
        mem_out = self.memory(out["z_prev"], out["z_phys"], out["x_phys"], phys_res)
        return mem_out["x_arb"]

    @torch.no_grad()
    def build_bank_from_windows(self, x_train_windows: torch.Tensor, max_entries: int = 512) -> int:
        self.eval()
        self.memory.reset_bank()
        device = next(self.parameters()).device
        n = x_train_windows.shape[0]
        if n == 0:
            return 0
        stride = max(1, n // max_entries)
        idx = torch.arange(0, n, stride)[:max_entries]
        sel = x_train_windows[idx].to(device)

        keys_list, vals_list, times_list = [], [], []
        for i in range(0, sel.shape[0], 128):
            xb = sel[i : i + 128]
            out = self.backbone(xb, last_step_only=True)
            k = self.memory.make_key(out["z_prev"][:, -1, :, :], out["z_phys"][:, -1, :, :])
            v = xb[:, -1, :]
            keys_list.append(k)
            vals_list.append(v)
            times_list.append(idx[i : i + 128].to(device=device, dtype=torch.float32))

        self.memory.populate_bank(
            torch.cat(keys_list, dim=0),
            torch.cat(vals_list, dim=0),
            torch.cat(times_list, dim=0),
        )
        return int(self.memory.bank_valid.sum().item())

    def compute_loss(self, x_clean: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        out_full = self.backbone(x_clean)
        loss_temp = F.smooth_l1_loss(out_full["x_temp"], x_clean, beta=0.5)
        mh_lag = min(self.backbone.mh_lag, x_clean.shape[1])
        loss_mh = F.smooth_l1_loss(
            out_full["x_temp_mh"][:, mh_lag:], x_clean[:, mh_lag:], beta=0.5
        )
        loss_phys = F.smooth_l1_loss(out_full["x_phys"], x_clean, beta=0.5)

        with torch.no_grad():
            keys_b = self.memory.make_key(out_full["z_prev"][:, -1, :, :], out_full["z_phys"][:, -1, :, :])
            self.memory.populate_bank(keys_b, x_clean[:, -1, :])

        keep_mask = _sample_span_keep_mask(x_clean.shape, x_clean.device)
        out_masked = self.backbone(x_clean, keep_mask=keep_mask)

        s = slice(-4, None)
        x_sub = x_clean[:, s, :]
        km_sub = keep_mask[:, s, :]
        phys_res_m = (x_sub * km_sub - out_masked["x_phys"][:, s, :] * km_sub).abs()
        x_int_sub = 0.7 * out_masked["x_phys"][:, s, :] + 0.3 * out_masked["x_infill"][:, s, :]
        mem_out = self.memory(
            out_masked["z_prev"][:, s, :, :],
            out_masked["z_phys"][:, s, :, :],
            x_int_sub,
            phys_res_m,
        )

        mask_weight = 1.0 + 3.0 * (1.0 - keep_mask)
        loss_infill = (
            mask_weight
            * F.smooth_l1_loss(out_masked["x_infill"], x_clean, beta=0.5, reduction="none")
        ).mean()
        mw_sub = mask_weight[:, s, :]
        loss_arb = (
            mw_sub * F.smooth_l1_loss(mem_out["x_arb"], x_sub, beta=0.5, reduction="none")
        ).mean()
        loss_ret = F.smooth_l1_loss(mem_out["x_ret"], x_sub, beta=0.5)

        loss = loss_temp + loss_mh + 1.5 * loss_phys + 0.5 * loss_infill + loss_arb + loss_ret
        return loss, {
            "loss": float(loss.item()),
            "l_temp": float(loss_temp.item()),
            "l_phys": float(loss_phys.item()),
            "l_arb": float(loss_arb.item()),
            "l_ret": float(loss_ret.item()),
        }

    def _raw_view_outputs(
        self,
        x: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
        query_times: Optional[torch.Tensor] = None,
        last_step_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        out = self.backbone(x, keep_mask=keep_mask, last_step_only=last_step_only)
        x_ref = x[:, -1:, :] if last_step_only else x
        res_phys = (x_ref - out["x_phys"]).abs()
        x_int = 0.7 * out["x_phys"] + 0.3 * out["x_infill"]
        mem_out = self.memory(
            out["z_prev"], out["z_phys"], x_int, res_phys, query_times=query_times
        )
        # Uncertainty-calibrated consensus discrepancy: |x - x_ret| / (donor_mad + 0.25)
        err_rag = (x_ref - mem_out["x_ret"]).abs() / (mem_out["donor_mad"] + 0.25)
        return {
            "err_temp_h1": (x_ref - out["x_temp"]).abs(),
            "err_temp_mh": (x_ref - out["x_temp_mh"]).abs(),
            "err_phys": res_phys,
            "err_rag": err_rag,
            "x_rec": mem_out["x_arb"],
        }


class ElectraMoEMamba(BaseCausalSanitizer):
    """Candidate C: Dual-View Causal SSM + ELECTRA RTD + Fault-vs-Attack MoE."""

    def __init__(
        self, n_channels: int, d_model: int = 48, n_layers: int = 2, causal_norm: bool = False
    ) -> None:
        super().__init__(
            n_channels=n_channels, d_model=d_model, n_layers=n_layers, causal_norm=causal_norm
        )
        self.electra = ElectraCPSModule(n_channels=n_channels, d_model=d_model)

    def _view_weights(self) -> Dict[str, float]:
        return {"rtd": 0.35, "temp_h1": 0.15, "temp_mh": 0.15, "phys": 0.35}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x, last_step_only=True)
        x_ref = x[:, -1:, :]
        rtd = self.electra(
            x_ref, out["x_temp"], out["x_temp_mh"], out["x_phys"], out["z_prev"], out["z_phys"]
        )
        return out["x_phys"] + 0.0 * rtd["anomaly_prob"]

    def compute_loss(self, x_clean: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        out_clean = self.backbone(x_clean)
        loss_temp = F.smooth_l1_loss(out_clean["x_temp"], x_clean, beta=0.5)
        mh_lag = min(self.backbone.mh_lag, x_clean.shape[1])
        loss_mh = F.smooth_l1_loss(
            out_clean["x_temp_mh"][:, mh_lag:], x_clean[:, mh_lag:], beta=0.5
        )
        loss_phys = F.smooth_l1_loss(out_clean["x_phys"], x_clean, beta=0.5)

        keep_mask = _sample_span_keep_mask(x_clean.shape, x_clean.device)
        out_masked = self.backbone(x_clean, keep_mask=keep_mask)
        x_gen = self.electra.generate_counterfactual(out_masked["z_prev"], out_masked["z_phys"])
        mask_w = 1.0 + 3.0 * (1.0 - keep_mask)
        loss_gen = (mask_w * F.smooth_l1_loss(x_gen, x_clean, beta=0.5, reduction="none")).mean()
        loss_infill = (
            mask_w * F.smooth_l1_loss(out_masked["x_infill"], x_clean, beta=0.5, reduction="none")
        ).mean()

        x_corrupt, origin_lbl = self.electra.sample_hard_negatives(x_clean, x_gen.detach())
        with torch.no_grad():
            out_cor = self.backbone(x_corrupt)
        rtd_out = self.electra(
            x_corrupt,
            out_cor["x_temp"],
            out_cor["x_temp_mh"],
            out_cor["x_phys"],
            out_cor["z_prev"],
            out_cor["z_phys"],
        )

        ce_weights = torch.tensor([0.5, 2.0, 2.0], device=x_clean.device)
        loss_rtd = F.cross_entropy(
            rtd_out["rtd_logits"].reshape(-1, 3),
            origin_lbl.reshape(-1),
            weight=ce_weights,
        )
        loss_route = F.nll_loss(
            torch.log(rtd_out["route_probs"].reshape(-1, 3).clamp(min=1e-6)),
            origin_lbl.reshape(-1),
            weight=ce_weights,
        )

        loss = (
            loss_temp
            + loss_mh
            + 1.5 * loss_phys
            + loss_infill
            + 0.5 * loss_gen
            + loss_rtd
            + 0.5 * loss_route
        )
        return loss, {
            "loss": float(loss.item()),
            "l_temp": float(loss_temp.item()),
            "l_phys": float(loss_phys.item()),
            "l_gen": float(loss_gen.item()),
            "l_rtd": float(loss_rtd.item()),
        }

    def _raw_view_outputs(
        self,
        x: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
        query_times: Optional[torch.Tensor] = None,
        last_step_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        out = self.backbone(x, keep_mask=keep_mask, last_step_only=last_step_only)
        x_ref = x[:, -1:, :] if last_step_only else x
        rtd = self.electra(
            x_ref, out["x_temp"], out["x_temp_mh"], out["x_phys"], out["z_prev"], out["z_phys"]
        )
        p_flt = rtd["rtd_probs"][..., 1]
        p_atk = rtd["rtd_probs"][..., 2]
        w_atk = p_atk / (p_flt + p_atk).clamp(min=1e-6)
        x_rec = w_atk * out["x_phys"] + (1.0 - w_atk) * (0.5 * out["x_phys"] + 0.5 * out["x_infill"])
        return {
            "err_rtd": rtd["anomaly_prob"],
            "err_temp_h1": (x_ref - out["x_temp"]).abs(),
            "err_temp_mh": (x_ref - out["x_temp_mh"]).abs(),
            "err_phys": (x_ref - out["x_phys"]).abs(),
            "x_rec": x_rec,
            "origin_probs": rtd["rtd_probs"],
        }


def build_model(name: str, n_channels: int, **kwargs) -> BaseCausalSanitizer:
    registry = {
        "ConformalLevMamba": ConformalLevMamba,
        "AstuteEditMamba": AstuteEditMamba,
        "ElectraMoEMamba": ElectraMoEMamba,
    }
    if name not in registry:
        raise ValueError(f"Unknown model {name}. Available: {list(registry)}")
    return registry[name](n_channels=n_channels, **kwargs)
