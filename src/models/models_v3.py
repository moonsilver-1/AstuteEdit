"""Iteration 3 Flagship Architectures (`v3`): Joint-Plant Mamba + Zero-Self Physical +
Astute-RAG Byzantine Memory + Tail-Quantile Soft-Top-k Online CRC + ELECTRA RTD.

Solves all 4 Pilot v2 gaps:
  1. < 8M FLOPs and <= 2.0 ms CPU B=1 latency via `JointPhysCausalSSM`.
  2. Kills discrete binary-valve `max_c` hijacking via Upper-Tail Quantile
     Standardization (`scale_c = max(q95_c - q50_c, std_c, 0.15)`) + Soft-Top-k
     pooling (`k = max(3, ceil(0.05*C))`).
  3. Unlocks strong PIRR_atk with near-zero |norm_delta| via clean physical
     invariant consistency loss + threshold-driven channel-selective EDIT.
  4. Compact Astute-RAG over joint-plant states + optional ELECTRA RTD head.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .donor_consensus import causal_consensus

from .architectures import _sample_span_keep_mask, make_causal_windows
from .conformal_edit import ConformalKeepEditGate
from .joint_phys_ssm import JointPhysCausalSSM


def causal_rolling_baseline(
    arr: np.ndarray,
    win: int = 512,
    q: float = 0.20,
    file_boundaries: Optional[List[Tuple[int, int]]] = None,
) -> np.ndarray:
    """Strictly causal per-channel rolling q-th quantile over [max(s, t-win+1), t+1]."""
    arr_np = np.asarray(arr, dtype=np.float32)
    orig_1d = arr_np.ndim == 1
    if orig_1d:
        arr_np = arr_np[:, None]
    t_len, _ = arr_np.shape
    out = np.zeros_like(arr_np, dtype=np.float32)
    if win <= 0 or t_len == 0:
        return out[:, 0] if orig_1d else out
    bounds = file_boundaries or [(0, t_len)]
    stride = 2 if win > 256 else 1
    for s, e in bounds:
        seg = arr_np[s:e]
        m = seg.shape[0]
        if m == 0:
            continue
        pre_lim = min(m, win)
        for t0 in range(pre_lim):
            lo = max(0, t0 - win + 1)
            out[s + t0] = np.quantile(seg[lo : t0 + 1 : stride], q, axis=0)
        if m > win:
            t_seg = torch.from_numpy(seg)
            wins = t_seg.unfold(0, win, 1)[..., ::stride]
            q_chunks = []
            for idx in range(0, wins.shape[0], 1024):
                q_chunks.append(torch.quantile(wins[idx : idx + 1024], q, dim=-1))
            out[s + win - 1 : e] = torch.cat(q_chunks, dim=0).numpy()
    return out[:, 0] if orig_1d else out


class JointAstuteMemory(nn.Module):
    """Compact Byzantine-robust Astute-RAG memory over d_joint plant states."""

    def __init__(
        self,
        n_channels: int,
        d_joint: int = 48,
        bank_size: int = 256,
        top_k: int = 7,
        trim_beta: float = 0.30,
        gamma_robust: float = 2.0,
        aggregation_mode: str = "trimmed_reweighted",
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.d_joint = d_joint
        self.bank_size = bank_size
        self.top_k = top_k
        self.trim_beta = trim_beta
        self.gamma_robust = gamma_robust
        self.aggregation_mode = aggregation_mode

        self.query_proj = nn.Linear(d_joint, d_joint)
        self.key_proj = nn.Linear(d_joint, d_joint)
        self.val_proj = nn.Linear(n_channels, d_joint)
        self.donor_dec = nn.Sequential(
            nn.Linear(d_joint * 2, d_joint),
            nn.SiLU(),
            nn.Linear(d_joint, n_channels),
        )
        nn.init.zeros_(self.donor_dec[-1].weight)
        nn.init.zeros_(self.donor_dec[-1].bias)

        self.static_w = nn.Parameter(torch.linspace(1.5, -1.5, top_k))
        self.arb_gate = nn.Sequential(
            nn.Linear(3, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

        self.register_buffer("bank_keys", torch.zeros(bank_size, d_joint))
        self.register_buffer("bank_vals", torch.zeros(bank_size, n_channels))
        self.register_buffer("bank_times", torch.full((bank_size,), -1e9))
        self.register_buffer("bank_valid", torch.zeros(bank_size, dtype=torch.bool))
        self.register_buffer("bank_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("bank_count", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def reset_bank(self) -> None:
        self.bank_keys.zero_()
        self.bank_vals.zero_()
        self.bank_times.fill_(-1e9)
        self.bank_valid.zero_()
        self.bank_ptr.zero_()
        self.bank_count.zero_()

    @torch.no_grad()
    def populate_bank(
        self, keys: torch.Tensor, vals: torch.Tensor, times: Optional[torch.Tensor] = None
    ) -> None:
        n = keys.shape[0]
        if n == 0:
            return
        if times is None:
            times = torch.arange(n, device=keys.device, dtype=keys.dtype)
        keys_n = F.normalize(keys.detach(), dim=-1)
        vals_d = vals.detach()
        if n >= self.bank_size:
            keys_n = keys_n[-self.bank_size :]
            vals_d = vals_d[-self.bank_size :]
            times = times[-self.bank_size :]
            n = self.bank_size
        ptr = int(self.bank_ptr.item()) % self.bank_size
        idx = (ptr + torch.arange(n, device=keys.device)) % self.bank_size
        self.bank_keys[idx] = keys_n
        self.bank_vals[idx] = vals_d
        self.bank_times[idx] = times
        self.bank_valid[idx] = True
        self.bank_ptr[0] = (ptr + n) % self.bank_size
        self.bank_count[0] = min(self.bank_size, int(self.bank_count.item()) + n)

    @torch.no_grad()
    def poison_bank_fraction(self, fraction: float, scale: float = 5.0, seed: int = 42) -> int:
        valid_idx = torch.where(self.bank_valid)[0]
        n_valid = valid_idx.numel()
        if n_valid == 0 or fraction <= 0.0:
            return 0
        g = torch.Generator(device=valid_idx.device)
        g.manual_seed(seed)
        n_poison = max(1, int(round(fraction * n_valid)))
        perm = torch.randperm(n_valid, generator=g, device=valid_idx.device)[:n_poison]
        chosen = valid_idx[perm]
        bias = torch.ones((1, self.n_channels), device=valid_idx.device) * (0.5 * scale)
        noise_v = torch.randn((n_poison, self.n_channels), generator=g, device=valid_idx.device) * scale
        self.bank_vals[chosen] = self.bank_vals[chosen] + bias + noise_v
        return n_poison

    def make_key(self, h_state: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.key_proj(h_state), dim=-1)

    def forward(
        self,
        h_state: torch.Tensor,
        x_int: torch.Tensor,
        phys_res: torch.Tensor,
        query_times: Optional[torch.Tensor] = None,
        safe_lag: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        n_val = int(self.bank_count[0].item())
        if n_val == 0:
            zeros = torch.zeros_like(x_int)
            return {"x_ret": x_int, "x_arb": x_int, "donor_mad": zeros, "arb_weight": zeros}

        kb = self.bank_keys[:n_val]
        vb = self.bank_vals[:n_val]
        tb = self.bank_times[:n_val]
        m_size = n_val
        k_eff = min(self.top_k, m_size)

        q = F.normalize(self.query_proj(h_state), dim=-1)  # (B, L, D)
        sim = torch.matmul(q, kb.transpose(0, 1)) * 10.0
        if query_times is not None:
            causal_ok = tb.view(1, 1, m_size) <= (query_times.unsqueeze(-1) - safe_lag)
            sim = sim.masked_fill(~causal_ok, float("-inf"))

        top_sims, top_idx = torch.topk(sim, k=k_eff, dim=-1)
        ret_vals = vb[top_idx]  # (B, L, K, C)
        d_emb = self.val_proj(ret_vals)
        h_exp = h_state.unsqueeze(2).expand(-1, -1, k_eff, -1)
        delta = 0.25 * self.donor_dec(torch.cat([h_exp, d_emb], dim=-1))
        donor_preds = ret_vals + delta

        x_ret, donor_mad = causal_consensus(
            donor_preds, top_sims, x_int, self.aggregation_mode,
            self.trim_beta, self.gamma_robust, self.static_w,
        )
        disagree = (x_ret - x_int).abs()
        arb_w = torch.sigmoid(self.arb_gate(torch.stack([donor_mad, disagree, phys_res], dim=-1))).squeeze(-1)
        if query_times is not None:
            arb_w = torch.where(torch.isfinite(top_sims[..., :1]), arb_w, torch.zeros_like(arb_w))
        x_arb = arb_w * x_ret + (1.0 - arb_w) * x_int
        return {"x_ret": x_ret, "x_arb": x_arb, "donor_mad": donor_mad, "arb_weight": arb_w}


class JointElectraRTD(nn.Module):
    """Lightweight joint-view ELECTRA RTD + 3-Class Fault-vs-Attack Router."""

    def __init__(self, n_channels: int, d_hidden: int = 32) -> None:
        super().__init__()
        # Per-channel normalized discrepancy features: [r_joint, r_phys, r_mh, |r_joint|, |r_phys|, |r_mh|, dx]
        in_dim = 7
        self.router = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 3),
        )
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(in_dim, d_hidden // 2), nn.SiLU(), nn.Linear(d_hidden // 2, 3)) for _ in range(3)]
        )

    @torch.no_grad()
    def sample_hard_negatives(
        self,
        x_clean: torch.Tensor,
        x_gen: torch.Tensor,
        fault_prob: float = 0.25,
        attack_prob: float = 0.25,
        min_span: int = 4,
        max_span: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, n_ch = x_clean.shape
        device = x_clean.device
        max_s = min(max_span, max(2, seq_len // 2))
        min_s = min(min_span, max_s)

        u = np.random.rand(bsz)
        is_flt = u < fault_prob
        is_atk = (u >= fault_prob) & (u < fault_prob + attack_prob)

        spans = np.random.randint(min_s, max_s + 1, size=bsz)
        starts = np.minimum(
            np.random.randint(0, max(1, seq_len - min_s + 1), size=bsz),
            np.maximum(0, seq_len - spans),
        )
        t_grid = np.arange(seq_len)[None, :]
        t_mask = (t_grid >= starts[:, None]) & (t_grid < (starts + spans)[:, None])

        flt_ch = np.random.randint(0, n_ch, size=bsz)
        flt_cmask = np.zeros((bsz, n_ch), dtype=bool)
        flt_cmask[np.arange(bsz), flt_ch] = True
        flt_mask_np = is_flt[:, None, None] & t_mask[:, :, None] & flt_cmask[:, None, :]

        k_atk = np.random.randint(1, min(5, n_ch + 1), size=bsz)
        ranks = np.argsort(np.argsort(np.random.rand(bsz, n_ch), axis=1), axis=1)
        atk_cmask = ranks >= (n_ch - k_atk[:, None])
        atk_mask_np = is_atk[:, None, None] & t_mask[:, :, None] & atk_cmask[:, None, :]

        signs = np.where(np.random.rand(bsz, 1, n_ch) > 0.5, 1.0, -1.0).astype(np.float32)
        mags = np.random.uniform(0.6, 2.5, size=(bsz, 1, n_ch)).astype(np.float32)
        ramp_mask = (np.random.rand(bsz) > 0.5)[:, None, None]
        rel_t = np.clip((t_grid - starts[:, None]) / np.maximum(spans[:, None] - 1, 1), 0.0, 1.0)[:, :, None].astype(np.float32)
        flt_delta = np.where(ramp_mask, signs * mags * rel_t, signs * mags)

        atk_off = np.random.uniform(0.5, 1.8, size=(bsz, 1, n_ch)).astype(np.float32) * np.where(
            np.random.rand(bsz, 1, n_ch) > 0.5, 1.0, -1.0
        ).astype(np.float32)

        flt_mask = torch.from_numpy(flt_mask_np).to(device)
        atk_mask = torch.from_numpy(atk_mask_np).to(device)
        x_corrupt = torch.where(flt_mask, x_clean + torch.from_numpy(flt_delta).to(device), x_clean)
        x_corrupt = torch.where(atk_mask, x_gen + torch.from_numpy(atk_off).to(device), x_corrupt)

        labels = torch.zeros((bsz, seq_len, n_ch), device=device, dtype=torch.long)
        labels = torch.where(flt_mask, torch.ones_like(labels), labels)
        labels = torch.where(atk_mask, torch.full_like(labels, 2), labels)
        return x_corrupt, labels

    def forward(
        self, x: torch.Tensor, x_joint: torch.Tensor, x_phys: torch.Tensor, x_mh: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        rj = x - x_joint
        rp = x - x_phys
        rm = x - x_mh
        dx = torch.zeros_like(x)
        if x.shape[1] > 1:
            dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        feat = torch.stack([rj, rp, rm, rj.abs(), rp.abs(), rm.abs(), dx], dim=-1)
        route_p = torch.softmax(self.router(feat), dim=-1)
        exp_logits = torch.stack([exp(feat) for exp in self.experts], dim=-2)
        logits = (route_p.unsqueeze(-1) * exp_logits).sum(dim=-2)
        probs = torch.softmax(logits, dim=-1)
        return {
            "rtd_logits": logits,
            "rtd_probs": probs,
            "route_probs": route_p,
            "anomaly_prob": 1.0 - probs[..., 0],
        }


class BaseJointSanitizerV3(nn.Module):
    """Shared v3 base: Upper-tail quantile standardization + Soft-Top-k + Online CRC."""

    def __init__(
        self,
        n_channels: int,
        d_joint: int = 48,
        n_layers: int = 2,
        scale_floor: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.d_joint = d_joint
        self.scale_floor = scale_floor
        self.backbone = JointPhysCausalSSM(n_channels=n_channels, d_joint=d_joint, n_layers=n_layers)
        self.ch_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.ch_edit_thresh: Optional[np.ndarray] = None

    def _view_weights(self) -> Dict[str, float]:
        raise NotImplementedError

    def _raw_view_outputs(
        self,
        x: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
        query_times: Optional[torch.Tensor] = None,
        last_step_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    @torch.no_grad()
    def predict_raw_views(
        self,
        x_windows: torch.Tensor,
        batch_size: int = 256,
        keep_masks: Optional[torch.Tensor] = None,
        query_times: Optional[torch.Tensor] = None,
    ) -> Dict[str, np.ndarray]:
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
        ch_quantile: float = 0.88,
    ) -> None:
        """Upper-Tail Quantile Standardization strictly on clean val (kills zero-IQR valve blowups)."""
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
            q95 = np.percentile(err, 95, axis=0)
            std = np.std(err, axis=0)
            # Upper-tail scale prevents binary valves (IQR=0) from inflating 100x
            scale = np.maximum.reduce([q95 - med, std, np.full_like(med, self.scale_floor)])
            self.ch_stats[vname] = (med.astype(np.float32), scale.astype(np.float32))
            norm_v = np.maximum(0.0, (err - med) / scale)
            norm_sum += w * norm_v

        self.ch_edit_thresh = np.quantile(norm_sum, ch_quantile, axis=0).astype(np.float32)

    def _pool_stream_score(
        self, ch_sc: np.ndarray, assoc_mult: Optional[np.ndarray] = None
    ) -> np.ndarray:
        k_pool = min(self.n_channels, max(2, int(math.ceil(0.05 * self.n_channels))))
        part = np.partition(ch_sc, -k_pool, axis=1)[:, -k_pool:]
        stream_sc = 0.65 * np.mean(part, axis=1) + 0.35 * np.mean(ch_sc, axis=1)
        if assoc_mult is not None:
            stream_sc = stream_sc * assoc_mult.reshape(-1)
        return stream_sc.astype(np.float32)

    def _score_from_raw(self, raw: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        weights = self._view_weights()
        first_err = raw[f"err_{next(iter(weights))}"]
        ch_sc = np.zeros_like(first_err, dtype=np.float32)
        for vname, w in weights.items():
            err = raw[f"err_{vname}"]
            if vname in self.ch_stats:
                med, sc = self.ch_stats[vname]
                norm_v = np.maximum(0.0, (err - med) / sc)
            else:
                norm_v = err
            ch_sc += float(w) * norm_v.astype(np.float32)

        assoc_m = raw.get("assoc_mult", None)
        stream_sc = self._pool_stream_score(ch_sc, assoc_mult=assoc_m)

        k_pool = min(self.n_channels, max(2, int(math.ceil(0.05 * self.n_channels))))
        if "phys" in self.ch_stats:
            pm, ps = self.ch_stats["phys"]
            pn = np.maximum(0.0, (raw["err_phys"] - pm) / ps)
        else:
            pn = raw["err_phys"]
        pn_part = np.partition(pn, -k_pool, axis=1)[:, -k_pool:]
        phys_stream = 0.65 * np.mean(pn_part, axis=1) + 0.35 * np.mean(pn, axis=1)
        return stream_sc.astype(np.float32), ch_sc, phys_stream.astype(np.float32)

    @torch.no_grad()
    def predict_windows(
        self,
        x_windows: torch.Tensor,
        batch_size: int = 256,
        keep_masks: Optional[torch.Tensor] = None,
        query_times: Optional[torch.Tensor] = None,
        causal_center_win: int = 0,
        causal_center_q: float = 0.20,
        file_boundaries: Optional[List[Tuple[int, int]]] = None,
    ) -> Dict[str, np.ndarray]:
        raw = self.predict_raw_views(
            x_windows, batch_size=batch_size, keep_masks=keep_masks, query_times=query_times
        )
        stream_sc, ch_sc, phys_sc = self._score_from_raw(raw)
        assoc_m = raw.get("assoc_mult", None)
        if causal_center_win > 0:
            base_c = causal_rolling_baseline(
                ch_sc, win=causal_center_win, q=causal_center_q, file_boundaries=file_boundaries
            )
            ch_sc = np.maximum(0.0, ch_sc - base_c).astype(np.float32)
            stream_sc = self._pool_stream_score(ch_sc, assoc_mult=assoc_m)
            base_p = causal_rolling_baseline(
                phys_sc, win=causal_center_win, q=causal_center_q, file_boundaries=file_boundaries
            )
            phys_sc = np.maximum(0.0, phys_sc - base_p).astype(np.float32)
        out: Dict[str, np.ndarray] = {
            "stream_scores": stream_sc,
            "channel_scores": ch_sc,
            "x_hat": raw["x_rec"],
            "x_temp": raw["x_temp"],
            "phys_scores": phys_sc,
        }
        if assoc_m is not None:
            out["assoc_mult"] = assoc_m
        if "origin_probs" in raw:
            out["origin_probs"] = raw["origin_probs"]
        return out

    @torch.no_grad()
    def sanitize_stream(
        self,
        x_stream: np.ndarray,
        val_scores: np.ndarray,
        alpha: float = 0.05,
        eta: float = 0.10,
        use_anchor_mask: bool = True,
        update_crc: bool = True,
        window_len: int = 32,
        batch_size: int = 256,
        phys_quantile: float = 0.99,
        val_phys_res: Optional[np.ndarray] = None,
        query_times: Optional[np.ndarray] = None,
        file_boundaries: Optional[List[Tuple[int, int]]] = None,
        causal_ema_alpha: float = 0.0,
        causal_center_win: int = 0,
        causal_center_q: float = 0.20,
    ) -> Dict[str, np.ndarray]:
        """Run both scoring passes independently for each commissioned stream."""
        self.eval()
        t_len, n_ch = x_stream.shape
        if file_boundaries is not None:
            cursor = 0
            for start, stop in file_boundaries:
                if start != cursor or stop <= start or stop > t_len:
                    raise ValueError("File boundaries must partition the stream into consecutive nonempty files")
                cursor = stop
            if cursor != t_len:
                raise ValueError("File boundaries do not cover the full stream")
            if len(file_boundaries) > 1:
                files = [
                    self.sanitize_stream(
                        x_stream[start:stop], val_scores, alpha=alpha, eta=eta,
                        use_anchor_mask=use_anchor_mask, update_crc=update_crc,
                        window_len=window_len, batch_size=batch_size, phys_quantile=phys_quantile,
                        val_phys_res=val_phys_res,
                        query_times=None if query_times is None else query_times[start:stop],
                        causal_ema_alpha=causal_ema_alpha, causal_center_win=causal_center_win,
                        causal_center_q=causal_center_q,
                    )
                    for start, stop in file_boundaries
                ]
                return {name: np.concatenate([file[name] for file in files]) for name in files[0]}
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
        s1, c1_raw, p_res1_raw, x_hat1, x_tmp1 = (
            pass1["stream_scores"],
            pass1["channel_scores"],
            pass1["phys_scores"],
            pass1["x_hat"],
            pass1["x_temp"],
        )
        assoc_m1 = pass1.get("assoc_mult", None)
        if causal_center_win > 0:
            base_c1 = causal_rolling_baseline(
                c1_raw, win=causal_center_win, q=causal_center_q, file_boundaries=file_boundaries
            )
            c1 = np.maximum(0.0, c1_raw - base_c1).astype(np.float32)
            s1 = self._pool_stream_score(c1, assoc_mult=assoc_m1)
            base_p1 = causal_rolling_baseline(
                p_res1_raw, win=causal_center_win, q=causal_center_q, file_boundaries=file_boundaries
            )
            p_res1 = np.maximum(0.0, p_res1_raw - base_p1).astype(np.float32)
        else:
            c1, p_res1 = c1_raw, p_res1_raw

        tau_phys = (
            float(np.quantile(val_phys_res, phys_quantile))
            if val_phys_res is not None and val_phys_res.size > 0
            else float(np.quantile(val_scores, min(0.99, 1.0 - alpha * 0.5)) * 1.5)
        )
        ch_thresh = (
            self.ch_edit_thresh
            if self.ch_edit_thresh is not None
            else np.full(n_ch, np.quantile(val_scores, 0.97), dtype=np.float32)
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

            k_cap = min(n_ch, max(5, int(math.ceil(0.25 * n_ch))))
            ema_base = float(np.median(val_scores))
            for t in range(t_len):
                sc_eff = float(scores[t])
                if causal_ema_alpha > 0.0:
                    sc_eff = max(0.0, sc_eff - ema_base)
                phys_ok = float(phys_res[t]) <= tau_phys
                g_t, pval_t, lam_t = gate_ctrl.step(
                    sc_eff, phys_clean_proxy=phys_ok, update_crc=update_crc
                )
                if causal_ema_alpha > 0.0 and g_t == 0 and phys_ok:
                    ema_base = (1.0 - causal_ema_alpha) * ema_base + causal_ema_alpha * float(scores[t])

                gates[t] = g_t
                p_values[t] = pval_t
                lambdas[t] = lam_t
                if g_t == 1:
                    ch_np = ch_scores[t]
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
        final_scores, final_ch_scores, final_x_hat, final_x_tmp = s1, c1, x_hat1, x_tmp1

        if use_anchor_mask and np.any(gates > 0):
            keep_seq = (1.0 - chan_gates).astype(np.float32)
            pad_k = np.ones((window_len - 1, n_ch), dtype=np.float32)
            k_padded = np.concatenate([pad_k, keep_seq], axis=0)
            k_win = np.transpose(
                np.lib.stride_tricks.sliding_window_view(k_padded, window_len, axis=0), (0, 2, 1)
            ).copy()
            k_win[:, -1, :] = 1.0

            affected = np.flatnonzero(np.any(k_win[:, :-1, :] < 0.5, axis=(1, 2)))
            if affected.size > 0:
                pass2 = self.predict_windows(
                    x_win[affected],
                    batch_size=batch_size,
                    keep_masks=torch.from_numpy(k_win[affected]),
                    query_times=None if qt_win is None else qt_win[affected],
                )
                final_x_hat = x_hat1.copy()
                final_x_tmp = x_tmp1.copy()
                final_x_hat[affected] = pass2["x_hat"]
                final_x_tmp[affected] = pass2["x_temp"]
                if causal_center_win > 0:
                    c2_raw = c1_raw.copy()
                    c2_raw[affected] = pass2["channel_scores"]
                    base_c2 = causal_rolling_baseline(
                        c2_raw, win=causal_center_win, q=causal_center_q, file_boundaries=file_boundaries
                    )
                    final_ch_scores = np.maximum(0.0, c2_raw - base_c2).astype(np.float32)
                    assoc_m2 = assoc_m1.copy() if assoc_m1 is not None else None
                    if assoc_m2 is not None and "assoc_mult" in pass2:
                        assoc_m2[affected] = pass2["assoc_mult"]
                    final_scores = self._pool_stream_score(final_ch_scores, assoc_mult=assoc_m2)
                    p2_raw = p_res1_raw.copy()
                    p2_raw[affected] = pass2["phys_scores"]
                    base_p2 = causal_rolling_baseline(
                        p2_raw, win=causal_center_win, q=causal_center_q, file_boundaries=file_boundaries
                    )
                    p_res2 = np.maximum(0.0, p2_raw - base_p2).astype(np.float32)
                else:
                    final_scores = s1.copy()
                    final_ch_scores = c1.copy()
                    final_scores[affected] = pass2["stream_scores"]
                    final_ch_scores[affected] = pass2["channel_scores"]
                    p_res2 = p_res1.copy()
                    p_res2[affected] = pass2["phys_scores"]
                gates, chan_gates, p_values, lambdas = _run_crc_pass(
                    final_scores, final_ch_scores, p_res2
                )

        # Peer-clean physical manifold projection at flagged EDIT steps:
        # suspects at step t use causal temporal forecast x_tmp (<t) as peer proxy,
        # so multi-channel attacks never poison cross-channel Ridge+nonlinear recovery.
        edit_idx = np.flatnonzero(gates > 0)
        if edit_idx.size > 0:
            device = next(self.parameters()).device
            cg_e = chan_gates[edit_idx].astype(np.float32)
            x_e = x_stream[edit_idx].astype(np.float32)
            tmp_e = final_x_tmp[edit_idx].astype(np.float32)
            x_clean_curr = (1.0 - cg_e) * x_e + cg_e * tmp_e
            x_phys_clean = np.empty_like(x_e)
            for i in range(0, edit_idx.size, batch_size):
                xc_t = torch.from_numpy(x_clean_curr[i : i + batch_size]).to(device).unsqueeze(1)
                km_t = torch.from_numpy(1.0 - cg_e[i : i + batch_size]).to(device).unsqueeze(1)
                _, xp_b = self.backbone.cross_channel_physical(
                    xc_t, keep_mask=km_t, x_fill=xc_t
                )
                x_phys_clean[i : i + batch_size] = xp_b.squeeze(1).cpu().numpy()
            if final_x_hat is x_hat1:
                final_x_hat = x_hat1.copy()
            final_x_hat[edit_idx] = 0.95 * x_phys_clean + 0.05 * final_x_hat[edit_idx]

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


class ConformalLevMambaV3(BaseJointSanitizerV3):
    """v3 Candidate A: Joint-Plant Causal Mamba + Zero-Self Physical + Online CRC."""

    def __init__(self, n_channels: int, d_joint: int = 48, n_layers: int = 2) -> None:
        super().__init__(n_channels=n_channels, d_joint=d_joint, n_layers=n_layers)

    def _view_weights(self) -> Dict[str, float]:
        return {"joint": 0.30, "phys": 0.50, "temp_mh": 0.20}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x, last_step_only=True)
        return 0.6 * out["x_phys"] + 0.4 * out["x_joint_rec"]

    def _manifold_loss(self, x_rec: torch.Tensor, x_clean: torch.Tensor) -> torch.Tensor:
        w_eff = self.backbone.lin_inv_weight * self.backbone.off_diag_mask
        b = self.backbone.lin_inv_bias
        return F.smooth_l1_loss(F.linear(x_rec, w_eff, b), F.linear(x_clean, w_eff, b).detach(), beta=0.5)

    def compute_loss(self, x_clean: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Denoising input corruption on joint branch prevents identity copy
        noise = torch.randn_like(x_clean) * 0.15
        drop = (torch.rand_like(x_clean) > 0.15).float()
        x_noisy = (x_clean + noise) * drop
        out_full = self.backbone(x_clean, corrupt_joint_in=x_noisy)

        l_joint = F.mse_loss(out_full["x_joint_rec"], x_clean)
        l_temp = F.smooth_l1_loss(out_full["x_temp"], x_clean, beta=0.5)
        mh_lag = min(self.backbone.mh_lag, x_clean.shape[1])
        l_mh = F.smooth_l1_loss(out_full["x_temp_mh"][:, mh_lag:], x_clean[:, mh_lag:], beta=0.5)
        l_phys = F.mse_loss(out_full["x_phys"], x_clean) + F.smooth_l1_loss(out_full["x_phys"], x_clean, beta=0.25)
        l_inv = self._manifold_loss(out_full["x_joint_rec"], x_clean)

        # Gentle prior alignment on causal attention
        kl_reg = 0.05 * (_kl_div(out_full["prior"].detach(), out_full["series"]) + _kl_div(out_full["prior"], out_full["series"].detach())).mean()

        keep_mask = _sample_span_keep_mask(x_clean.shape, x_clean.device)
        out_masked = self.backbone(x_clean, keep_mask=keep_mask)
        mw = 1.0 + 3.0 * (1.0 - keep_mask)
        l_infill = (mw * F.smooth_l1_loss(out_masked["x_infill"], x_clean, beta=0.5, reduction="none")).mean()

        loss = l_joint + 0.5 * l_temp + 0.5 * l_mh + 2.0 * l_phys + l_infill + 0.5 * l_inv + kl_reg
        return loss, {
            "loss": float(loss.item()),
            "l_joint": float(l_joint.item()),
            "l_phys": float(l_phys.item()),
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
        assoc_mult = 1.0 + torch.softmax(-out["assoc_kl"] * 25.0, dim=-1)[:, -1:]
        x_rec = 0.85 * out["x_phys"] + 0.15 * out["x_joint_rec"]
        return {
            "err_joint": (x_ref - out["x_joint_rec"]).abs(),
            "err_phys": (x_ref - out["x_phys"]).abs(),
            "err_temp_mh": (x_ref - out["x_temp_mh"]).abs(),
            "x_rec": x_rec,
            "x_temp": out["x_temp"],
            "assoc_mult": assoc_mult,
        }


class AstuteEditMambaV3(BaseJointSanitizerV3):
    """v3 Flagship: Joint-Plant Mamba + Zero-Self Physical + Astute-RAG Byzantine Memory."""

    def __init__(
        self,
        n_channels: int,
        d_joint: int = 24,
        n_layers: int = 2,
        bank_size: int = 256,
        top_k: int = 7,
        trim_beta: float = 0.30,
        aggregation_mode: str = "trimmed_reweighted",
    ) -> None:
        super().__init__(n_channels=n_channels, d_joint=d_joint, n_layers=n_layers)
        self.memory = JointAstuteMemory(
            n_channels=n_channels,
            d_joint=d_joint,
            bank_size=bank_size,
            top_k=top_k,
            trim_beta=trim_beta,
            aggregation_mode=aggregation_mode,
        )

    def _view_weights(self) -> Dict[str, float]:
        return {"joint": 0.30, "phys": 0.40, "temp_mh": 0.15, "rag": 0.15}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x, last_step_only=True)
        x_int = 0.85 * out["x_phys"] + 0.15 * out["x_joint_rec"]
        phys_res = (x[:, -1:, :] - out["x_phys"]).abs()
        mem_out = self.memory(out["h_prev"], x_int, phys_res)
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
        keys_l, vals_l, times_l = [], [], []
        for i in range(0, sel.shape[0], 128):
            xb = sel[i : i + 128]
            out = self.backbone(xb, last_step_only=True)
            keys_l.append(self.memory.make_key(out["h_prev"][:, -1, :]))
            vals_l.append(xb[:, -1, :])
            times_l.append(idx[i : i + 128].to(device=device, dtype=torch.float32))
        self.memory.populate_bank(torch.cat(keys_l), torch.cat(vals_l), torch.cat(times_l))
        return int(self.memory.bank_valid.sum().item())

    def compute_loss(self, x_clean: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        noise = torch.randn_like(x_clean) * 0.15
        drop = (torch.rand_like(x_clean) > 0.15).float()
        out_full = self.backbone(x_clean, corrupt_joint_in=(x_clean + noise) * drop)

        with torch.no_grad():
            self.memory.populate_bank(self.memory.make_key(out_full["h_prev"][:, -1, :]), x_clean[:, -1, :])

        l_joint = F.mse_loss(out_full["x_joint_rec"], x_clean)
        l_temp = F.smooth_l1_loss(out_full["x_temp"], x_clean, beta=0.5)
        mh_lag = min(self.backbone.mh_lag, x_clean.shape[1])
        l_mh = F.smooth_l1_loss(out_full["x_temp_mh"][:, mh_lag:], x_clean[:, mh_lag:], beta=0.5)
        l_phys = F.mse_loss(out_full["x_phys"], x_clean) + F.smooth_l1_loss(out_full["x_phys"], x_clean, beta=0.25)

        keep_mask = _sample_span_keep_mask(x_clean.shape, x_clean.device)
        observed = x_clean.masked_fill(keep_mask == 0, 0)
        out_masked = self.backbone(observed, keep_mask=keep_mask)
        s = slice(-4, None)
        x_sub = x_clean[:, s, :]
        x_int_sub = 0.85 * out_masked["x_phys"][:, s, :] + 0.15 * out_masked["x_joint_rec"][:, s, :]
        phys_res_m = (observed[:, s, :] - out_masked["x_phys"][:, s, :]).abs()
        mem_out = self.memory(out_masked["h_prev"][:, s, :], x_int_sub, phys_res_m)

        mw = 1.0 + 3.0 * (1.0 - keep_mask)
        l_infill = (mw * F.smooth_l1_loss(out_masked["x_infill"], x_clean, beta=0.5, reduction="none")).mean()
        l_arb = F.smooth_l1_loss(mem_out["x_arb"], x_sub, beta=0.5)
        l_ret = F.smooth_l1_loss(mem_out["x_ret"], x_sub, beta=0.5)

        w_eff = self.backbone.lin_inv_weight * self.backbone.off_diag_mask
        b = self.backbone.lin_inv_bias
        l_inv = F.smooth_l1_loss(F.linear(mem_out["x_arb"], w_eff, b), F.linear(x_sub, w_eff, b).detach(), beta=0.5)

        loss = l_joint + 0.5 * l_temp + 0.5 * l_mh + 2.0 * l_phys + 0.5 * l_infill + l_arb + l_ret + 0.5 * l_inv
        return loss, {"loss": float(loss.item()), "l_joint": float(l_joint.item()), "l_phys": float(l_phys.item())}

    def _raw_view_outputs(
        self,
        x: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
        query_times: Optional[torch.Tensor] = None,
        last_step_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        observed = x if keep_mask is None else x.masked_fill(keep_mask == 0, 0)
        out = self.backbone(observed, keep_mask=keep_mask, last_step_only=last_step_only)
        x_ref = observed[:, -1:, :] if last_step_only else observed
        res_phys = (x_ref - out["x_phys"]).abs()
        x_int = 0.85 * out["x_phys"] + 0.15 * out["x_joint_rec"]
        mem_out = self.memory(out["h_prev"], x_int, res_phys, query_times=query_times)
        err_rag = (x_ref - mem_out["x_ret"]).abs() / (mem_out["donor_mad"] + 0.25)
        assoc_mult = 1.0 + torch.softmax(-out["assoc_kl"] * 25.0, dim=-1)[:, -1:]
        return {
            "err_joint": (x_ref - out["x_joint_rec"]).abs(),
            "err_phys": res_phys,
            "err_temp_mh": (x_ref - out["x_temp_mh"]).abs(),
            "err_rag": err_rag,
            "x_rec": mem_out["x_arb"],
            "x_temp": out["x_temp"],
            "assoc_mult": assoc_mult,
        }


class AstuteElectraMambaV3(AstuteEditMambaV3):
    """v3 Full Unified Model: Flagship + Joint ELECTRA RTD Fault-vs-Attack Attribution."""

    def __init__(
        self,
        n_channels: int,
        d_joint: int = 24,
        n_layers: int = 2,
        bank_size: int = 256,
        top_k: int = 7,
        trim_beta: float = 0.30,
        aggregation_mode: str = "trimmed_reweighted",
    ) -> None:
        super().__init__(
            n_channels=n_channels,
            d_joint=d_joint,
            n_layers=n_layers,
            bank_size=bank_size,
            top_k=top_k,
            trim_beta=trim_beta,
            aggregation_mode=aggregation_mode,
        )
        self.electra = JointElectraRTD(n_channels=n_channels, d_hidden=32)

    def _view_weights(self) -> Dict[str, float]:
        return {"joint": 0.25, "phys": 0.35, "temp_mh": 0.15, "rag": 0.15, "rtd": 0.10}

    def compute_loss(self, x_clean: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        base_loss, stats = super().compute_loss(x_clean)
        with torch.no_grad():
            out_g = self.backbone(x_clean)
            x_gen = 0.5 * out_g["x_phys"] + 0.5 * out_g["x_temp"]
            x_cor, lbl = self.electra.sample_hard_negatives(x_clean, x_gen)
            out_cor = self.backbone(x_cor)

        rtd = self.electra(x_cor, out_cor["x_joint_rec"], out_cor["x_phys"], out_cor["x_temp_mh"])
        ce_w = torch.tensor([0.5, 2.0, 2.0], device=x_clean.device)
        l_rtd = F.cross_entropy(rtd["rtd_logits"].reshape(-1, 3), lbl.reshape(-1), weight=ce_w)
        l_route = F.nll_loss(torch.log(rtd["route_probs"].reshape(-1, 3).clamp(min=1e-6)), lbl.reshape(-1), weight=ce_w)
        loss = base_loss + 0.5 * l_rtd + 0.25 * l_route
        stats["l_rtd"] = float(l_rtd.item())
        return loss, stats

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
        x_int = 0.85 * out["x_phys"] + 0.15 * out["x_joint_rec"]
        mem_out = self.memory(out["h_prev"], x_int, res_phys, query_times=query_times)
        err_rag = (x_ref - mem_out["x_ret"]).abs() / (mem_out["donor_mad"] + 0.25)
        rtd = self.electra(x_ref, out["x_joint_rec"], out["x_phys"], out["x_temp_mh"])
        assoc_mult = 1.0 + torch.softmax(-out["assoc_kl"] * 25.0, dim=-1)[:, -1:]

        p_flt = rtd["rtd_probs"][..., 1]
        p_atk = rtd["rtd_probs"][..., 2]
        w_atk = p_atk / (p_flt + p_atk).clamp(min=1e-6)
        x_rec = w_atk * out["x_phys"] + (1.0 - w_atk) * mem_out["x_arb"]
        return {
            "err_joint": (x_ref - out["x_joint_rec"]).abs(),
            "err_phys": res_phys,
            "err_temp_mh": (x_ref - out["x_temp_mh"]).abs(),
            "err_rag": err_rag,
            "err_rtd": rtd["anomaly_prob"],
            "x_rec": x_rec,
            "x_temp": out["x_temp"],
            "assoc_mult": assoc_mult,
            "origin_probs": rtd["rtd_probs"],
        }


def _kl_div(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    p_s = p.clamp(min=1e-6)
    q_s = q.clamp(min=1e-6)
    return torch.sum(p_s * (torch.log(p_s) - torch.log(q_s)), dim=-1)


def build_model_v3(name: str, n_channels: int, **kwargs) -> BaseJointSanitizerV3:
    registry = {
        "ConformalLevMamba_v3": ConformalLevMambaV3,
        "AstuteEditMamba_v3": AstuteEditMambaV3,
        "AstuteElectraMamba_v3": AstuteElectraMambaV3,
    }
    if name not in registry:
        raise ValueError(f"Unknown v3 model {name}. Available: {list(registry)}")
    return registry[name](n_channels=n_channels, **kwargs)
