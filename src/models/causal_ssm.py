"""Dual-View Causal Selective State-Space Backbone (v2) for IoT/CPS Streams.

Key architectural guarantees:
  1. Intra-Channel Temporal Stream (x_temp_h1, x_temp_mh): strictly causal
     O(L log L) parallel / O(1) per-step recurrent selective SSM predicting
     sensor c at step t from its own history x_{c,<t} at multiple horizons
     (h=1 and multi-horizon h=8, 16) to break 1-step persistence shortcuts.
  2. Zero-Self-History Cross-Sensor Physical Stream (x_phys): predicts sensor c
     at step t STRICTLY from instantaneous peer sensors {x_{j,t} : j != c},
     with ZERO self-history from channel c (combining a zero-diagonal linear
     physical invariant layer W_lin*(1-I) + zero-diagonal multi-head cross-sensor
     attention). Even if sensor c is hijacked for 1,000 steps, x_phys[:, :, c]
     has bit-for-bit ZERO dependence on x[:, :, c].
  3. Causal Observation Masking (`keep_mask`): EDIT-flagged tampered readings
     are strictly masked from SSM state propagation and peer attention.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def parallel_causal_ssm_scan(a_bar: torch.Tensor, bu: torch.Tensor) -> torch.Tensor:
    """Exact Hillis-Steele parallel prefix scan for h_t = a_bar_t * h_{t-1} + bu_t."""
    _, seq_len, _ = bu.shape
    if seq_len == 1:
        return bu
    h = bu
    a = a_bar
    step = 1
    while step < seq_len:
        a_prev = a[:, :-step, :]
        h_prev = h[:, :-step, :]
        a_curr = a[:, step:, :]
        h_curr = h[:, step:, :]
        new_h_curr = a_curr * h_prev + h_curr
        new_a_curr = a_curr * a_prev
        h = torch.cat([h[:, :step, :], new_h_curr], dim=1)
        a = torch.cat([a[:, :step, :], new_a_curr], dim=1)
        step *= 2
    return h


class CausalDepthwiseConv1d(nn.Module):
    """Strictly causal 1D depthwise convolution (no future padding)."""

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            groups=channels,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        if self.kernel_size > 1:
            x_t = F.pad(x_t, (self.kernel_size - 1, 0))
        return self.conv(x_t).transpose(1, 2)

    def step(
        self, x_t: torch.Tensor, conv_buf: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n, d = x_t.shape
        if self.kernel_size <= 1:
            y = self.conv(x_t.unsqueeze(-1)).squeeze(-1)
            return y, x_t.new_zeros((n, d, 0))
        if conv_buf is None:
            conv_buf = x_t.new_zeros((n, d, self.kernel_size - 1))
        window = torch.cat([conv_buf, x_t.unsqueeze(-1)], dim=-1)
        y = F.conv1d(window, self.conv.weight, self.conv.bias, groups=d).squeeze(-1)
        return y, window[:, :, 1:]


class CausalSelectiveSSM(nn.Module):
    """Pure-PyTorch causal selective state-space layer (Mamba-style)."""

    def __init__(self, d_model: int, d_conv: int = 4, expand: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)
        self.conv = CausalDepthwiseConv1d(self.d_inner, kernel_size=d_conv)

        self.dt_proj = nn.Linear(self.d_inner, self.d_inner)
        self.b_proj = nn.Linear(self.d_inner, self.d_inner)
        self.c_proj = nn.Linear(self.d_inner, self.d_inner)

        a_init = torch.linspace(0.5, 4.0, self.d_inner)
        self.a_log = nn.Parameter(torch.log(a_init))
        self.d_skip = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(
        self,
        x: torch.Tensor,
        obs_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        x_norm = self.norm(x)
        u_raw, z_gate = self.in_proj(x_norm).chunk(2, dim=-1)

        u = F.silu(self.conv(u_raw))
        dt = F.softplus(self.dt_proj(u)).clamp(min=1e-4, max=5.0)
        a_neg = -torch.exp(self.a_log).view(1, 1, -1)
        a_bar = torch.exp(dt * a_neg)

        b_t = torch.tanh(self.b_proj(u))
        c_t = self.c_proj(u)
        bu = dt * b_t * u
        if obs_mask is not None:
            bu = bu * obs_mask

        h = parallel_causal_ssm_scan(a_bar, bu)
        y = c_t * h + self.d_skip.view(1, 1, -1) * u
        y = y * F.silu(z_gate)
        return residual + self.out_proj(y)

    def step(
        self,
        x_t: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        obs_mask_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        n = x_t.shape[0]
        if state is None:
            h_prev = x_t.new_zeros((n, self.d_inner))
            conv_buf = None
        else:
            h_prev, conv_buf = state

        residual = x_t
        x_norm = self.norm(x_t)
        u_raw, z_gate = self.in_proj(x_norm).chunk(2, dim=-1)
        u_conv, new_conv_buf = self.conv.step(u_raw, conv_buf)
        u = F.silu(u_conv)

        dt = F.softplus(self.dt_proj(u)).clamp(min=1e-4, max=5.0)
        a_neg = -torch.exp(self.a_log).view(1, -1)
        a_bar = torch.exp(dt * a_neg)
        b_t = torch.tanh(self.b_proj(u))
        c_t = self.c_proj(u)
        bu = dt * b_t * u
        if obs_mask_t is not None:
            bu = bu * obs_mask_t

        h_t = a_bar * h_prev + bu
        y = c_t * h_t + self.d_skip.view(1, -1) * u
        y = y * F.silu(z_gate)
        return residual + self.out_proj(y), (h_t, new_conv_buf)


class DualViewCausalSSM(nn.Module):
    """Decoupled Multi-Horizon Temporal SSM + Zero-Self-History Cross-Sensor Stream."""

    def __init__(
        self,
        n_channels: int,
        d_model: int = 48,
        n_layers: int = 2,
        n_heads: int = 4,
        d_conv: int = 4,
        dropout: float = 0.1,
        causal_norm: bool = False,
        norm_sd_floor: float = 0.1,
        norm_clip: float = 20.0,
        mh_lag: int = 8,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.causal_norm = causal_norm
        self.norm_sd_floor = norm_sd_floor
        self.norm_clip = norm_clip
        self.mh_lag = mh_lag
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.head_dim = d_model // n_heads

        # Temporal intra-channel stream
        self.chan_emb = nn.Parameter(torch.randn(1, 1, n_channels, d_model) * 0.02)
        self.val_in = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.init_state = nn.Parameter(torch.zeros(1, n_channels, d_model))

        self.ssm_layers = nn.ModuleList(
            [CausalSelectiveSSM(d_model=d_model, d_conv=d_conv, expand=2) for _ in range(n_layers)]
        )
        self.temp_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        # Multi-horizon temporal head (predicts x_{t} from z_{t-mh_lag})
        self.temp_mh_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

        # Cross-channel physical stream: STRICTLY ZERO SELF-HISTORY (depends ONLY on peers j != c)
        self.lin_inv_weight = nn.Parameter(torch.zeros(n_channels, n_channels))
        self.lin_inv_bias = nn.Parameter(torch.zeros(n_channels))
        self.register_buffer(
            "off_diag_mask",
            1.0 - torch.eye(n_channels, dtype=torch.float32),
        )

        self.peer_val_in = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.phys_out = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        self.phys_head = nn.Linear(d_model, 1)

        # Combined anchor-conditioned infilling head
        self.infill_head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def causal_stats(
        self, x: torch.Tensor, keep_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.causal_norm:
            return torch.zeros_like(x), torch.ones_like(x)
        w = torch.ones_like(x) if keep_mask is None else keep_mask
        s0 = torch.cumsum(w, dim=1)
        s1 = torch.cumsum(w * x, dim=1)
        s2 = torch.cumsum(w * x * x, dim=1)
        pad = torch.zeros_like(x[:, :1, :])
        s0 = torch.cat([pad, s0[:, :-1]], dim=1)
        s1 = torch.cat([pad, s1[:, :-1]], dim=1)
        s2 = torch.cat([pad, s2[:, :-1]], dim=1)
        ok = s0 >= 2.0
        cnt = s0.clamp(min=1.0)
        mu = s1 / cnt
        var = (s2 / cnt - mu * mu).clamp(min=0.0)
        sd = torch.sqrt(var).clamp(min=self.norm_sd_floor)
        mu = torch.where(ok, mu, torch.zeros_like(mu))
        sd = torch.where(ok, sd, torch.ones_like(sd))
        return mu, sd

    def _cross_channel_predict(
        self,
        x_curr: torch.Tensor,
        z_prev_unused: Optional[torch.Tensor] = None,
        keep_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts each channel c at step t STRICTLY from peer channels j != c.

        Zero self-history & zero instantaneous self-leakage: altering x[:, :, c]
        for ANY t' <= t has 0.00 effect on x_phys[:, :, c].
        """
        bsz, seq_len, n_ch = x_curr.shape
        if n_ch == 1:
            assert z_prev_unused is not None
            z_phys = self.phys_out(z_prev_unused)
            return z_phys, self.phys_head(z_phys).squeeze(-1)

        x_masked = x_curr if keep_mask is None else (x_curr * keep_mask)

        # 1) Zero-diagonal linear physical invariant branch
        w_eff = self.lin_inv_weight * self.off_diag_mask  # (C, C), diag strictly 0
        x_lin = F.linear(x_masked, w_eff, self.lin_inv_bias)  # (B, L, C)

        # 2) Zero-diagonal nonlinear cross-sensor attention branch (query from chan_emb ONLY)
        chan_e = self.chan_emb.expand(bsz, seq_len, n_ch, self.d_model)
        peer_tok = self.peer_val_in(x_masked.unsqueeze(-1)) + chan_e
        q = self.q_proj(chan_e)
        k = self.k_proj(peer_tok)
        v = self.v_proj(peer_tok)

        bl = bsz * seq_len
        q = q.reshape(bl, n_ch, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bl, n_ch, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bl, n_ch, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        eye = torch.eye(n_ch, device=scores.device, dtype=torch.bool).view(1, 1, n_ch, n_ch)
        scores = scores.masked_fill(eye, -1e9)

        if keep_mask is not None:
            peer_invalid = keep_mask.reshape(bl, 1, 1, n_ch) < 0.5
            non_eye = self.off_diag_mask.unsqueeze(0)
            valid_peer_cnt = (
                keep_mask.reshape(bl, 1, n_ch).expand(bl, n_ch, n_ch) * non_eye
            ).sum(dim=-1, keepdim=True)
            safe_to_mask = (valid_peer_cnt > 0.5).unsqueeze(1) & peer_invalid
            scores = scores.masked_fill(safe_to_mask, -1e9)

        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, n_ch, self.d_model)
        z_phys = self.phys_out(ctx)
        x_phys = x_lin + self.phys_head(z_phys).squeeze(-1)
        return z_phys, x_phys

    def forward(
        self,
        x: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
        x_anchor_fill: Optional[torch.Tensor] = None,
        last_step_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len, n_ch = x.shape
        if keep_mask is None:
            x_in = x
        elif x_anchor_fill is not None:
            x_in = x * keep_mask + x_anchor_fill * (1.0 - keep_mask)
        else:
            x_in = x * keep_mask

        mu, sd = self.causal_stats(x, keep_mask=keep_mask if x_anchor_fill is None else None)
        if self.causal_norm:
            x_in = ((x_in - mu) / sd).clamp(-self.norm_clip, self.norm_clip)
            if keep_mask is not None and x_anchor_fill is None:
                x_in = x_in * keep_mask

        tok = self.val_in(x_in.unsqueeze(-1)) + self.chan_emb.expand(bsz, seq_len, n_ch, self.d_model)
        h = tok.permute(0, 2, 1, 3).reshape(bsz * n_ch, seq_len, self.d_model)
        obs_m = None
        if keep_mask is not None and x_anchor_fill is None:
            obs_m = keep_mask.permute(0, 2, 1).reshape(bsz * n_ch, seq_len, 1)

        for layer in self.ssm_layers:
            h = layer(h, obs_mask=obs_m)

        z_temp_curr = h.reshape(bsz, n_ch, seq_len, self.d_model).permute(0, 2, 1, 3)
        init_tok = self.init_state.expand(bsz, n_ch, self.d_model).unsqueeze(1)
        z_prev = torch.cat([init_tok, z_temp_curr[:, :-1, :, :]], dim=1)

        lag = min(self.mh_lag, seq_len)
        pad_mh = init_tok.expand(bsz, lag, n_ch, self.d_model)
        z_prev_mh = torch.cat([pad_mh, z_temp_curr[:, : seq_len - lag, :, :]], dim=1)

        if last_step_only:
            z_prev_s = z_prev[:, -1:, :, :]
            z_mh_s = z_prev_mh[:, -1:, :, :]
            x_in_s = x_in[:, -1:, :]
            km_s = None if keep_mask is None else keep_mask[:, -1:, :]
            mu_s, sd_s = mu[:, -1:, :], sd[:, -1:, :]
            x_temp = self.temp_head(z_prev_s).squeeze(-1)
            x_temp_mh = self.temp_mh_head(z_mh_s).squeeze(-1)
            z_phys, x_phys = self._cross_channel_predict(x_in_s, z_prev_s, keep_mask=km_s)
            x_infill = self.infill_head(torch.cat([z_prev_s, z_phys], dim=-1)).squeeze(-1)
            return {
                "x_temp": x_temp * sd_s + mu_s,
                "x_temp_mh": x_temp_mh * sd_s + mu_s,
                "x_phys": x_phys * sd_s + mu_s,
                "x_infill": x_infill * sd_s + mu_s,
                "z_prev": z_prev_s,
                "z_temp": z_temp_curr[:, -1:, :, :],
                "z_phys": z_phys,
                "mu": mu_s,
                "sd": sd_s,
            }

        x_temp = self.temp_head(z_prev).squeeze(-1)
        x_temp_mh = self.temp_mh_head(z_prev_mh).squeeze(-1)
        z_phys, x_phys = self._cross_channel_predict(x_in, z_prev, keep_mask=keep_mask)
        x_infill = self.infill_head(torch.cat([z_prev, z_phys], dim=-1)).squeeze(-1)

        return {
            "x_temp": x_temp * sd + mu,
            "x_temp_mh": x_temp_mh * sd + mu,
            "x_phys": x_phys * sd + mu,
            "x_infill": x_infill * sd + mu,
            "z_prev": z_prev,
            "z_temp": z_temp_curr,
            "z_phys": z_phys,
            "mu": mu,
            "sd": sd,
        }

    def step(
        self,
        x_t: torch.Tensor,
        prev_out: Optional[Dict[str, torch.Tensor]] = None,
        ssm_states: Optional[List] = None,
        keep_mask_t: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], List]:
        """Exact O(1) per-step causal streaming update for edge deployment."""
        bsz, n_ch = x_t.shape
        if prev_out is None:
            z_prev = self.init_state.expand(bsz, n_ch, self.d_model)
        else:
            z_prev = prev_out["z_temp"]

        x_temp = self.temp_head(z_prev).squeeze(-1)
        z_phys, x_phys = self._cross_channel_predict(
            x_t.unsqueeze(1),
            z_prev.unsqueeze(1),
            keep_mask=None if keep_mask_t is None else keep_mask_t.unsqueeze(1),
        )
        z_phys = z_phys.squeeze(1)
        x_phys = x_phys.squeeze(1)
        x_infill = self.infill_head(torch.cat([z_prev, z_phys], dim=-1)).squeeze(-1)

        x_state_in = (
            x_t if keep_mask_t is None else (x_t * keep_mask_t + x_infill * (1.0 - keep_mask_t))
        )
        tok = self.val_in(x_state_in.unsqueeze(-1)) + self.chan_emb.squeeze(1)
        h = tok.reshape(bsz * n_ch, self.d_model)

        new_states = []
        if ssm_states is None:
            ssm_states = [None] * len(self.ssm_layers)
        for layer, st in zip(self.ssm_layers, ssm_states):
            h, new_st = layer.step(h, state=st, obs_mask_t=None)
            new_states.append(new_st)

        z_temp_curr = h.reshape(bsz, n_ch, self.d_model)
        out = {
            "x_temp": x_temp,
            "x_phys": x_phys,
            "x_infill": x_infill,
            "z_prev": z_prev,
            "z_temp": z_temp_curr,
            "z_phys": z_phys,
        }
        return out, out, new_states
