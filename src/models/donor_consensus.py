"""Compute channelwise consensus using the donors available at each query time."""
import math
from typing import Tuple

import torch


@torch.jit.script
def aggregate_donors(pred: torch.Tensor, logits: torch.Tensor, mode: str,
                     beta: float, gamma: float, static_w: torch.Tensor
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
    count = pred.size(-2)
    median = pred.median(dim=-2).values
    mad = (pred - median.unsqueeze(-2)).abs().median(dim=-2).values
    if count <= 2 or mode == "median":
        return median, mad
    if mode == "trimmed" or mode == "trimmed_reweighted":
        trim = min(int(math.floor(beta * count)), (count - 1) // 2)
        center = pred.sort(dim=-2).values[..., trim:count-trim, :].mean(dim=-2)
        if mode == "trimmed":
            return center, mad
        weights = (logits.unsqueeze(-1) - gamma * (pred - center.unsqueeze(-2)).abs()).softmax(dim=-2)
    elif mode == "softmax":
        weights = logits.softmax(dim=-1).unsqueeze(-1)
    elif mode == "static_w":
        weights = static_w[:count].softmax(dim=0).unsqueeze(-1)
    else:
        raise ValueError("Unknown donor aggregation mode: " + mode)
    return (weights * pred).sum(dim=-2), mad


@torch.jit.script
def causal_consensus(pred: torch.Tensor, logits: torch.Tensor, fallback: torch.Tensor,
                     mode: str, beta: float, gamma: float, static_w: torch.Tensor
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
    # topk returns eligible entries first. Excluded entries have -inf logits.
    count = torch.isfinite(logits).sum(dim=-1)
    k = pred.size(-2)
    if bool(torch.all(count == k)):
        return aggregate_donors(pred, logits, mode, beta, gamma, static_w)
    result = fallback.clone()
    mad = torch.zeros_like(fallback)
    for n in range(1, k + 1):
        rows = count == n
        if bool(torch.any(rows)):
            values = pred[rows][:, :n, :]
            scores = logits[rows][:, :n]
            estimate, spread = aggregate_donors(values, scores, mode, beta, gamma, static_w)
            result[rows] = estimate
            mad[rows] = spread
    return result, mad
