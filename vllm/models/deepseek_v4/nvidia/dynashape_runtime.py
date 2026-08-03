"""DynaSHAPE runtime primitives vendored into the DeepSeek-V4 vLLM model.

This module deliberately has no dependency on the top-level ``dynashape``
package so a vLLM checkout can use it after the integration installer copies
it into ``vllm.models.deepseek_v4.nvidia``.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor


@lru_cache(maxsize=4)
def _read_profile(path: str) -> dict:
    return json.loads(Path(path).read_text())


def load_normalized_prior(layer_id: int, n_experts: int) -> Tensor | None:
    """Load and normalize a per-layer coverage-game Shapley profile."""
    path = os.getenv("DYNASHAPE_PROFILE")
    if not path:
        return None
    profile = _read_profile(path)
    layers = profile.get("layers")
    if not isinstance(layers, dict) or str(layer_id) not in layers:
        raise ValueError(f"DYNASHAPE_PROFILE has no layer {layer_id}")
    values = torch.tensor(layers[str(layer_id)], dtype=torch.float32)
    if values.shape != (n_experts,):
        raise ValueError(
            f"DYNASHAPE_PROFILE layer {layer_id} has shape {tuple(values.shape)}, "
            f"expected ({n_experts},)"
        )
    if not torch.isfinite(values).all():
        raise ValueError("DYNASHAPE_PROFILE values must be finite")
    centered = values - values.mean()
    scale = centered.square().mean().sqrt().clamp_min(1e-6)
    clip = float(os.getenv("DYNASHAPE_CLIP", "3.0"))
    return (centered / scale).clamp(-clip, clip)


def runtime_parameters() -> tuple[float, float, int]:
    beta = float(os.getenv("DYNASHAPE_BETA", "0"))
    tau = float(os.getenv("DYNASHAPE_TAU", "1"))
    k_min = int(os.getenv("DYNASHAPE_K_MIN", "1"))
    if beta < 0:
        raise ValueError("DYNASHAPE_BETA must be non-negative")
    if not 0 < tau <= 1:
        raise ValueError("DYNASHAPE_TAU must be in (0, 1]")
    if k_min < 1:
        raise ValueError("DYNASHAPE_K_MIN must be positive")
    return beta, tau, k_min


def calibrated_correction_bias(
    correction_bias: Tensor | None,
    normalized_prior: Tensor | None,
    beta: float,
) -> Tensor | None:
    """Add a Shapley prior in DeepSeek's native selection-score domain."""
    if beta == 0:
        return correction_bias
    if normalized_prior is None:
        raise ValueError("DYNASHAPE_BETA is non-zero but no profile is configured")
    prior = normalized_prior
    if correction_bias is None:
        return beta * prior
    return correction_bias + beta * prior.to(
        device=correction_bias.device, dtype=correction_bias.dtype
    )


def apply_variable_k(
    topk_weights: Tensor,
    topk_ids: Tensor,
    *,
    tau: float,
    k_min: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Mask low-mass slots with ``-1`` so MegaMoE physically skips them.

    Surviving weights are re-normalized to the original routed weight sum.
    The fixed tensor width is retained for kernel ABI compatibility, while
    ``-1`` is the padding sentinel already consumed by MegaMoE.
    """
    if topk_weights.shape != topk_ids.shape:
        raise ValueError("topk_weights and topk_ids must have the same shape")
    k_max = topk_weights.shape[-1]
    if not 0 < tau <= 1:
        raise ValueError("tau must be in (0, 1]")
    if not 1 <= k_min <= k_max:
        raise ValueError("k_min must be in [1, k_max]")
    if tau == 1 and k_min == k_max:
        k = torch.full(
            topk_weights.shape[:-1], k_max, dtype=torch.long, device=topk_weights.device
        )
        return topk_weights, topk_ids, k

    weights, order = topk_weights.sort(dim=-1, descending=True)
    ids = topk_ids.gather(-1, order)
    original_mass = weights.sum(dim=-1, keepdim=True)
    threshold = tau * original_mass
    k = (weights.cumsum(dim=-1) < threshold).sum(dim=-1) + 1
    k = k.clamp(min=k_min, max=k_max)
    positions = torch.arange(k_max, device=weights.device)
    positions = positions.view(*([1] * (weights.ndim - 1)), k_max)
    mask = positions < k.unsqueeze(-1)
    selected = weights * mask
    selected_mass = selected.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    selected = selected / selected_mass * original_mass
    ids = ids.masked_fill(~mask, -1)
    return selected, ids, k
