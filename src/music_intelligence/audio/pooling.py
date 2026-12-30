"""Pooling for encoder window representations.

Mean pooling over time, then an equal-weight mean over windows, is the frozen
research baseline. Duration-weighted window averaging is not applied.
"""

from __future__ import annotations

import numpy as np
import torch

POOLING_STRATEGY = "mean_hidden_state"
LAST_LAYER_POOLING = "mean_last_hidden_state"


def mean_pool_time(hidden_states: torch.Tensor, valid_frames: int | None = None) -> np.ndarray:
    """Mean-pool ``(batch, time, dim)`` hidden states over the time axis."""
    if hidden_states.ndim != 3:
        raise ValueError("Expected hidden states shaped (batch, time, dim)")
    if valid_frames is not None:
        frames = max(1, min(valid_frames, hidden_states.shape[1]))
        hidden_states = hidden_states[:, :frames, :]
    pooled = hidden_states.mean(dim=1)
    return pooled.detach().cpu().numpy().astype(np.float32)


def mean_pool_frames(frames: np.ndarray) -> np.ndarray:
    """Mean-pool ``(time, dim)`` or ``(batch, time, dim)`` over time."""
    array = np.asarray(frames, dtype=np.float32)
    if array.ndim == 2:
        return array.mean(axis=0)
    if array.ndim == 3:
        return array.mean(axis=1)
    raise ValueError("Expected frames shaped (time, dim) or (batch, time, dim)")


def mean_pool_windows(vectors: list[np.ndarray]) -> np.ndarray:
    """Average window vectors into one recording vector.

    Each window has equal weight, including a padded final window.
    """
    if not vectors:
        raise ValueError("Cannot pool an empty list of window embeddings")
    stacked = np.stack(vectors, axis=0)
    return stacked.mean(axis=0).astype(np.float32)
