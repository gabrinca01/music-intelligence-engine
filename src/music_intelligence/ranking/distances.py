"""Cosine, L2, and ranking helpers used by similarity and retrieval."""

from __future__ import annotations

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[np.newaxis, :]
        squeeze = True
    elif matrix.ndim == 2:
        squeeze = False
    else:
        raise ValueError("Expected a 1-d or 2-d array of vectors")
    if not np.isfinite(matrix).all():
        raise ValueError("Cannot L2-normalize a non-finite vector")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cannot L2-normalize a zero vector")
    normalized = matrix / norms
    return normalized[0] if squeeze else normalized


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Cosine after L2. Higher is closer."""
    pair = l2_normalize(np.stack([np.asarray(left), np.asarray(right)], axis=0))
    return float(pair[0] @ pair[1])


def cosine_scores(vectors: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity. Higher is closer."""
    matrix = np.asarray(vectors, dtype=np.float64)
    normalized = l2_normalize(matrix)
    return normalized @ normalized.T


def rank_candidates(scores: np.ndarray, query_idx: int | None = None) -> np.ndarray:
    """Rank indices by descending score, then by ascending index.

    When ``query_idx`` is given, that index is excluded from the ranking.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Expected a 1-d score vector")
    n = values.shape[0]
    if query_idx is None:
        candidates = np.arange(n, dtype=np.int64)
    else:
        if query_idx < 0 or query_idx >= n:
            raise ValueError("query_idx is out of range")
        candidates = np.array([idx for idx in range(n) if idx != query_idx], dtype=np.int64)
    order = np.lexsort((candidates, -values[candidates]))
    return candidates[order]


def rank_gallery(query: np.ndarray, gallery: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return gallery indices and cosine scores ranked against one query."""
    query_vec = np.asarray(query, dtype=np.float64)
    gallery_matrix = np.asarray(gallery, dtype=np.float64)
    if gallery_matrix.ndim != 2:
        raise ValueError("Expected a 2-d gallery of vectors")
    query_norm = l2_normalize(query_vec)
    gallery_norm = l2_normalize(gallery_matrix)
    scores = gallery_norm @ query_norm
    order = rank_candidates(scores)
    return order, scores[order]
