"""Reusable scoring helpers preserved from the research record.

These functions score frozen representations. They are not the product API and
they do not download datasets or regenerate embeddings.
"""

from __future__ import annotations

import numpy as np

from music_intelligence.ranking.distances import cosine_similarity, l2_normalize

CHANCE_ODD_ONE_OUT = 1.0 / 3.0


def pairwise_cosine(left: np.ndarray, right: np.ndarray) -> float:
    return cosine_similarity(left, right)


def predict_odd_clip(clip_ids: tuple[str, str, str], vectors: dict[str, np.ndarray]) -> str:
    """Predict the odd clip as the one excluded from the most similar pair.

    Pair ties break to the lexicographically smallest excluded clip id.
    """
    pairs = (
        (clip_ids[0], clip_ids[1], clip_ids[2]),
        (clip_ids[0], clip_ids[2], clip_ids[1]),
        (clip_ids[1], clip_ids[2], clip_ids[0]),
    )
    scored = [(pairwise_cosine(vectors[left], vectors[right]), odd) for left, right, odd in pairs]
    best = max(score for score, _odd in scored)
    candidates = sorted(odd for score, odd in scored if score == best)
    return candidates[0]


def rankdata_average(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("Ranks require a 1-d array")
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(array.shape[0], dtype=np.float64)
    sorted_values = array[order]
    n = array.shape[0]
    start = 0
    while start < n:
        end = start
        while end + 1 < n and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        average = 0.5 * (start + end) + 1.0
        ranks[order[start : end + 1]] = average
        start = end + 1
    return ranks


def spearman_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_ranks = rankdata_average(np.asarray(left, dtype=np.float64))
    right_ranks = rankdata_average(np.asarray(right, dtype=np.float64))
    left_centered = left_ranks - left_ranks.mean()
    right_centered = right_ranks - right_ranks.mean()
    denom = float(np.linalg.norm(left_centered) * np.linalg.norm(right_centered))
    if denom == 0:
        raise ValueError("Spearman correlation is undefined for a constant ranking")
    return float(left_centered @ right_centered / denom)


def pearson_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_vec = np.asarray(left, dtype=np.float64)
    right_vec = np.asarray(right, dtype=np.float64)
    left_centered = left_vec - left_vec.mean()
    right_centered = right_vec - right_vec.mean()
    denom = float(np.linalg.norm(left_centered) * np.linalg.norm(right_centered))
    if denom == 0:
        raise ValueError("Pearson correlation is undefined for a constant series")
    return float(left_centered @ right_centered / denom)


def l2_rows(vectors: np.ndarray) -> np.ndarray:
    return np.asarray(l2_normalize(vectors), dtype=np.float64)
