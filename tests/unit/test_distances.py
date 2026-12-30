from __future__ import annotations

import numpy as np
import pytest

from music_intelligence.ranking.distances import (
    cosine_similarity,
    l2_normalize,
    rank_candidates,
    rank_gallery,
)


def test_l2_normalize_makes_unit_rows() -> None:
    vectors = np.asarray([[3.0, 4.0], [0.0, 2.0]], dtype=np.float64)
    normalized = l2_normalize(vectors)
    np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), [1.0, 1.0])


def test_l2_normalize_rejects_zero_vectors() -> None:
    with pytest.raises(ValueError, match="zero"):
        l2_normalize(np.asarray([[0.0, 0.0]], dtype=np.float64))


def test_cosine_after_l2_is_one_for_identical_direction() -> None:
    left = np.asarray([2.0, 0.0], dtype=np.float64)
    right = np.asarray([8.0, 0.0], dtype=np.float64)
    assert cosine_similarity(left, right) == pytest.approx(1.0)


def test_rank_candidates_breaks_ties_by_index() -> None:
    scores = np.asarray([0.1, 0.9, 0.9, 0.2], dtype=np.float64)
    ranked = rank_candidates(scores, query_idx=0)
    assert ranked.tolist() == [1, 2, 3]


def test_rank_gallery_orders_by_cosine() -> None:
    query = np.asarray([1.0, 0.0], dtype=np.float64)
    gallery = np.asarray([[0.0, 1.0], [0.9, 0.1], [1.0, 0.0]], dtype=np.float64)
    order, scores = rank_gallery(query, gallery)
    assert order.tolist() == [2, 1, 0]
    assert scores[0] > scores[1] > scores[2]
