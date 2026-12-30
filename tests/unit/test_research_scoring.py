from __future__ import annotations

import numpy as np
import pytest

from music_intelligence.research.scoring import predict_odd_clip, spearman_correlation


def test_odd_one_out_selects_the_isolated_clip() -> None:
    vectors = {
        "a": np.asarray([1.0, 0.0], dtype=np.float64),
        "b": np.asarray([0.99, 0.01], dtype=np.float64),
        "c": np.asarray([0.0, 1.0], dtype=np.float64),
    }
    assert predict_odd_clip(("a", "b", "c"), vectors) == "c"


def test_spearman_is_one_for_identical_ranks() -> None:
    values = np.asarray([0.1, 0.4, 0.2, 0.8], dtype=np.float64)
    assert spearman_correlation(values, values) == pytest.approx(1.0)
