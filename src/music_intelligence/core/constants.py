"""Frozen research constants used by the engine and its documentation.

These values record the representation selected during prior research. They are
not a claim of commercial MERT use, state of the art, or universal similarity.
"""

from __future__ import annotations

MERT_MODEL_ID = "m-a-p/MERT-v1-95M"
MERT_REVISION = "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"
MERT_LICENSE = "CC BY-NC 4.0"
MERT_SAMPLE_RATE = 24000
MERT_HIDDEN_SIZE = 768
MERT_LAYER_COUNT = 13
MERT_WINDOW_SECONDS = 5.0
MERT_WINDOW_OVERLAP_SECONDS = 0.0
MERT_FEATURE_RATE_HZ = 75
MERT_EXPECTED_FRAMES_PER_WINDOW = 374

# H2 was selected on MagnaTagATune validation. It was not selected on RWC.
SIMILARITY_LAYER_INDEX = 2
SIMILARITY_LAYER_NAME = "H2"
SIMILARITY_METRIC = "cosine_after_l2"
SIMILARITY_POOLING = "mean_over_frames_then_mean_over_windows"

# Declared evaluation excerpt used by MagnaTagATune-adjacent and RWC scoring.
EVALUATION_EXCERPT_SECONDS = 30.0
EVALUATION_WINDOW_COUNT = 6
EVALUATION_SAMPLE_COUNT = int(EVALUATION_EXCERPT_SECONDS * MERT_SAMPLE_RATE)

LAYER_NAMES = tuple(f"H{index}" for index in range(MERT_LAYER_COUNT))
