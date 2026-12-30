from __future__ import annotations

import numpy as np
from tests.conftest import FakeEncoder

from music_intelligence.audio.encoder import AudioEncoder


def test_fake_encoder_matches_the_encoder_interface() -> None:
    encoder = FakeEncoder(dimension=8)
    assert isinstance(encoder, AudioEncoder)
    windows = [np.ones(24000, dtype=np.float32), np.zeros(24000, dtype=np.float32)]
    encoded = encoder.encode_windows(windows, batch_size=1, valid_samples=[24000, 12000])
    assert len(encoded) == 2
    assert encoded[0].vector.shape == (8,)
    assert encoded[0].layer == "H2"
    assert encoded[0].pooling == "mean_hidden_state"
