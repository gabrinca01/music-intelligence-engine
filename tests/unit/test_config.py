from __future__ import annotations

from pathlib import Path

import pytest

from music_intelligence.core.constants import MERT_MODEL_ID, MERT_REVISION
from music_intelligence.infrastructure.config import load_config
from music_intelligence.infrastructure.exceptions import ConfigurationError

ROOT = Path(__file__).resolve().parents[2]


def test_default_config_pins_mert_h2() -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    assert config.encoder.name == MERT_MODEL_ID
    assert config.encoder.revision == MERT_REVISION
    assert config.encoder.layer == "H2"
    assert config.encoder.local_files_only is True
    assert config.audio.sample_rate == 24000
    assert config.audio.segment_duration_seconds == 5.0


def test_missing_config_fails(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="not found"):
        load_config(tmp_path / "missing.yaml")
