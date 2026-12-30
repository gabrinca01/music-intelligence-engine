"""MERT-v1-95M encoder.

Verified requirements from the published model card, ``config.json``, and
``preprocessor_config.json``:

- sample rate: 24000 Hz
- pre-training context: 5 seconds
- hidden size: 768
- transformer layers: 12, plus the frontend state, so hidden states have 13 layers
- feature rate: 75 Hz
- loading requires ``trust_remote_code=True``
- the feature extractor, not this pipeline, applies waveform normalisation

MERT is an audio representation model. It does not produce text embeddings.
The published license is CC BY-NC 4.0. This engine does not claim commercial use.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from transformers import AutoModel, Wav2Vec2FeatureExtractor

from music_intelligence.audio.encoder import AudioEncoder, WindowEmbedding
from music_intelligence.audio.layers import LayerHookExtractor, layer_index
from music_intelligence.audio.pooling import LAST_LAYER_POOLING, POOLING_STRATEGY, mean_pool_time
from music_intelligence.core.constants import (
    MERT_HIDDEN_SIZE,
    MERT_MODEL_ID,
    MERT_REVISION,
    MERT_SAMPLE_RATE,
    SIMILARITY_LAYER_NAME,
)
from music_intelligence.infrastructure.config_models import EncoderConfig
from music_intelligence.infrastructure.device import resolve_device
from music_intelligence.infrastructure.exceptions import EncoderError

logger = logging.getLogger(__name__)


class MertEncoder(AudioEncoder):
    """Frozen MERT encoder that pools one declared layer, defaulting to H2."""

    def __init__(
        self,
        config: EncoderConfig,
        device: str,
        *,
        model: torch.nn.Module | None = None,
        processor: Wav2Vec2FeatureExtractor | None = None,
    ) -> None:
        if config.pooling not in {POOLING_STRATEGY, LAST_LAYER_POOLING}:
            raise EncoderError(f"Unsupported pooling strategy: {config.pooling}")
        self._config = config
        self._device = resolve_device(device)
        self._processor = processor
        self._model = model
        if config.layer == "last" or config.pooling == LAST_LAYER_POOLING:
            self._layer_name = "H12"
        else:
            self._layer_name = config.layer
        if self._model is None or self._processor is None:
            self._load()
        assert self._model is not None
        assert self._processor is not None
        self._model.to(self._device)
        self._model.eval()
        self._resolved_revision = _resolved_revision(self._model, self._config.revision)
        self._extractor = LayerHookExtractor(self._model)
        self._validate_loaded_model()

    @property
    def name(self) -> str:
        return self._config.name

    @property
    def revision(self) -> str:
        return self._resolved_revision

    @property
    def requested_revision(self) -> str:
        return self._config.revision

    @property
    def device(self) -> str:
        return self._device.type

    @property
    def sample_rate(self) -> int:
        assert self._processor is not None
        return int(self._processor.sampling_rate)

    @property
    def embedding_dimension(self) -> int:
        return MERT_HIDDEN_SIZE

    @property
    def pooling(self) -> str:
        return self._config.pooling

    @property
    def layer(self) -> str:
        return self._layer_name

    def encode_windows(
        self,
        windows: list[np.ndarray],
        batch_size: int,
        valid_samples: list[int] | None = None,
    ) -> list[WindowEmbedding]:
        if batch_size < 1:
            raise EncoderError("batch_size must be at least 1")
        if not windows:
            return []
        lengths = valid_samples or [int(window.shape[0]) for window in windows]
        if len(lengths) != len(windows):
            raise EncoderError("valid_samples must match the number of windows")
        outputs: list[WindowEmbedding] = []
        for start in range(0, len(windows), batch_size):
            batch = windows[start : start + batch_size]
            batch_lengths = lengths[start : start + batch_size]
            outputs.extend(self._encode_batch(batch, batch_lengths))
        return outputs

    def _load(self) -> None:
        logger.info(
            "Loading encoder name=%s revision=%s local_files_only=%s",
            self._config.name,
            self._config.revision,
            self._config.local_files_only,
        )
        try:
            self._processor = Wav2Vec2FeatureExtractor.from_pretrained(
                self._config.name,
                revision=self._config.revision,
                trust_remote_code=self._config.trust_remote_code,
                local_files_only=self._config.local_files_only,
            )
            self._model = AutoModel.from_pretrained(
                self._config.name,
                revision=self._config.revision,
                trust_remote_code=self._config.trust_remote_code,
                local_files_only=self._config.local_files_only,
            )
        except Exception as exc:
            raise EncoderError(
                f"Could not load encoder {self._config.name}@{self._config.revision}: {exc}"
            ) from exc

    def _validate_loaded_model(self) -> None:
        assert self._processor is not None
        assert self._model is not None
        if int(self._processor.sampling_rate) != MERT_SAMPLE_RATE:
            raise EncoderError(
                "Encoder sample rate is "
                f"{self._processor.sampling_rate}, expected {MERT_SAMPLE_RATE}"
            )
        hidden = getattr(self._model.config, "hidden_size", None)
        if hidden != MERT_HIDDEN_SIZE:
            raise EncoderError(f"Encoder hidden size is {hidden}, expected {MERT_HIDDEN_SIZE}")
        model_rate = getattr(self._model.config, "sample_rate", None)
        if model_rate not in (None, MERT_SAMPLE_RATE):
            raise EncoderError(
                f"Encoder config sample rate is {model_rate}, expected {MERT_SAMPLE_RATE}"
            )

    def _encode_batch(
        self,
        windows: list[np.ndarray],
        valid_samples: list[int],
    ) -> list[WindowEmbedding]:
        assert self._processor is not None
        assert self._model is not None
        selected = layer_index(self._layer_name)
        embeddings: list[WindowEmbedding] = []
        for window, valid in zip(windows, valid_samples, strict=True):
            inputs = self._processor(
                window,
                sampling_rate=self.sample_rate,
                return_tensors="pt",
            )
            model_inputs = {key: value.to(self._device) for key, value in inputs.items()}
            try:
                frames = self._extractor.encode(model_inputs)
            except Exception as exc:
                raise EncoderError(f"Encoder inference failed: {exc}") from exc
            hidden = torch.from_numpy(frames[selected][np.newaxis, ...])
            valid_frames = _valid_frame_count(self._model, valid, int(hidden.shape[1]))
            vector = mean_pool_time(hidden, valid_frames=valid_frames)[0]
            embeddings.append(
                WindowEmbedding(vector=vector, pooling=self.pooling, layer=self.layer)
            )
        return embeddings


def default_mert_config(*, local_files_only: bool = True) -> EncoderConfig:
    return EncoderConfig(
        name=MERT_MODEL_ID,
        revision=MERT_REVISION,
        trust_remote_code=True,
        pooling=POOLING_STRATEGY,
        layer=SIMILARITY_LAYER_NAME,
        local_files_only=local_files_only,
    )


def _resolved_revision(model: torch.nn.Module, requested: str) -> str:
    """Return the checkpoint SHA recorded by the loaded model when present."""
    config = getattr(model, "config", None)
    commit = getattr(config, "_commit_hash", None)
    if isinstance(commit, str) and commit.strip():
        return commit.strip()
    return requested


def _valid_frame_count(model: torch.nn.Module, valid_samples: int, frame_count: int) -> int:
    getter = getattr(model, "_get_feat_extract_output_lengths", None)
    if callable(getter):
        length = int(getter(torch.tensor([valid_samples])).item())
        return max(1, min(length, frame_count))
    return frame_count
