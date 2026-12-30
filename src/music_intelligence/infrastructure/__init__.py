"""Configuration, storage, hashing, device, logging, and model registry."""

from music_intelligence.infrastructure.cache import CacheIdentity, cache_fingerprint
from music_intelligence.infrastructure.config import load_config
from music_intelligence.infrastructure.config_models import EngineConfig
from music_intelligence.infrastructure.exceptions import (
    AudioProcessingError,
    CapabilityUnavailableError,
    ConfigurationError,
    EncoderError,
    MusicIntelligenceError,
)
from music_intelligence.infrastructure.registry import ModelRegistry, RegisteredModel
from music_intelligence.infrastructure.store import EmbeddingStore

__all__ = [
    "AudioProcessingError",
    "CacheIdentity",
    "CapabilityUnavailableError",
    "ConfigurationError",
    "EmbeddingStore",
    "EncoderError",
    "EngineConfig",
    "ModelRegistry",
    "MusicIntelligenceError",
    "RegisteredModel",
    "cache_fingerprint",
    "load_config",
]
