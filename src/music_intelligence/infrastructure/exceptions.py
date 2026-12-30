"""Domain errors for configuration, audio, encoders, and orchestration."""

from __future__ import annotations


class MusicIntelligenceError(Exception):
    """Base error for this engine."""


class ConfigurationError(MusicIntelligenceError):
    """Raised when a YAML configuration is missing or invalid."""


class ManifestError(MusicIntelligenceError):
    """Raised when a dataset manifest cannot be parsed or validated."""


class DatasetUnavailableError(MusicIntelligenceError):
    """Raised when required local dataset files are absent."""


class AudioProcessingError(MusicIntelligenceError):
    """Raised when one recording cannot be loaded or preprocessed."""

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


class EncoderError(MusicIntelligenceError):
    """Raised when the encoder cannot be loaded or cannot run inference."""


class CapabilityUnavailableError(MusicIntelligenceError):
    """Raised when a specialist module is requested but has no model."""

    def __init__(self, capability: str, reason: str) -> None:
        super().__init__(f"Capability {capability!r} is unavailable: {reason}")
        self.capability = capability
        self.reason = reason


class OrchestrationError(MusicIntelligenceError):
    """Raised when a structured intelligence request cannot be fulfilled."""
