"""Instrumentation specialist contract. No instrumentation model is attached yet."""

from __future__ import annotations

from music_intelligence.core.types import AudioTrack, InstrumentationResult, ModuleCapability
from music_intelligence.infrastructure.exceptions import CapabilityUnavailableError

INSTRUMENTATION_UNAVAILABLE_REASON = (
    "Instrumentation recognition is not implemented. Instrument tags in "
    "manifests remain metadata, not model outputs."
)

INSTRUMENTATION_CAPABILITY = ModuleCapability(
    name="instrumentation",
    available=False,
    result_type="InstrumentationResult",
    description="Reserved for later instrument recognition from audio representations.",
    reason=INSTRUMENTATION_UNAVAILABLE_REASON,
)


class InstrumentationModule:
    """Declared instrumentation capability without a backing model."""

    @property
    def name(self) -> str:
        return "instrumentation"

    @property
    def capability(self) -> ModuleCapability:
        return INSTRUMENTATION_CAPABILITY

    def analyze(self, track: AudioTrack) -> InstrumentationResult:
        raise CapabilityUnavailableError(self.name, INSTRUMENTATION_UNAVAILABLE_REASON)
