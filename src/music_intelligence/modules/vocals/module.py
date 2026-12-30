"""Vocal specialist contract. No vocal model is attached yet."""

from __future__ import annotations

from music_intelligence.core.types import AudioTrack, ModuleCapability, VocalResult
from music_intelligence.infrastructure.exceptions import CapabilityUnavailableError

VOCALS_UNAVAILABLE_REASON = (
    "Vocal analysis is not implemented. Vocal presence and style are not "
    "predicted by the current representation pipeline."
)

VOCALS_CAPABILITY = ModuleCapability(
    name="vocals",
    available=False,
    result_type="VocalResult",
    description="Reserved for later vocal presence and style estimation.",
    reason=VOCALS_UNAVAILABLE_REASON,
)


class VocalsModule:
    """Declared vocal capability without a backing model."""

    @property
    def name(self) -> str:
        return "vocals"

    @property
    def capability(self) -> ModuleCapability:
        return VOCALS_CAPABILITY

    def analyze(self, track: AudioTrack) -> VocalResult:
        raise CapabilityUnavailableError(self.name, VOCALS_UNAVAILABLE_REASON)
