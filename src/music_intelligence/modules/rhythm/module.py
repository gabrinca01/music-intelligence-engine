"""Rhythm specialist contract. No rhythm model is attached yet."""

from __future__ import annotations

from music_intelligence.core.types import AudioTrack, ModuleCapability, RhythmResult
from music_intelligence.infrastructure.exceptions import CapabilityUnavailableError

RHYTHM_UNAVAILABLE_REASON = (
    "Rhythm analysis is not implemented. Tempo and meter are not estimated "
    "by the current representation pipeline."
)

RHYTHM_CAPABILITY = ModuleCapability(
    name="rhythm",
    available=False,
    result_type="RhythmResult",
    description="Reserved for later tempo, meter, and rhythmic-pattern estimation.",
    reason=RHYTHM_UNAVAILABLE_REASON,
)


class RhythmModule:
    """Declared rhythm capability without a backing model."""

    @property
    def name(self) -> str:
        return "rhythm"

    @property
    def capability(self) -> ModuleCapability:
        return RHYTHM_CAPABILITY

    def analyze(self, track: AudioTrack) -> RhythmResult:
        raise CapabilityUnavailableError(self.name, RHYTHM_UNAVAILABLE_REASON)
