"""Mood specialist contract. No mood model is attached yet."""

from __future__ import annotations

from music_intelligence.core.types import AudioTrack, ModuleCapability, MoodResult
from music_intelligence.infrastructure.exceptions import CapabilityUnavailableError

MOOD_UNAVAILABLE_REASON = (
    "Mood prediction is not implemented. The current engine stores audio "
    "representations only and does not attach a mood classifier."
)

MOOD_CAPABILITY = ModuleCapability(
    name="mood",
    available=False,
    result_type="MoodResult",
    description=(
        "Reserved for later mood or theme estimation from audio representations. "
        "Catalog mood tags are metadata, not model outputs."
    ),
    reason=MOOD_UNAVAILABLE_REASON,
)


class MoodModule:
    """Declared mood capability without a backing model."""

    @property
    def name(self) -> str:
        return "mood"

    @property
    def capability(self) -> ModuleCapability:
        return MOOD_CAPABILITY

    def analyze(self, track: AudioTrack) -> MoodResult:
        raise CapabilityUnavailableError(self.name, MOOD_UNAVAILABLE_REASON)
