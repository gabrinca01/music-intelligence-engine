"""Energy specialist contract. No energy model is attached yet."""

from __future__ import annotations

from music_intelligence.core.types import AudioTrack, EnergyResult, ModuleCapability
from music_intelligence.infrastructure.exceptions import CapabilityUnavailableError

ENERGY_UNAVAILABLE_REASON = (
    "Energy estimation is not implemented. Loudness or arousal labels are not "
    "predicted from the current representation pipeline."
)

ENERGY_CAPABILITY = ModuleCapability(
    name="energy",
    available=False,
    result_type="EnergyResult",
    description="Reserved for later energy or intensity estimation from audio.",
    reason=ENERGY_UNAVAILABLE_REASON,
)


class EnergyModule:
    """Declared energy capability without a backing model."""

    @property
    def name(self) -> str:
        return "energy"

    @property
    def capability(self) -> ModuleCapability:
        return ENERGY_CAPABILITY

    def analyze(self, track: AudioTrack) -> EnergyResult:
        raise CapabilityUnavailableError(self.name, ENERGY_UNAVAILABLE_REASON)
