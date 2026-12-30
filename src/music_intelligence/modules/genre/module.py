"""Genre specialist contract. No genre model is attached yet."""

from __future__ import annotations

from music_intelligence.core.types import AudioTrack, GenreResult, ModuleCapability
from music_intelligence.infrastructure.exceptions import CapabilityUnavailableError

GENRE_UNAVAILABLE_REASON = (
    "Genre prediction is not implemented. FMA genre hits in earlier research "
    "were catalog-label probes, not a genre classifier in this engine."
)

GENRE_CAPABILITY = ModuleCapability(
    name="genre",
    available=False,
    result_type="GenreResult",
    description=(
        "Reserved for later genre estimation. Catalog genre labels remain "
        "metadata and are not treated as model predictions."
    ),
    reason=GENRE_UNAVAILABLE_REASON,
)


class GenreModule:
    """Declared genre capability without a backing model."""

    @property
    def name(self) -> str:
        return "genre"

    @property
    def capability(self) -> ModuleCapability:
        return GENRE_CAPABILITY

    def analyze(self, track: AudioTrack) -> GenreResult:
        raise CapabilityUnavailableError(self.name, GENRE_UNAVAILABLE_REASON)
