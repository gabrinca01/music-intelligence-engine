"""Specialist modules and their capability declarations."""

from music_intelligence.modules.energy import ENERGY_CAPABILITY, EnergyModule
from music_intelligence.modules.genre import GENRE_CAPABILITY, GenreModule
from music_intelligence.modules.instrumentation import (
    INSTRUMENTATION_CAPABILITY,
    InstrumentationModule,
)
from music_intelligence.modules.mood import MOOD_CAPABILITY, MoodModule
from music_intelligence.modules.rhythm import RHYTHM_CAPABILITY, RhythmModule
from music_intelligence.modules.similarity import SIMILARITY_CAPABILITY, SimilarityModule
from music_intelligence.modules.vocals import VOCALS_CAPABILITY, VocalsModule

__all__ = [
    "ENERGY_CAPABILITY",
    "GENRE_CAPABILITY",
    "INSTRUMENTATION_CAPABILITY",
    "MOOD_CAPABILITY",
    "RHYTHM_CAPABILITY",
    "SIMILARITY_CAPABILITY",
    "VOCALS_CAPABILITY",
    "EnergyModule",
    "GenreModule",
    "InstrumentationModule",
    "MoodModule",
    "RhythmModule",
    "SimilarityModule",
    "VocalsModule",
]
