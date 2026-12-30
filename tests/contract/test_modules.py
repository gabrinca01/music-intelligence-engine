from __future__ import annotations

from music_intelligence.core.types import (
    EnergyResult,
    GenreResult,
    InstrumentationResult,
    MoodResult,
    RhythmResult,
    SimilarityResult,
    VocalResult,
)
from music_intelligence.modules.energy.module import EnergyModule
from music_intelligence.modules.genre.module import GenreModule
from music_intelligence.modules.instrumentation.module import InstrumentationModule
from music_intelligence.modules.mood.module import MoodModule
from music_intelligence.modules.rhythm.module import RhythmModule
from music_intelligence.modules.similarity.module import SimilarityModule
from music_intelligence.modules.vocals.module import VocalsModule

RESULT_TYPES = {
    "similarity": SimilarityResult,
    "mood": MoodResult,
    "genre": GenreResult,
    "energy": EnergyResult,
    "rhythm": RhythmResult,
    "instrumentation": InstrumentationResult,
    "vocals": VocalResult,
}


def test_every_specialist_declares_name_capability_and_result_type(
    audio_config,
    runtime_config,
    fake_encoder,
) -> None:
    modules = [
        SimilarityModule(fake_encoder, audio_config, runtime_config),
        MoodModule(),
        GenreModule(),
        EnergyModule(),
        RhythmModule(),
        InstrumentationModule(),
        VocalsModule(),
    ]
    seen_results: set[str] = set()
    for module in modules:
        capability = module.capability
        assert module.name == capability.name
        assert capability.result_type == RESULT_TYPES[module.name].__name__
        assert capability.description
        seen_results.add(capability.result_type)
        if module.name == "similarity":
            assert capability.available is True
        else:
            assert capability.available is False
            assert capability.reason
    assert seen_results == {cls.__name__ for cls in RESULT_TYPES.values()}
    assert len(seen_results) == 7
