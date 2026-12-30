"""Similarity specialist. Works without the orchestrator."""

from __future__ import annotations

from music_intelligence.audio.encoder import AudioEncoder
from music_intelligence.audio.representation import extract_representation
from music_intelligence.core.constants import SIMILARITY_METRIC
from music_intelligence.core.types import (
    AudioRepresentation,
    AudioTrack,
    ModuleCapability,
    SimilarityResult,
)
from music_intelligence.infrastructure.config_models import AudioConfig, RuntimeConfig
from music_intelligence.ranking.distances import cosine_similarity
from music_intelligence.retrieval.gallery import GalleryItem, RepresentationGallery

SIMILARITY_CAPABILITY = ModuleCapability(
    name="similarity",
    available=True,
    result_type="SimilarityResult",
    description=(
        "Ranks candidate tracks by cosine similarity after L2 normalisation of "
        "frozen encoder representations. The default representation is MERT H2."
    ),
)


class SimilarityModule:
    """Compare and rank tracks from encoder representations."""

    def __init__(
        self,
        encoder: AudioEncoder,
        audio_config: AudioConfig,
        runtime: RuntimeConfig,
        *,
        gallery: tuple[AudioTrack, ...] = (),
    ) -> None:
        self._encoder = encoder
        self._audio_config = audio_config
        self._runtime = runtime
        self._gallery = gallery
        self._cache: dict[str, AudioRepresentation] = {}

    @property
    def name(self) -> str:
        return "similarity"

    @property
    def capability(self) -> ModuleCapability:
        return SIMILARITY_CAPABILITY

    def represent(self, track: AudioTrack) -> AudioRepresentation:
        cached = self._cache.get(track.track_id)
        if cached is not None:
            return cached
        representation = extract_representation(
            track,
            self._encoder,
            self._audio_config,
            self._runtime,
        )
        self._cache[track.track_id] = representation
        return representation

    def compare(self, left: AudioTrack, right: AudioTrack) -> float:
        """Return cosine-after-L2 similarity between two tracks."""
        return cosine_similarity(self.represent(left).vector, self.represent(right).vector)

    def compare_representations(
        self,
        left: AudioRepresentation,
        right: AudioRepresentation,
    ) -> float:
        return cosine_similarity(left.vector, right.vector)

    def rank(
        self,
        query: AudioTrack,
        candidates: tuple[AudioTrack, ...] | list[AudioTrack],
        *,
        top_k: int | None = None,
    ) -> SimilarityResult:
        query_representation = self.represent(query)
        gallery = RepresentationGallery(
            tuple(
                GalleryItem(track_id=candidate.track_id, representation=self.represent(candidate))
                for candidate in candidates
            )
        )
        ranked = gallery.rank(query_representation, top_k=top_k)
        metadata = query_representation.metadata
        return SimilarityResult(
            query_track_id=query.track_id,
            metric=SIMILARITY_METRIC,
            layer=metadata.layer,
            encoder_name=metadata.encoder_name,
            encoder_revision=metadata.encoder_revision,
            pooling=metadata.pooling,
            candidates=ranked,
            query_vector_dimension=metadata.embedding_dimension,
            notes=(
                "Scores are cosine similarities of frozen audio representations.",
                "They are not a claim of universal musical similarity.",
            ),
        )

    def analyze(self, track: AudioTrack) -> SimilarityResult:
        """Rank the bound gallery, or return an empty ranking if none is bound."""
        return self.rank(track, self._gallery)
