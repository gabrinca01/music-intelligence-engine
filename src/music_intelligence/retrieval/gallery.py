"""In-memory candidate gallery for similarity retrieval."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from music_intelligence.core.types import AudioRepresentation, RankedCandidate
from music_intelligence.ranking.distances import rank_gallery


@dataclass(frozen=True)
class GalleryItem:
    track_id: str
    representation: AudioRepresentation


class RepresentationGallery:
    """Hold candidate representations and rank them against a query."""

    def __init__(self, items: tuple[GalleryItem, ...] = ()) -> None:
        self._items = items

    @property
    def items(self) -> tuple[GalleryItem, ...]:
        return self._items

    def rank(
        self,
        query: AudioRepresentation,
        *,
        exclude_query_id: bool = True,
        top_k: int | None = None,
    ) -> tuple[RankedCandidate, ...]:
        selected = [
            item
            for item in self._items
            if not (exclude_query_id and item.track_id == query.track_id)
        ]
        if not selected:
            return ()
        matrix = np.stack([item.representation.vector for item in selected], axis=0)
        order, scores = rank_gallery(query.vector, matrix)
        ranked = [
            RankedCandidate(
                track_id=selected[int(index)].track_id,
                score=float(score),
                rank=rank,
            )
            for rank, (index, score) in enumerate(zip(order, scores, strict=True), start=1)
        ]
        if top_k is not None:
            if top_k < 1:
                raise ValueError("top_k must be at least 1")
            ranked = ranked[:top_k]
        return tuple(ranked)
