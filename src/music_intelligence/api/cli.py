"""Command-line interface for local similarity and capability inspection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from music_intelligence.audio.mert import MertEncoder
from music_intelligence.core.types import (
    AudioMetadata,
    AudioReference,
    AudioTrack,
    IntelligenceRequest,
)
from music_intelligence.infrastructure.config import load_config
from music_intelligence.infrastructure.logging import configure_logging
from music_intelligence.modules.similarity.module import SimilarityModule
from music_intelligence.orchestration.orchestrator import Orchestrator, default_modules

ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="music-intelligence",
        description="Standalone music intelligence engine. No Spotify integration.",
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("MUSIC_INTELLIGENCE_CONFIG", str(ROOT / "configs" / "default.yaml")),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    similar = sub.add_parser("similar", help="Rank local candidate files against a query file")
    similar.add_argument("--query", required=True, help="Path to the query audio file")
    similar.add_argument("--candidates", nargs="+", required=True, help="Candidate audio files")
    similar.add_argument("--top-k", type=int, default=None)
    similar.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow the encoder loader to download weights. Default is local files only.",
    )

    sub.add_parser("capabilities", help="Print declared module capabilities")
    analyze = sub.add_parser("analyze", help="Run a structured request against local files")
    analyze.add_argument("--query", required=True)
    analyze.add_argument("--candidates", nargs="*", default=[])
    analyze.add_argument("--modules", default="similarity,mood,genre")
    analyze.add_argument("--allow-download", action="store_true")

    args = parser.parse_args(argv)
    config = load_config(args.config)
    configure_logging(config.runtime.log_level)

    if args.command == "capabilities":
        similarity = SimilarityModule(_unavailable_encoder_stub(), config.audio, config.runtime)
        orchestrator = Orchestrator(default_modules(similarity))
        payload = {
            name: {
                "available": capability.available,
                "result_type": capability.result_type,
                "description": capability.description,
                "reason": capability.reason,
            }
            for name, capability in orchestrator.capabilities().items()
        }
        print(json.dumps(payload, indent=2))
        return 0

    encoder_config = config.encoder
    if getattr(args, "allow_download", False):
        from dataclasses import replace

        encoder_config = replace(encoder_config, local_files_only=False)
    encoder = MertEncoder(encoder_config, config.runtime.device)
    similarity = SimilarityModule(encoder, config.audio, config.runtime)
    orchestrator = Orchestrator(default_modules(similarity))

    query = _track_from_path(args.query)
    candidates = tuple(_track_from_path(path) for path in args.candidates)
    modules = ("similarity",) if args.command == "similar" else tuple(
        item.strip() for item in args.modules.split(",") if item.strip()
    )
    result = orchestrator.run(
        IntelligenceRequest(
            query=query,
            modules=modules,
            candidates=candidates,
            top_k=getattr(args, "top_k", None),
        )
    )
    print(json.dumps(_result_payload(result), indent=2))
    return 0


def _track_from_path(path: str) -> AudioTrack:
    resolved = Path(path)
    return AudioTrack(
        track_id=resolved.stem,
        reference=AudioReference(path=resolved),
        metadata=AudioMetadata(title=resolved.stem),
    )


def _result_payload(result: object) -> dict[str, object]:
    from music_intelligence.core.types import IntelligenceResult

    assert isinstance(result, IntelligenceResult)
    payload: dict[str, object] = {
        "query_track_id": result.query_track_id,
        "unavailable": [
            {"name": item.name, "reason": item.reason} for item in result.unavailable
        ],
        "ranking": [
            {"track_id": item.track_id, "score": item.score, "rank": item.rank}
            for item in result.ranking
        ],
        "notes": list(result.notes),
    }
    if result.similarity is not None:
        payload["similarity"] = {
            "metric": result.similarity.metric,
            "layer": result.similarity.layer,
            "encoder_name": result.similarity.encoder_name,
            "encoder_revision": result.similarity.encoder_revision,
            "pooling": result.similarity.pooling,
        }
    return payload


class _UnavailableEncoderStub:
    name = "unloaded"
    revision = "unloaded"
    sample_rate = 24000
    embedding_dimension = 768
    pooling = "mean_hidden_state"
    layer = "H2"

    def encode_windows(self, windows, batch_size, valid_samples=None):
        raise RuntimeError("capabilities does not load an encoder")


def _unavailable_encoder_stub() -> _UnavailableEncoderStub:
    return _UnavailableEncoderStub()


if __name__ == "__main__":
    raise SystemExit(main())
