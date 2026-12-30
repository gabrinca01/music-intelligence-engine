"""Extract embeddings for a local manifest. Does not download audio or weights by default."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from music_intelligence.audio.mert import MertEncoder
from music_intelligence.infrastructure.config import load_config
from music_intelligence.infrastructure.logging import configure_logging
from music_intelligence.infrastructure.pipeline import run_extraction

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract local embeddings with the configured encoder"
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow weight download. Default is local files only.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config.runtime.log_level)
    encoder_config = config.encoder
    if args.allow_download:
        encoder_config = replace(encoder_config, local_files_only=False)
    encoder = MertEncoder(encoder_config, config.runtime.device)
    summary = run_extraction(config, encoder, limit=args.limit, force=args.force)
    print(
        f"selected={summary.selected} succeeded={summary.succeeded} "
        f"failed={summary.failed} skipped={summary.skipped_existing}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
