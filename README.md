# Music Intelligence Engine

Standalone Python engine for audio representation and similarity. It does not import, call, or depend on Spotify. It does not include a frontend or a language model.

The vectors produced here are learned audio representations. They are not predictions of mood, genre, energy, rhythm, instrumentation, or vocals.

## Architecture

The engine has five layers:

1. Infrastructure and data: local audio ingestion, manifests, storage abstractions, model registry, embedding storage, cache identity, configuration. No database.
2. Shared audio representation: load, resample, downmix, validate, window, encode, pool.
3. Specialised modules: similarity is implemented; the other modules are contracts pending models.
4. Orchestrator: structured requests, module dispatch, unavailable capabilities, hard constraints, soft preferences, candidate rankings.
5. Application interface: CLI now; REST and SDK later.

See [docs/architecture/overview.md](docs/architecture/overview.md).

## Frozen similarity representation

- Encoder: `m-a-p/MERT-v1-95M`
- Revision: `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`
- Layer: H2, selected on MagnaTagATune validation
- Windows: 5 seconds, 24 kHz, overlap 0
- Pooling: mean over frames, then mean over windows
- Score: cosine after L2

MERT is replaceable behind `AudioEncoder`. Replacing it does not preserve the historical research scores.

## Setup

Python 3.11 is required.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"
```

The default config loads MERT from local files only. Place a local checkpoint in the Hugging Face cache before running similarity on real audio. Pass `--allow-download` only when you intend to download weights.

Copy `.env.example` to `.env` only if you need the optional variables.

## Similarity usage

Similarity works without the orchestrator:

```python
from pathlib import Path

from music_intelligence.audio.mert import MertEncoder, default_mert_config
from music_intelligence.core.types import AudioReference, AudioTrack
from music_intelligence.infrastructure.config import load_config
from music_intelligence.modules.similarity import SimilarityModule

config = load_config("configs/default.yaml")
encoder = MertEncoder(default_mert_config(local_files_only=True), "cpu")
module = SimilarityModule(encoder, config.audio, config.runtime)
query = AudioTrack("query", AudioReference(Path("query.wav")))
candidates = (
    AudioTrack("a", AudioReference(Path("a.wav"))),
    AudioTrack("b", AudioReference(Path("b.wav"))),
)
result = module.rank(query, candidates)
```

CLI:

```powershell
python -m music_intelligence.api.cli capabilities
python -m music_intelligence.api.cli similar --query query.wav --candidates a.wav b.wav
```

The orchestrator can request other modules. Unavailable modules are reported; they do not return invented labels.

## Research documentation

- [docs/research/mert-baseline.md](docs/research/mert-baseline.md)
- [docs/research/magnatagatune-odd-one-out.md](docs/research/magnatagatune-odd-one-out.md)
- [docs/research/rwc-ssimrwc-pairwise-similarity.md](docs/research/rwc-ssimrwc-pairwise-similarity.md)
- [docs/research/fma-and-cached-retrieval.md](docs/research/fma-and-cached-retrieval.md)
- [docs/research/licensing.md](docs/research/licensing.md)

MagnaTagATune odd-one-out and RWC pairwise similarity are different tasks. Historical MagnaTagATune test accuracy is 35/54. These notes do not claim state of the art or universal musical similarity.

## Other modules

Mood, genre, energy, rhythm, instrumentation, and vocals currently expose contracts, capability declarations, and typed results. They become available only after a model is attached.

## Licensing limits

The root license is undecided and must be confirmed by the owner. This repository has no root `LICENSE` file.

MERT-v1-95M is CC BY-NC 4.0. Dataset licenses are separate. This project claims no commercial rights and does not redistribute audio, datasets, embeddings, or weights.

## Tests

```powershell
pytest
ruff check src tests scripts
```

Unit tests use synthetic WAV files and a fake encoder. They do not download models, datasets, or audio.

Integration tests that need a local MERT checkpoint are marked `integration` and skip when weights or sample audio are absent.
