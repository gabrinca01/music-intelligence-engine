# Architecture overview

Music Intelligence Engine is a standalone Python project. It does not import, call, or depend on Spotify, a playlist service, or a language model.

## Five layers

1. **Infrastructure and data.** Audio ingestion, dataset metadata and provenance, local storage abstractions, a model registry, embedding storage interfaces, cache identity, and configuration. There is no database.
2. **Shared audio representation.** Loading, resampling, channel handling, validation, segmentation, a replaceable pretrained encoder interface, embedding extraction, pooling, and representation metadata. MERT-v1-95M is the initial encoder.
3. **Specialised modules.** Similarity is implemented. Mood, genre, energy, rhythm, instrumentation, and vocals expose contracts, capability declarations, and typed results only.
4. **Orchestrator.** Accepts a structured `IntelligenceRequest`, dispatches modules, combines typed results, records unavailable capabilities, applies hard constraints and soft preferences, and returns candidate rankings.
5. **Application interface.** A CLI is implemented. REST and SDK are documented future boundaries. There is no frontend.

## Domain objects

The engine uses explicit types rather than one nullable universal result:

- `AudioTrack`, `AudioReference`, `AudioMetadata`, `AudioSegment`, `AudioRepresentation`
- `IntelligenceRequest`, `IntelligenceResult`, `ModuleCapability`
- `SimilarityResult`, `MoodResult`, `GenreResult`, `EnergyResult`, `RhythmResult`, `InstrumentationResult`, `VocalResult`

Every specialist implements `IntelligenceModule` with `name` and `analyze(track)`.

## Similarity path

```text
local audio file
  -> load / mono / resample to 24 kHz / validate
  -> 5-second windows, overlap 0
  -> encoder window vectors at the declared layer
  -> mean over frames, then mean over windows
  -> L2 normalisation
  -> cosine ranking
```

The default frozen representation is:

- model `m-a-p/MERT-v1-95M`
- revision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`
- layer H2, selected earlier on MagnaTagATune validation
- cosine after L2

Similarity can be called without the orchestrator.

## Replaceability

`AudioEncoder` is the encoder boundary. Similarity consumes `AudioRepresentation` objects. A later encoder can replace MERT without changing the similarity result type, provided it emits a pooled vector and representation metadata.

## What this engine does not claim

The vectors are learned audio representations. They are not mood, genre, or universal musical-similarity labels. Research scores on MagnaTagATune, RWC SSimRWC, FMA, and five-track retrieval remain task-specific. See `docs/research/`.
