# Research notes

This directory holds research context that is not the product API.

Reusable scoring helpers live in `src/music_intelligence/research/`. They cover cosine after L2, odd-one-out prediction, and rank correlations used by the historical evaluations.

Dataset-specific MagnaTagATune, RWC, and FMA runners were not migrated as application commands. Their findings are documented under `docs/research/`.

This project does not store audio, datasets, embeddings, caches, or model weights. It does not regenerate historical embeddings.
