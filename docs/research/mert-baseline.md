# MERT baseline: layers, pooling, and five-track retrieval

This note records the representation exploration that preceded the human-similarity evaluations. It is a research record, not a product claim.

## Setup

The historical notebook and the later recovery path used frozen `m-a-p/MERT-v1-95M`. The engine pins revision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`. MERT returns 13 representations, named H0–H12: the convolutional frontend state plus 12 transformer layers. Hidden size is 768. Input is 24 kHz. The pre-training context is 5 seconds.

The notebook used five relative 5-second excerpts per track at positions 0.1, 0.3, 0.5, 0.7, and 0.9, with start time `position * (duration - 5)`. Pooling was a mean over time frames.

## H0–H12 exploration

Layer-separation on the five-track recovery set compared mean within-track cosine with mean between-track cosine. Historical notebook gaps, recorded as reference numbers rather than a new extraction, were largest at H2:

| Layer | Within | Between | Gap |
| --- | ---: | ---: | ---: |
| H0 | 0.9149 | 0.8226 | 0.0922 |
| H2 | 0.8698 | 0.7203 | 0.1495 |
| H9 | 0.9045 | 0.8021 | 0.1024 |
| H12 | 0.8928 | 0.8153 | 0.0775 |

Same-recording retrieval on that five-track layout used Precision@4 and MRR. Historical retrieval:

| Layer | Precision@4 | Recall@4 | MRR |
| --- | ---: | ---: | ---: |
| H2 | 0.87 | 0.87 | 1.00 |
| H9 | 0.85 | 0.85 | 1.00 |
| H12 | 0.78 | 0.78 | 1.00 |

These scores identify other excerpts of the same recording. They are not human musical-similarity results.

## Pooling

The frozen evaluation pooling is mean over frames, then an equal-weight mean over windows. Mean pooling discards within-window time order. Duration-weighted window averaging was left as a separate experiment and is not the engine default.

Later cache-only comparisons also scored max, std, and mean+std pooling. Those rows remain five-track source-track identification. They did not replace the mean-pooling baseline used for MagnaTagATune and RWC.

## Why H2 was later frozen

H2 had the largest historical within-versus-between gap on the five-track set and the strongest historical Precision@4 among the reported layers. MagnaTagATune later selected H2 on validation among H0–H12, with ties broken to the lowest layer index. RWC then reused that frozen H2 choice without retuning.

H2 is a research selection for these evaluations. It is not a claim that H2 is the best layer for every later task.

## Five-track limitations

- The gallery contains five tracks and five excerpts per track.
- Precision@4 chance on that layout is `4/24`.
- Track-level bootstrap intervals with five tracks are coarse. More bootstrap draws do not increase the sample.
- Perfect or near-perfect MRR on same-recording retrieval does not establish musical similarity between different songs.
- The original notebook revision was not pinned. Later recovery and evaluation pinned `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`.

## License

MERT-v1-95M is published under CC BY-NC 4.0. This record does not claim commercial use.
