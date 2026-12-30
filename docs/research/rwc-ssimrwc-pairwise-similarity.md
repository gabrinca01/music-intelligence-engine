# RWC SSimRWC pairwise similarity transfer

This note records the frozen H2 transfer score against RWC SSimRWC human similar-vote proportions. It is an independent pairwise evaluation of a representation selected on MagnaTagATune. It is not a replication of the MagnaTagATune odd-one-out task.

## Question

Does frozen H2 cosine assign higher similarity to RWC song pairs that human listeners judge as more similar?

## Frozen setup

- Encoder: `m-a-p/MERT-v1-95M`, revision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`
- Layer: H2, selected earlier on MagnaTagATune validation, not on RWC
- Representation: 24 kHz, 5.0 s windows, overlap 0, mean over frames then windows, L2, cosine
- Stimuli: 80 chorus excerpts, 30.000 s, yielding 6 unpadded windows after the length correction
- Human target: similar votes divided by valid votes; every pair has 27 valid votes
- Primary metric: Spearman on all 200 pairs
- No fine-tuning and no RWC layer retuning
- No train/test split: the pair graph is one connected component of 80 songs

A first extract produced 720001 resampled samples and a 7th padded window. That cache was rejected. Official scores use the corrected 6-window cache only.

## Collection

| Item | Value |
| --- | ---: |
| Songs | 80 |
| Pairs | 200 |
| Listeners | 27 |
| Judgments | 5400 |
| Similar votes | 1171 |
| Dissimilar votes | 4229 |
| Majority-similar pairs | 26 |
| Majority-dissimilar pairs | 174 |
| Tied pairs | 0 |
| Same raw artist-name pairs | 14 |
| Different raw artist-name pairs | 186 |

## Results

| Role | Quantity | Value |
| --- | --- | --- |
| Primary point estimate | Full-graph Spearman, n=200 | ~0.458 (0.4577808678) |
| Preferred full-graph uncertainty | Pigeonhole song bootstrap, vertex-resampling sensitivity | [0.227, 0.640] |
| Historical official interval | Induced-subgraph bootstrap | [0.296, 0.592] |
| Permutation | 0 exceedances in 2000; plus-one Monte Carlo p | 0.00050, the floor `1/2001` |
| Secondary | Pearson, n=200 | ~0.433 |
| Secondary | Different raw artist-name Spearman, n=186 | ~0.402 |
| Secondary | ROC-AUC vs majority label, n=200 | ~0.783 |

The pigeonhole interval is preferred for the full-graph uncertainty question. It is a vertex-resampling sensitivity interval: songs are resampled with replacement, each pair is weighted by the product of endpoint multiplicities, and weighted Spearman uses integer expansion. Seed `20261230`, 2,000 draws, percentile 95%. The historical official interval remains the induced-subgraph bootstrap, which keeps a pair only when both endpoints appear and ignores multiplicity. Those two procedures answer related but different resampling questions. Pigeonhole stays near the full 200-edge graph. The induced-subgraph bootstrap typically scores about 51 songs and 80 pairs per draw.

The permutation test reassigns H2 vectors to songs while holding the pair graph and human labels fixed. The reported p-value is a Monte Carlo floor under song-to-vector exchangeability. Artist clustering and listener identity sit outside that null.

## Human disagreement

Mean majority agreement is about 0.816. Krippendorff alpha is about 0.224. Those summaries are compatible: majority agreement is the share of votes on the majority label, while alpha is chance-corrected pairwise agreement. Most votes are dissimilar, so chance agreement is already high. Human agreement describes the labels.

## Artist names

Classification used strip-then-casefold of metadata artist strings. After that step the file has 14 same raw artist-name pairs and 186 different raw artist-name pairs. Raw artist names are not canonical artist identifiers. Equal or unequal strings leave legal identity, aliases, stage names, and group membership unverified.

## What this result establishes — and does not establish

Frozen MERT H2 shows a positive rank association with human similarity judgements on this RWC SSimRWC collection. The result is an independent pairwise transfer evaluation of a representation selected on MagnaTagATune, not a replication of the MagnaTagATune odd-one-out task. The result does not establish universal music similarity performance, and its uncertainty estimates and permutation inference must be interpreted in light of the shared-song graph and the stated exchangeability assumptions.

## Licensing caveats

Recorded use is non-commercial research. RWC audio is CC BY-NC 4.0. Annotations from the 2026 website archive are recorded as CC BY-NC-SA 4.0. Metadata is CC BY-NC 4.0. Commercial rights are not claimed. Audio, annotations, and embeddings are not redistributed by this project. MERT remains CC BY-NC 4.0.
