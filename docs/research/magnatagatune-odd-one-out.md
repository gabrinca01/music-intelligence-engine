# MagnaTagATune odd-one-out evaluation

This note records the frozen MERT odd-one-out evaluation against MagnaTagATune similarity votes. It is a different task from RWC SSimRWC pairwise similarity.

## Task

Each item is a triplet of clips. Human votes name the odd clip. The model prediction is the clip excluded from the most similar pair under cosine after L2. Pair ties break to the lexicographically smallest excluded clip id. Tied human majorities are excluded from accuracy. Chance accuracy is 1/3.

## Frozen representation

- Encoder: `m-a-p/MERT-v1-95M`
- Revision: `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`
- Windows: 5.0 seconds, overlap 0, incomplete final window zero-padded, covering the full clip
- Each decoded clip was 29.124 seconds and produced 6 windows
- Pooling: mean over frames, then mean over the clip’s windows
- Similarity: cosine after L2
- Layer selection: highest validation accuracy among H0–H12; ties break to the lowest layer index
- Test scores were not used to choose the layer
- No metric learning was trained

Validation selected **H2**. Validation accuracy at H2 was **38/62 = 0.613**.

## Split

The split unit was the clip-connected component of the triplet graph. Seed `20261230`. Target fractions 0.6 / 0.2 / 0.2. No clip crossed a split. No triplet crossed a split.

| Split | Clips | Triplets | Components |
| --- | ---: | ---: | ---: |
| train | 612 | 207 | 198 |
| validation | 209 | 71 | 67 |
| test | 198 | 68 | 62 |

## Historical test result

The historical H2 test result is **35/54 = 0.648**. That number is the original record and is not rewritten here.

| Split | Triplets | Tied excluded | Scored | Correct | Accuracy | Human agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train, H2 | 207 | 30 | 177 | 102 | 0.576 | 0.605 |
| validation, H2 | 71 | 9 | 62 | 38 | 0.613 | 0.583 |
| test, H2 | 68 | 14 | 54 | 35 | 0.648 | 0.608 |

The component-bootstrap 95% interval is **[0.528, 0.759]** from 49 scored test components, 2,000 draws, seed `20261230`. The interval stays above chance. It does not establish generalization to all music or listeners.

## Human agreement

On triplets with a unique majority, human agreement is the share of votes that name that majority clip. Test human agreement was about 0.608. The labels are noisy. 53 unique triplets have tied majorities and are excluded from accuracy.

## Later hardening

A later hardening review left the frozen revision, split, windowing, pooling, cosine metric, validation-only H2 selection, and the original 35/54 test result unchanged. It added fail-closed cache, split, and archive checks.

Artist labels in this subset are names, not identifiers. Exact name comparison found 338 all-distinct triplets and 8 triplets in which two clips share an artist-name string. Under the explicit all-distinct category, the scored test set has 53 all-distinct triplets and 1 shared-name triplet. The shared-name test triplet was incorrect, so the all-distinct test count is **35/53**. That later count does not replace the historical **35/54**.

## Statistical limitations

- Test scored n is 54. The bootstrap interval is wide.
- Triplets that share clips are dependent. The bootstrap resampled clip-connected components.
- Human majority agreement is about 0.61.
- The score is odd-one-out agreement with aggregated TagATune votes, not a general claim about musical similarity.
- Reviewers cannot recompute the scores from this repository alone. Audio, the frozen split, the manifest, the cache, and the results files were kept outside version control.

## Licensing caveats

The recorded research use cited the 2009 TagATune announcement of CC BY-NC-SA 3.0. The later City University host named no license. Magnatune catalog pages have named CC BY-NC-SA 1.0. Bogdanov et al. (2019) mark MTAT `CC-licensed: No`. Those conflicts remain unresolved. This record does not claim commercial rights. MERT remains CC BY-NC 4.0, separate from the dataset decision. Audio and embeddings are not redistributed here.
