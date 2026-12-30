# FMA pilot and cached retrieval

This note records catalog and same-recording retrieval probes. None of these scores is a human musical-similarity result.

## FMA-small pilot

A 40-track research pilot was built from official FMA metadata. The reported metrics used all 40 tracks as one gallery. An artist-disjoint split was reserved as unused metadata.

The probes were:

- source-track identification from excerpts of the same recording
- artist-label retrieval
- genre-label retrieval

Genre hits are catalog-label agreement. Artist hits are artist-label retrieval. Neither is human musical similarity.

On the last recorded FMA run, H2 scores were:

| Probe | H2 Precision | H2 MRR |
| --- | ---: | ---: |
| Source-track identification, k=2, 120 queries | 0.833 | 0.943 |
| Artist retrieval, k=1, 40 queries | 0.375 | 0.499 |
| Genre retrieval, k=5, 40 queries | 0.425 | 0.729 |

Other layers scored higher on some catalog probes. Those differences do not select a human-similarity layer. H2 remains the layer selected on MagnaTagATune validation.

License families were classified explicitly. Unknown licenses were not treated as research-permitted. Classification is an engineering check, not a legal determination. Permission for CC BY-NC, CC BY-NC-SA, and CC BY-NC-ND remained unresolved. All 40 selected tracks stayed in the subset.

Artist-level bootstrap draws resampled 20 artists. Tracks stayed attached to artists. Those intervals are not 10,000 independent observations.

## Cached five-track representation experiments

After a five-track frame cache existed, pooling, L2, and distance comparisons ran without loading MERT again. Every retrieval row was five-track source-track identification.

On that cache, mean pooling, L2 on, cosine:

| Layer | Precision@4 | MRR |
| --- | ---: | ---: |
| H2 | 0.87 | 1.00 |
| H9 | 0.85 | 1.00 |
| H12 | 0.78 | 1.00 |

Chance Precision@4 on this layout is `4/24`. Track-level bootstrap intervals use five tracks and stay coarse.

## Song-level cached retrieval

Song-level follow-ups compared excerpt aggregation methods on the same five-track cache. The query excerpt was removed from its own song before that song was scored. Methods included mean song vector, segment centroid, max segment similarity, top-k segment average, and mean segment similarity.

After the self-comparison fix, `segment_centroid` used the same scoring rule as `mean_song_vector`. Angular-versus-cosine ranking agreement was an implementation sanity check. Leave-one-track-out Mahalanobis remained exploratory: each fit used 20 correlated excerpts from four tracks in 768 dimensions.

## Limitations

- FMA scores are catalog or same-recording probes on 40 tracks.
- Five-track scores identify excerpts of the same recording.
- Neither family uses human similarity judgments.
- These results do not establish universal musical similarity and do not replace MagnaTagATune or RWC.
- Audio and embeddings from those runs are not stored in this project.
