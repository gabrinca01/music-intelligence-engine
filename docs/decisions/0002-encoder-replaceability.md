# 0002. Encoder replaceability

## Status

Accepted.

## Context

The first representation work used MERT-v1-95M. Similarity research then froze one MERT revision and layer H2. Binding similarity logic to one encoder class would make later replacement harder.

## Decision

Encoders implement `AudioEncoder`. Similarity consumes `AudioRepresentation` values and cosine-after-L2 ranking. MERT is the initial encoder, including H2 extraction. A later encoder can replace MERT if it publishes name, revision, sample rate, dimension, pooling, layer, and window embeddings.

The frozen research constants remain documented:

- `m-a-p/MERT-v1-95M`
- revision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`
- H2 selected on MagnaTagATune validation
- cosine after L2

## Consequences

- Tests can use a fake encoder.
- Integration tests that need MERT weights skip when the local checkpoint is absent.
- Replacing MERT does not by itself preserve the historical MagnaTagATune or RWC scores.
