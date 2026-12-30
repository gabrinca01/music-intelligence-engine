# 0001. Standalone engine

## Status

Accepted.

## Context

The first music-intelligence work lived beside a Spotify playlist application. That layout mixed product integration questions with representation research.

## Decision

Music Intelligence Engine is a new independent project. It does not import the Spotify application, call Spotify, or generate playlists. Research findings are documented here so they do not depend on the earlier folders remaining in place.

## Consequences

- The application interface is a local CLI.
- REST and SDK remain future boundaries.
- Dataset-specific experiment runners are not the product API.
- Similarity can be used without the orchestrator.
