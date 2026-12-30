"""Documented future application boundaries.

REST and SDK surfaces are not implemented. The current application interface is
the CLI in ``music_intelligence.api.cli``. A later REST service would accept the
same ``IntelligenceRequest`` objects and return ``IntelligenceResult``. A later
SDK would wrap that service or the in-process orchestrator. Neither surface
includes a frontend or Spotify integration.
"""

from __future__ import annotations

REST_STATUS = "not_implemented"
SDK_STATUS = "not_implemented"
CLI_STATUS = "implemented"
FRONTEND_STATUS = "out_of_scope"
SPOTIFY_STATUS = "out_of_scope"
