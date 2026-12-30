"""Specialist module protocol."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from music_intelligence.core.types import AudioTrack, ModuleCapability, SpecialistResult


@runtime_checkable
class IntelligenceModule(Protocol):
    """A specialist analyser with a stable name and a typed result."""

    @property
    def name(self) -> str:
        """Capability name used by requests and the orchestrator."""

    @property
    def capability(self) -> ModuleCapability:
        """Availability and result-type declaration."""

    def analyze(self, track: AudioTrack) -> SpecialistResult:
        """Analyse one track and return this module's specialist result."""
