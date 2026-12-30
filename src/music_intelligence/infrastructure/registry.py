"""In-memory model registry. No database is used."""

from __future__ import annotations

from dataclasses import dataclass

from music_intelligence.core.constants import MERT_LICENSE, MERT_MODEL_ID, MERT_REVISION
from music_intelligence.infrastructure.exceptions import ConfigurationError


@dataclass(frozen=True)
class RegisteredModel:
    """A declared encoder checkpoint and its license record."""

    model_id: str
    revision: str
    family: str
    license_name: str
    commercial_use_claimed: bool
    notes: str


class ModelRegistry:
    """Lookup table for encoder identities the engine knows how to load."""

    def __init__(self, models: tuple[RegisteredModel, ...] | None = None) -> None:
        declared = models or (default_mert_record(),)
        self._models = {(item.model_id, item.revision): item for item in declared}

    def get(self, model_id: str, revision: str) -> RegisteredModel:
        try:
            return self._models[(model_id, revision)]
        except KeyError as exc:
            raise ConfigurationError(
                f"Encoder {model_id}@{revision} is not registered. "
                "Register a local checkpoint identity before loading it."
            ) from exc

    def list_models(self) -> tuple[RegisteredModel, ...]:
        return tuple(self._models.values())


def default_mert_record() -> RegisteredModel:
    return RegisteredModel(
        model_id=MERT_MODEL_ID,
        revision=MERT_REVISION,
        family="mert",
        license_name=MERT_LICENSE,
        commercial_use_claimed=False,
        notes=(
            "MERT-v1-95M is published under CC BY-NC 4.0. "
            "This engine does not claim commercial rights to the encoder."
        ),
    )
