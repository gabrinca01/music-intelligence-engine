"""Capture MERT H0-H12 representations with the research hook layout."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from music_intelligence.core.constants import MERT_LAYER_COUNT


class LayerHookExtractor:
    """Capture H0-H12 with a pre-hook on the first encoder layer and forward hooks."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.captured: dict[int, torch.Tensor] = {}

    def _capture_initial(self, module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
        self.captured[0] = inputs[0].detach()

    def _make_hook(self, index: int):
        def hook(module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            state = output[0] if isinstance(output, tuple) else output
            self.captured[index] = state.detach()

        return hook

    def encode(self, model_inputs: dict[str, torch.Tensor]) -> list[np.ndarray]:
        self.captured = {}
        layers = self.model.encoder.layers
        handles = [layers[0].register_forward_pre_hook(self._capture_initial)]
        for index, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(self._make_hook(index + 1)))
        try:
            with torch.inference_mode():
                self.model(**model_inputs, output_hidden_states=True)
        finally:
            for handle in handles:
                handle.remove()
        if len(self.captured) != MERT_LAYER_COUNT:
            raise RuntimeError(
                f"Expected {MERT_LAYER_COUNT} representations, got {len(self.captured)}"
            )
        return [
            self.captured[index][0].detach().cpu().numpy().astype(np.float32)
            for index in range(MERT_LAYER_COUNT)
        ]


def layer_index(layer: str) -> int:
    """Parse ``H0``-``H12`` or ``last`` into a layer index."""
    if layer == "last":
        return MERT_LAYER_COUNT - 1
    if not layer.startswith("H"):
        raise ValueError(f"Unknown layer name: {layer}")
    index = int(layer[1:])
    if index < 0 or index >= MERT_LAYER_COUNT:
        raise ValueError(f"Layer index out of range: {layer}")
    return index
