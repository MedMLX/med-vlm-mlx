import mlx.core as mx
import mlx.nn as nn
from _medgemma_gemma4.config import ModelConfig

class _Tower(nn.Module):
    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]: ...

from med_vlm_mlx.models.base import LanguageModelOutput

class _LanguageTower(_Tower):
    def __call__(self, inputs: mx.array, **kwargs: object) -> LanguageModelOutput: ...

class Model(nn.Module):
    config: ModelConfig
    vision_tower: _Tower
    language_model: _LanguageTower
    def __init__(self, config: ModelConfig) -> None: ...
    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]: ...
