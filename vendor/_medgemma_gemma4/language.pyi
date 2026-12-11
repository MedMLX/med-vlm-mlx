import mlx.core as mx
import mlx.nn as nn

from _medgemma_gemma4.config import TextConfig
from med_vlm_mlx.contracts import CacheEntry
from med_vlm_mlx.models.base import LanguageModelOutput

class LanguageModel(nn.Module):
    def __init__(self, config: TextConfig) -> None: ...
    def make_cache(self) -> list[CacheEntry]: ...
    def __call__(
        self, inputs: mx.array, *, cache: list[CacheEntry] | None = None
    ) -> LanguageModelOutput: ...
