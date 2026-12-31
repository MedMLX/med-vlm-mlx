"""Typed application services shared by the compatible text HTTP routes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from med_vlm_mlx.generate.types import ProcessorLike, TokenizerLike
from med_vlm_mlx.models.protocols import GenerationConfigLike, GenerationModelLike
from med_vlm_mlx.server.schemas import ChatLogprobContent

type LoadedModel = tuple[
    GenerationModelLike, ProcessorLike | TokenizerLike, GenerationConfigLike
]


class CachedModelLoader(Protocol):
    """Load or reuse the model tuple for a checkpoint path."""

    def __call__(
        self,
        model_path: str,
        *,
        model_kind: str = "auto",
    ) -> LoadedModel:
        """Return the model, processor and config for ``model_path``."""
        ...


@runtime_checkable
class TokenDecoder(Protocol):
    """Decode token IDs with the model's tokenizer."""

    def decode(self, token_ids: list[int]) -> str:
        """Decode one token sequence into text."""
        ...


class LogprobFormatter(Protocol):
    """Render one token's log probability for a chat response."""

    def __call__(
        self,
        tokenizer: TokenDecoder,
        token_id: int,
        logprob: float,
        top_logprobs: list[tuple[int, float]] | None = None,
        top_k: int = 0,
    ) -> ChatLogprobContent:
        """Return the token text, its log probability and the top alternatives."""
        ...


@dataclass(frozen=True)
class ProtocolServices:
    """Application-owned callbacks used by the routes."""

    get_cached_model: CachedModelLoader
    count_thinking_tag_tokens: Callable[[str, str | None, str | None], int]
    make_logprob_content: LogprobFormatter
