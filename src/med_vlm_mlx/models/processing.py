"""Validated interfaces to Transformers' dynamically typed processor results."""

from pathlib import Path
from typing import Protocol, cast

from transformers import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from med_vlm_mlx.contracts import (
    InputTensor,
    ProcessedInputs,
    ProcessorValue,
    require_processed_inputs,
)


class _Tokenize(Protocol):
    def __call__(
        self, text: str | list[str] | None = None, **kwargs: ProcessorValue
    ) -> object: ...


class _AutoTokenizerClass(Protocol):
    def from_pretrained(
        self, path: str | Path, **kwargs: ProcessorValue
    ) -> PreTrainedTokenizerBase: ...


def tokenize_inputs(
    tokenizer: PreTrainedTokenizerBase,
    text: str | list[str] | None,
    kwargs: dict[str, ProcessorValue],
) -> ProcessedInputs:
    """Validate the array/list payload returned by the installed tokenizer."""
    # Transformers 5 leaves BatchEncoding.data dynamic; validate its values instead
    # of carrying those dependency types into native model inputs.
    encoded = cast(_Tokenize, tokenizer)(text, **kwargs)
    return require_processed_inputs(getattr(encoded, "data", encoded))


def load_tokenizer(
    path: str | Path, kwargs: dict[str, ProcessorValue]
) -> PreTrainedTokenizerBase:
    """Load the verified AutoTokenizer interface with its concrete base contract."""
    # The installed factory accepts a checkpoint path plus tokenizer load kwargs.
    return cast(_AutoTokenizerClass, AutoTokenizer).from_pretrained(path, **kwargs)


type DecodeIds = int | list[int] | list[list[int]] | InputTensor
