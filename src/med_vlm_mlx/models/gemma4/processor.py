"""Expand Gemma 4 image placeholders using the projected patch count of each image."""

import json
import re
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from _medgemma_gemma4.image_processor import Gemma4ImageProcessor
from transformers import ProcessorMixin
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import ImageInput
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from med_vlm_mlx.contracts import (
    InputTensor,
    NumpyArray,
    ProcessorValue,
    is_str_list,
    require_processed_inputs,
)
from med_vlm_mlx.models.base import load_chat_template, to_mlx
from med_vlm_mlx.models.processing import load_tokenizer, tokenize_inputs


class _Gemma4Tokenizer(Protocol):
    chat_template: str | dict[str, str] | None
    image_token: object
    boi_token: object
    eoi_token: object
    image_token_id: object


class Gemma4Processor(ProcessorMixin):
    tokenizer: PreTrainedTokenizerBase
    image_processor: Gemma4ImageProcessor

    def __init__(self, path: Path) -> None:
        self.tokenizer = load_tokenizer(
            path, {"trust_remote_code": False, "local_files_only": True}
        )
        load_chat_template(self.tokenizer, path)
        tok = cast(_Gemma4Tokenizer, self.tokenizer)
        self.chat_template = tok.chat_template
        config = json.loads((path / "processor_config.json").read_text())
        self.image_processor = Gemma4ImageProcessor(**config["image_processor"])

    def __call__(
        self,
        images: object = None,
        text: object = None,
        videos: object = None,
        audio: object = None,
        **kwargs: object,
    ) -> BatchFeature:
        if videos is not None or audio is not None:
            raise ValueError("This processor accepts text and images")
        prompts = [text] if isinstance(text, str) else text
        if not is_str_list(prompts):
            raise ValueError("Gemma 4 requires text prompts")
        args: dict[str, ProcessorValue] = {"return_tensors": "np"}
        args.update(
            require_processed_inputs(
                {
                    k: kwargs[k]
                    for k in ("padding", "padding_side", "add_special_tokens")
                    if k in kwargs
                }
            )
        )
        if images is None:
            return BatchFeature(
                data=to_mlx(tokenize_inputs(self.tokenizer, prompts, args))
            )
        pixels, counts = self.image_processor.preprocess(cast(ImageInput, images))
        tok = cast(_Gemma4Tokenizer, self.tokenizer)
        marker = str(tok.image_token)
        if sum(prompt.count(marker) for prompt in prompts) != len(counts):
            raise ValueError("Each supplied image requires one prompt placeholder")
        sequence = iter(
            f"{tok.boi_token}{marker * n}{tok.eoi_token}"
            for n in counts
        )
        expanded = [
            re.sub(re.escape(marker), lambda _: next(sequence), p) for p in prompts
        ]
        result = tokenize_inputs(self.tokenizer, expanded, args)
        ids = result["input_ids"]
        if not isinstance(ids, np.ndarray):
            raise TypeError("Expected NumPy token IDs")
        result["mm_token_type_ids"] = (ids == tok.image_token_id).astype(np.int32)
        for key, value in pixels.items():
            result[key] = (
                cast(list[InputTensor], value)
                if isinstance(value, list)
                else cast(NumpyArray, value)
            )
        return BatchFeature(data=to_mlx(result))
