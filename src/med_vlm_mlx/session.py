"""Resident MedGemma session reusing weights, KV prefix cache, and vision features."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self, cast

import mlx.core as mx
from medmlx_core.runtime import apply_default_cache_limit
from medmlx_core.typing import MlxRuntime
from pydantic import TypeAdapter

from med_vlm_mlx.contracts import ImageSource, JSONObject
from med_vlm_mlx.generate import GenerationResult, PromptCacheState, generate
from med_vlm_mlx.generate.common import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
)
from med_vlm_mlx.generate.types import GenerateTextKwargs, ProcessorLike
from med_vlm_mlx.models.protocols import GenerationModelLike, require_generation_model
from med_vlm_mlx.prompt_utils import apply_chat_template
from med_vlm_mlx.tool_calls import chat_turn, normalize_images
from med_vlm_mlx.utils import load
from med_vlm_mlx.vision_cache import VisionFeatureCache

_TOOL_CALLS = TypeAdapter(list[JSONObject])


@dataclass(frozen=True)
class ChatResult:
    """Assistant message and generation statistics from one :meth:`Session.chat` turn."""

    message: JSONObject
    text: str
    tool_calls: tuple[JSONObject, ...]
    generation: GenerationResult

    @property
    def prompt_tokens(self) -> int:
        return self.generation.prompt_tokens

    @property
    def generation_tokens(self) -> int:
        return self.generation.generation_tokens

    @property
    def cached_tokens(self) -> int:
        return self.generation.cached_tokens

    @property
    def peak_memory(self) -> float:
        return self.generation.peak_memory

    @property
    def finish_reason(self) -> str | None:
        return self.generation.finish_reason


class Session:
    """Keep a loaded MedGemma 1/1.5/2 checkpoint resident across turns or cases.

    Ensures Metal is selected on construction, reuses vision features and the
    decoder KV prefix cache across multi-turn conversations, and releases model
    references and MLX buffers on :meth:`close` or context exit.
    """

    def __init__(
        self,
        path_or_hf_repo: str | Path,
        *,
        revision: str | None = None,
        strict: bool = True,
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        vision_cache_size: int = 16,
    ) -> None:
        if not mx.metal.is_available():
            raise RuntimeError("Medical inference requires an Apple Silicon Mac with Metal")
        mx.set_default_device(mx.gpu)
        apply_default_cache_limit(cast(MlxRuntime, mx))
        loaded_model, loaded_processor = load(
            str(path_or_hf_repo),
            revision=revision,
            strict=strict,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
            token=token,
        )
        self._model: GenerationModelLike | None = require_generation_model(loaded_model)
        self._processor: ProcessorLike | None = cast(ProcessorLike, loaded_processor)
        self._prompt_cache = PromptCacheState()
        self._vision_cache = VisionFeatureCache(max_size=vision_cache_size)

    @classmethod
    def from_loaded(
        cls,
        model: object,
        processor: object,
        *,
        vision_cache_size: int = 16,
    ) -> Self:
        """Wrap an already-loaded ``(model, processor)`` pair in a reusable session."""
        instance = cls.__new__(cls)
        instance._model = require_generation_model(model)
        instance._processor = cast(ProcessorLike, processor)
        instance._prompt_cache = PromptCacheState()
        instance._vision_cache = VisionFeatureCache(max_size=vision_cache_size)
        return instance

    @property
    def model(self) -> GenerationModelLike:
        """Return the loaded model, raising ``RuntimeError`` if the session is closed."""
        if self._model is None:
            raise RuntimeError("Session is closed")
        return self._model

    @property
    def processor(self) -> ProcessorLike:
        """Return the loaded processor, raising ``RuntimeError`` if the session is closed."""
        if self._processor is None:
            raise RuntimeError("Session is closed")
        return self._processor

    @property
    def model_type(self) -> str:
        """Return the loaded checkpoint's architecture (``"gemma3"`` or ``"gemma4"``)."""
        return self.model.config.model_type

    def clear_cache(self) -> None:
        """Reset prompt KV and vision caches while keeping model weights resident."""
        self._prompt_cache = PromptCacheState()
        self._vision_cache.clear()

    def generate(
        self,
        prompt: str,
        *,
        image: ImageSource | Sequence[ImageSource] | None = None,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        top_k: int = DEFAULT_TOP_K,
        prefill_step_size: int | None = None,
        reuse_cache: bool = False,
    ) -> GenerationResult:
        """Answer one prompt, with or without images.

        Args:
            prompt: User prompt; the chat template is applied for you.
            image: One image or several, each a path, URL or PIL image.
            system: Optional system prompt.
            max_tokens: Longest reply in tokens.
            temperature: Sampling temperature; 0 picks the most likely token.
            top_p: Keep the smallest token set whose probability reaches this value; 1 keeps all.
            top_k: Sample from this many top tokens; 0 turns the limit off.
            prefill_step_size: Prompt tokens to process per step; smaller uses less memory.
            reuse_cache: Keep the prompt's KV cache for the next call that shares its start.

        Returns:
            The result, with the reply in ``text``.
        """
        model = self.model
        processor = self.processor
        images = normalize_images(image)
        messages: list[JSONObject] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        rendered = apply_chat_template(
            processor,
            model.config,
            messages,
            num_images=len(images or ()),
        )
        if not isinstance(rendered, str):
            raise TypeError("Expected a rendered chat prompt")
        opts: GenerateTextKwargs = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "vision_cache": self._vision_cache,
        }
        if prefill_step_size is not None:
            opts["prefill_step_size"] = prefill_step_size
        if reuse_cache:
            opts["prompt_cache_state"] = self._prompt_cache
        return generate(model, processor, rendered, image=images, **opts)

    def chat(
        self,
        messages: list[JSONObject],
        *,
        tools: list[JSONObject] | None = None,
        tool_choice: str = "auto",
        image: ImageSource | Sequence[ImageSource] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        top_k: int = DEFAULT_TOP_K,
        prefill_step_size: int | None = None,
        reuse_cache: bool = True,
    ) -> ChatResult:
        """Run one chat or tool-calling turn, reusing prefix KV and image caches.

        Args:
            messages: The conversation so far as ``{"role", "content"}`` objects.
            tools: Function schemas the model may call (MedGemma 2 only).
            tool_choice: ``"auto"``, ``"required"`` (exactly one call) or ``"none"``.
            image: Images in marker order, or before the first user prompt if unmarked.
            max_tokens: Longest reply in tokens.
            temperature: Sampling temperature; 0 picks the most likely token.
            top_p: Keep the smallest token set whose probability reaches this value; 1 keeps all.
            top_k: Sample from this many top tokens; 0 turns the limit off.
            prefill_step_size: Prompt tokens to process per step; smaller uses less memory.
            reuse_cache: Reuse the KV cache of the previous turn.

        Returns:
            The turn, with the assistant message in ``message``, its text in ``text`` and
            any calls in ``tool_calls``.
        """
        message, result = chat_turn(
            self.model,
            self.processor,
            messages,
            tools=tools,
            tool_choice=tool_choice,
            image=image,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            prefill_step_size=prefill_step_size,
            prompt_cache_state=self._prompt_cache if reuse_cache else None,
            vision_cache=self._vision_cache,
        )
        raw_content = message.get("content")
        text = raw_content if isinstance(raw_content, str) else ""
        raw_calls = message.get("tool_calls")
        tool_calls = (
            tuple(_TOOL_CALLS.validate_python(raw_calls, strict=True))
            if raw_calls is not None
            else ()
        )
        return ChatResult(
            message=message,
            text=text,
            tool_calls=tool_calls,
            generation=result,
        )

    def close(self) -> None:
        """Drop model references and caches, then flush MLX's Metal allocator."""
        self._prompt_cache = PromptCacheState()
        self._vision_cache.clear()
        if self._model is not None or self._processor is not None:
            self._model = None
            self._processor = None
            gc.collect()
            mx.clear_cache()

    def __enter__(self) -> Self:
        if self._model is None:
            raise RuntimeError("Session is closed")
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
