"""Prepare multimodal inputs and run streaming or complete text generation."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Protocol, cast

import mlx.core as mx
from medmlx_core.timing import measure_stage
from transformers import PreTrainedTokenizer

from med_vlm_mlx.contracts import (
    CacheEntry,
    ImageSource,
    InputTensor,
    PromptInputs,
    array_int_list,
    is_cache_entry_list,
    is_int_list,
    is_pixel_values,
)
from med_vlm_mlx.generate.ar import generate_step
from med_vlm_mlx.generate.ar import normalize_resize_shape as normalize_resize_shape
from med_vlm_mlx.generate.common import (
    GenerationResult,
    generation_stream,
    wired_limit,
)
from med_vlm_mlx.generate.types import (
    GenerateStepKwargs,
    GenerateTextKwargs,
    GenerationOptionsBase,
    ProcessorForwardOptions,
    ProcessorLike,
    StreamGenerateKwargs,
    TokenEncoder,
    TokenizerLike,
    Unpack,
    resolve_tokenizer,
)
from med_vlm_mlx.models import cache
from med_vlm_mlx.models.gemma3.attention import image_attention_metadata
from med_vlm_mlx.models.protocols import GenerationModelLike
from med_vlm_mlx.tokenizer_utils import make_streaming_detokenizer
from med_vlm_mlx.utils import (
    StoppingCriteria,
    ThinkingBudgetCriteria,
    prepare_inputs,
    should_add_special_tokens,
)
from med_vlm_mlx.vision_cache import VisionFeatureCache

logger = logging.getLogger("med_vlm_mlx.generate")


DEFAULT_THINKING_START_TOKEN = "<think>"
DEFAULT_THINKING_END_TOKEN = "</think>"


class _TrimmableCache(Protocol):
    def is_trimmable(self) -> bool: ...
    def trim(self, n: int) -> object: ...


@measure_stage("preprocessing")
def prepare_generation_inputs(
    model: GenerationModelLike,
    processor: ProcessorLike | TokenizerLike | PreTrainedTokenizer,
    prompt: str,
    image: ImageSource | list[ImageSource] | list[str] | None,
    kwargs: StreamGenerateKwargs,
) -> tuple[
    mx.array,
    InputTensor | list[InputTensor] | list[list[InputTensor]] | None,
    mx.array | None,
    PromptInputs,
]:
    """Prepare multimodal inputs once, or consume caller-prepared tensors."""
    resize_shape = normalize_resize_shape(kwargs.pop("resize_shape", None))
    if kwargs.get("input_ids") is not None:
        input_ids = kwargs.pop("input_ids")
        pixel_values = kwargs.pop("pixel_values", None)
        mask = kwargs.pop("mask", None)
        return input_ids, pixel_values, mask, cast(PromptInputs, dict(kwargs))

    forwarded = dict(kwargs)
    forwarded.pop("logits_processors", None)
    # These are the explicit processor controls; other values remain model inputs.
    for name in ("padding", "pad_to_uniform_size"):
        if name in forwarded and not isinstance(forwarded[name], bool):
            raise TypeError(f"{name} must be a boolean")
    for name in ("padding_side", "return_tensors"):
        if name in forwarded and not isinstance(forwarded[name], str):
            raise TypeError(f"{name} must be text")
    processor_options = cast(ProcessorForwardOptions, forwarded)
    inputs = prepare_inputs(
        processor,
        images=image,
        prompts=prompt,
        image_token_index=getattr(model.config, "image_token_index", None),
        resize_shape=resize_shape,
        add_special_tokens=should_add_special_tokens(
            model.config.model_type, processor
        ),
        **processor_options,
    )
    data_kwargs: PromptInputs = {
        key: value
        for key, value in inputs.items()
        if key not in ("input_ids", "pixel_values", "attention_mask")
    }
    # Processor output consists of the tensor/JSON values allowed by model forwards.
    cast(PromptInputs, kwargs).update(data_kwargs)
    input_ids = inputs.get("input_ids")
    pixel_values = inputs.get("pixel_values")
    mask = inputs.get("attention_mask")
    if not isinstance(input_ids, mx.array):
        raise TypeError("Prepared input_ids must be an MLX array")
    if not is_pixel_values(pixel_values):
        raise TypeError("Prepared pixel_values must be tensors or lists of tensors")
    if mask is not None and not isinstance(mask, mx.array):
        raise TypeError("Prepared attention_mask must be an MLX array")
    return input_ids, pixel_values, mask, data_kwargs


def _drop_cached_media_inputs(kwargs: GenerationOptionsBase) -> None:
    """After full-prompt position priming, embed the cached suffix as text only."""
    kwargs.pop("cached_image_features", None)


def _cache_fully_retained(c: CacheEntry) -> bool:
    """Whether ``c`` still holds its whole sequence from position 0.

    Only such a cache can be rolled back to an earlier prefix.
    """
    max_size = getattr(c, "max_size", None)
    if max_size is not None:  # RotatingKVCache: reusable until the window wraps
        return int(getattr(c, "offset", 0) or 0) <= int(max_size)
    return True  # KVCache retains the whole sequence


def _prefix_cache_trim_amount(
    kv_cache: list[CacheEntry], prefix_len: int
) -> int | None:
    """Trailing tokens to drop so ``kv_cache`` keeps only its first ``prefix_len``.

    The old reuse path sliced key/value arrays directly --
    ``keys[..., :prefix_len, :]`` -- which is only valid for a flat cache. On a
    rotating (sliding-window) cache it slices a ring buffer by a logical length,
    taking an arbitrary rotation of the window and leaving the ring index stale:
    silent output corruption. Returns the number of tokens to drop
    (``0`` when the whole cache is reusable), or ``None`` when an entry has already
    evicted part of the prefix or cannot be trimmed, and the caller must
    cold-prefill instead.
    """
    cached_len = max((int(getattr(c, "offset", 0) or 0) for c in kv_cache), default=0)
    n_drop = max(0, cached_len - prefix_len)
    if n_drop:
        for c in kv_cache:
            trimmable = cast(_TrimmableCache, c)
            if not (trimmable.is_trimmable() and _cache_fully_retained(c)):
                return None
    return n_drop


@contextmanager
def _clear_mlx_cache_on_exit() -> Generator[None]:
    """Release MLX's pooled free buffers when generation ends, however it ends."""
    try:
        yield
    finally:
        mx.clear_cache()


def stream_generate(
    model: GenerationModelLike,
    processor: ProcessorLike | TokenizerLike | PreTrainedTokenizer,
    prompt: str,
    image: ImageSource | list[ImageSource] | list[str] | None = None,
    **kwargs: Unpack[StreamGenerateKwargs],
) -> Generator[GenerationResult]:
    """
    A generator producing text based on the given prompt from the model.

    Args:
        model (nn.Module): The model to use for generation.
        processor (PreTrainedTokenizer): The tokenizer/processor.
        prompt (str): The input prompt text.
        image: Optional image input or inputs accepted by the processor.
        prefill_step_size (int, optional): Number of tokens to process per prefill
          step when the model permits chunked prefill. Gemma extends cuts to
          keep each bidirectional image block complete.
        kwargs: Generation, media, and cache options declared by
          ``StreamGenerateKwargs``; remaining step options go to
          :func:`generate_step`.

    Yields:
        GenerationResult: Incremental text segments and generation statistics.
          Concatenate ``text`` from all yielded results for the complete output.
          The final result carries ``finish_reason`` and the generated ``token_ids``;
          the latter includes the stop token when generation stops on one.

    When ``prompt_cache_state`` is given, it is updated with the full token ids
    and KV cache before the final result is yielded, so a consumer may stop at
    ``finish_reason`` without exhausting the generator. A generation that is
    closed or fails before its final result publishes nothing, and a state whose
    cache that generation had taken for reuse is emptied rather than left
    holding a cache that no longer matches its token ids. The MLX buffer cache is
    cleared however the generator ends.
    """
    tokenizer = resolve_tokenizer(processor)
    verbose = kwargs.pop("verbose", False)
    eos_tokens = kwargs.pop("eos_tokens", None)
    custom_stopping = kwargs.pop("stopping_criteria", None)
    if eos_tokens is not None and custom_stopping is not None:
        raise ValueError("Pass either eos_tokens or stopping_criteria, not both")
    stop_fn: Callable[[int | mx.array], bool]
    if custom_stopping is not None:
        if not (
            isinstance(custom_stopping, StoppingCriteria) or callable(custom_stopping)
        ):
            raise ValueError(
                "stopping_criteria must be an instance of StoppingCriteria or a callable"
            )
        stop_fn = custom_stopping
    elif eos_tokens is not None:
        base_eos = list(tokenizer.stopping_criteria.eos_token_ids)
        encoder = getattr(tokenizer.stopping_criteria, "tokenizer", None)
        if encoder is None and isinstance(tokenizer, TokenEncoder):
            encoder = tokenizer
        scoped_criteria = StoppingCriteria(base_eos, encoder)
        scoped_criteria.add_eos_token_ids(eos_tokens)
        stop_fn = scoped_criteria
    else:
        stop_fn = tokenizer.stopping_criteria
    # Set up thinking budget criteria if requested
    thinking_budget = kwargs.pop("thinking_budget", None)
    thinking_end_token = kwargs.pop("thinking_end_token", DEFAULT_THINKING_END_TOKEN)
    thinking_start_token = kwargs.pop(
        "thinking_start_token", DEFAULT_THINKING_START_TOKEN
    )
    enable_thinking = kwargs.pop("enable_thinking", False)

    # Skip special tokens
    skip_special_tokens = kwargs.pop("skip_special_tokens", False)
    skip_special_token_ids: set[int] = set()
    if skip_special_tokens:
        special_ids: object = getattr(tokenizer, "all_special_ids", [])
        if not is_int_list(special_ids):
            raise TypeError("Tokenizer all_special_ids must be an integer list")
        skip_special_token_ids = set(special_ids)

    vision_cache = kwargs.pop("vision_cache", None)
    prompt_cache_state = kwargs.pop("prompt_cache_state", None)
    # Arrays are valid media inputs and cannot be tested for scalar truth.
    if isinstance(image, list) and not image:
        image = None

    input_ids, pixel_values, mask, _ = prepare_generation_inputs(
        model, processor, prompt, image, kwargs
    )

    # The embedding owner keys processed pixels and caches the exact projected
    # features it consumes;
    if vision_cache is not None and pixel_values is not None:
        kwargs["vision_cache"] = vision_cache

    # Prompt cache reuse: skip common prefix from previous turn
    reused_prefix_len = 0
    full_input_ids = input_ids
    full_input_ids_list = array_int_list(input_ids.flatten())
    image_token_id = getattr(model.config, "image_token_index", None)

    def _suffix_is_text_only(prefix_len: int) -> bool:
        # Cached image features cover the whole prompt, so a reused prefix must
        # contain every image placeholder and leave a text-only suffix.
        return image_token_id not in full_input_ids_list[prefix_len:]

    # Image tokens carry positions, not content. Match the actual encoder inputs
    # before dropping any of them, including caller-supplied projected features.
    media_key = None
    features = kwargs.get("cached_image_features")
    if prompt_cache_state is not None and (pixel_values is not None or features is not None):
        media_key = VisionFeatureCache.cache_key((pixel_values, features))

    if (
        prompt_cache_state is not None
        and prompt_cache_state.cache is not None
        and prompt_cache_state.media_key == media_key
    ):
        prefix_len = prompt_cache_state.find_prefix_length(full_input_ids_list)
        kv_cache = prompt_cache_state.cache
        # None => a cache can't be trimmed back to the shared prefix (wrapped
        # rotating window); reusing it would corrupt state, so cold-prefill instead.
        n_drop = _prefix_cache_trim_amount(kv_cache, prefix_len)
        if (
            0 < prefix_len < input_ids.shape[1]
            and n_drop is not None
            and _suffix_is_text_only(prefix_len)
        ):
            # Drop cached tokens past the shared prefix via each cache's own trim().
            for c in kv_cache:
                if n_drop:
                    cast(_TrimmableCache, c).trim(n_drop)
            reused_prefix_len = prefix_len
            # Trim to only new tokens
            input_ids = input_ids[:, prefix_len:]
            pixel_values = None
            _drop_cached_media_inputs(kwargs)
            kwargs["prompt_cache"] = kv_cache
            # The generation now mutates this cache in place. Detach it so an
            # unfinished generation cannot leave token ids that disagree with
            # the cache contents; completion publishes the new pair.
            prompt_cache_state.cache = None
            prompt_cache_state.token_ids = None
            prompt_cache_state.media_key = None

    if reused_prefix_len:
        if not isinstance(image_token_id, int):
            raise ValueError("MedGemma configuration requires image_token_index")
        # The decoder indexes complete prompt metadata by its cache offset.
        if model.config.model_type == "gemma3":
            validity, blocks = image_attention_metadata(full_input_ids, mask, image_token_id)
            kwargs["prompt_key_validity"] = validity
            kwargs["prompt_image_blocks"] = blocks
        else:
            token_types = kwargs.get("mm_token_type_ids")
            if isinstance(token_types, mx.array):
                kwargs["mm_token_type_ids"] = token_types[:, reused_prefix_len:]
        if mask is not None:
            mask = mask[:, reused_prefix_len:]

    if thinking_budget is not None:
        if thinking_start_token is None:
            raise ValueError("thinking_start_token is required with a thinking budget")
        if not isinstance(tokenizer, TokenEncoder):
            raise TypeError("Thinking budgets require a tokenizer encode method")
        start_ids = tokenizer.encode(thinking_start_token, add_special_tokens=False)
        if not start_ids:
            raise ValueError(
                "The thinking start marker must encode to at least one token"
            )
        thinking_start_token_id = start_ids[-1]
        end_ids = tokenizer.encode(thinking_end_token, add_special_tokens=False)
        # Open only when the prompt's last start marker has no end marker after it.
        last_marker = next(
            (
                token_id
                for token_id in reversed(array_int_list(input_ids.flatten()))
                if token_id in (thinking_start_token_id, *end_ids[-1:])
            ),
            None,
        )
        prompt_preopens_thinking = last_marker == thinking_start_token_id
        tokenizer.thinking_budget_criteria = ThinkingBudgetCriteria(
            tokenizer=tokenizer,
            thinking_budget=thinking_budget,
            thinking_end_token=thinking_end_token,
            thinking_start_token=thinking_start_token,
            enable_thinking=enable_thinking,
            prompt_preopens_thinking=prompt_preopens_thinking,
        )
        kwargs["thinking_budget_criteria"] = tokenizer.thinking_budget_criteria
    else:
        tokenizer.thinking_budget_criteria = None

    # Ensure we have a prompt_cache we can track for reuse.
    if "prompt_cache" not in kwargs:
        language_model = model.language_model
        created_cache = cache.make_prompt_cache(language_model)
        if not is_cache_entry_list(created_cache):
            raise TypeError(
                "Generation requires cache entries exposing state and metadata"
            )
        kwargs["prompt_cache"] = created_cache
    tracked_cache = kwargs["prompt_cache"]

    total_prompt_tokens = reused_prefix_len + input_ids.size

    with _clear_mlx_cache_on_exit(), wired_limit(model, [generation_stream()]):
        detokenizer = make_streaming_detokenizer(processor)
        thinking_criteria = getattr(tokenizer, "thinking_budget_criteria", None)
        for key in kwargs:
            if key in {"input_ids", "pixel_values", "mask", "verbose"}:
                raise TypeError(
                    "med_vlm_mlx.generate.ar.generate_step() "
                    f"got multiple values for keyword argument '{key}'"
                )
        step_kwargs = cast(GenerateStepKwargs, kwargs)
        mx.reset_peak_memory()
        gen = generate_step(
            input_ids,
            model,
            pixel_values,
            mask,
            verbose=verbose,
            **step_kwargs,
        )
        tic = time.perf_counter()

        generated_tokens: list[int] = []
        finish_reason: str | None = None
        prompt_tps = 0.0
        token: int | mx.array | None = None
        logprobs: mx.array | None = None
        n = -1
        for n, (token, logprobs) in enumerate(gen):
            assert isinstance(token, int)
            if n == 0:
                prompt_time = time.perf_counter() - tic
                prompt_tps = total_prompt_tokens / prompt_time
                tic = time.perf_counter()

            generated_tokens.append(token)

            # Check thinking budget and force token if needed
            if thinking_criteria is not None:
                thinking_criteria(token)

            # Stop generation if the token is in the eos_token_ids
            if stop_fn(token):
                finish_reason = "stop"
                break

            detokenizer.add_token(token, skip_special_token_ids=skip_special_token_ids)

            # Yield the last segment if streaming
            yield GenerationResult(
                text=detokenizer.last_segment,
                token=token,
                logprobs=logprobs,
                prompt_tokens=total_prompt_tokens,
                generation_tokens=n + 1,
                total_tokens=total_prompt_tokens + n + 1,
                prompt_tps=prompt_tps,
                generation_tps=(n + 1) / (time.perf_counter() - tic),
                peak_memory=mx.get_peak_memory() / 1e9,
                cached_tokens=reused_prefix_len,
            )
        else:
            # generate_step exhausted its budget without stopping_criteria firing.
            finish_reason = "length"

        if not generated_tokens:
            prompt_time = time.perf_counter() - tic
            prompt_tps = total_prompt_tokens / prompt_time if prompt_time > 0 else 0.0
            yield GenerationResult(
                text="",
                token=None,
                logprobs=None,
                prompt_tokens=total_prompt_tokens,
                generation_tokens=0,
                total_tokens=total_prompt_tokens,
                prompt_tps=prompt_tps,
                generation_tps=0.0,
                peak_memory=mx.get_peak_memory() / 1e9,
                cached_tokens=reused_prefix_len,
                finish_reason="length",
                token_ids=[],
            )
            return

        detokenizer.finalize()
        # Publish reusable state before the final result, which consumers may
        # treat as the end of the generator and never resume.
        if prompt_cache_state is not None:
            assert tracked_cache is not None
            prompt_cache_state.update(
                full_input_ids_list + list(generated_tokens), tracked_cache, media_key=media_key,
            )
        yield GenerationResult(
            text=detokenizer.last_segment,
            token=token,
            logprobs=logprobs,
            prompt_tokens=total_prompt_tokens,
            generation_tokens=n + 1,
            total_tokens=total_prompt_tokens + n + 1,
            prompt_tps=prompt_tps,
            generation_tps=(n + 1) / (time.perf_counter() - tic),
            peak_memory=mx.get_peak_memory() / 1e9,
            cached_tokens=reused_prefix_len,
            finish_reason=finish_reason,
            token_ids=[int(t) for t in generated_tokens],
        )


def generate(
    model: GenerationModelLike,
    processor: ProcessorLike | TokenizerLike | PreTrainedTokenizer,
    prompt: str,
    image: ImageSource | list[ImageSource] | list[str] | None = None,
    verbose: bool = False,
    **kwargs: Unpack[GenerateTextKwargs],
) -> GenerationResult:
    """Generate text and return the accumulated response and generation metadata.

    Args:
       model: The model used by the selected generation path.
       processor: The media processor or tokenizer for the model.
       prompt: The text prompt.
       image: Optional image input or inputs.
       verbose: Print the prompt, generated text and timing information.
       **kwargs: Options declared by ``GenerateTextKwargs``. The autoregressive
           path defaults to 2048 output tokens when ``max_tokens`` is omitted;
           generation uses the autoregressive medical path.
    """

    if verbose:
        print("=" * 10)
        files: list[object] = (
            []
            if image is None
            else (list(image) if isinstance(image, (list, tuple)) else [image])
        )
        print(f"Files: {files}", "\n")

        print("Prompt:", prompt)

    text = ""
    last_response = None

    for response in stream_generate(
        model, processor, prompt, image, verbose=verbose, **kwargs
    ):
        if verbose and not response.text_already_printed:
            print(response.text, end="", flush=True)
        text += response.text
        last_response = response

    clean_output = getattr(processor, "clean_output", None)
    if callable(clean_output):
        cleaned = clean_output(text)
        if not isinstance(cleaned, str):
            raise TypeError("processor.clean_output must return text")
        text = cleaned

    if last_response is None:
        return GenerationResult(text=text, peak_memory=mx.get_peak_memory() / 1e9)

    if verbose:
        print("\n" + "=" * 10)
        if len(text) == 0:
            print("No text generated for this prompt")
        print(
            f"Prompt: {last_response.prompt_tokens} tokens, "
            f"{last_response.prompt_tps:.3f} tokens-per-sec"
        )
        print(
            f"Generation: {last_response.generation_tokens} tokens, "
            f"{last_response.generation_tps:.3f} tokens-per-sec"
        )
        print(f"Peak memory: {last_response.peak_memory:.3f} GB")

    return GenerationResult(
        text=text,
        token=last_response.token,
        token_ids=last_response.token_ids,
        logprobs=last_response.logprobs,
        prompt_tokens=last_response.prompt_tokens,
        generation_tokens=last_response.generation_tokens,
        total_tokens=last_response.total_tokens,
        prompt_tps=last_response.prompt_tps,
        generation_tps=last_response.generation_tps,
        peak_memory=last_response.peak_memory,
        cached_tokens=last_response.cached_tokens,
        finish_reason=last_response.finish_reason,
    )
