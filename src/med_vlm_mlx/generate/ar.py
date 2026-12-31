"""Autoregressive token generation over one prompt."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from typing import (
    cast,
)

import mlx.core as mx
from tqdm import tqdm

from med_vlm_mlx.contracts import (
    CacheEntry,
    InputTensor,
    ModelArgument,
    async_evaluate,
    evaluate,
    is_cache_entry_list,
)
from med_vlm_mlx.generate.common import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_PREFILL_STEP_SIZE,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    chunked_prefill_enabled,
    default_prefill_step_size_for_offload,
    generation_stream,
    plan_prefill_chunks,
)
from med_vlm_mlx.models import cache
from med_vlm_mlx.models.protocols import (
    GenerationModelLike,
)
from med_vlm_mlx.sample_utils import (
    PositionedTargetSampler,
    clamp_temperature,
    make_sampler,
)
from med_vlm_mlx.utils import (
    ThinkingBudgetCriteria,
)

DEFAULT_CACHE_EVAL_INTERVAL = 50
# ``**kwargs`` reaches the model, which ignores unknown names; removed options
# must fail like any other unknown keyword.
_REMOVED_OPTIONS = frozenset(
    {
        "repetition_penalty",
        "repetition_context_size",
        "presence_penalty",
        "presence_context_size",
        "frequency_penalty",
        "frequency_context_size",
        "min_p",
        "top_n_sigma",
        "p_less",
        "typical_p",
        "logit_bias",
        "max_kv_size",
        "kv_bits",
        "kv_group_size",
        "quantized_kv_start",
    }
)


def normalize_resize_shape(values: object) -> tuple[int, int] | None:
    """Validate a one- or two-element size, rejecting strings and booleans."""
    if values is None:
        return None
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError("resize_shape must contain 1 or 2 integers")
    items = cast(Sequence[object], values)
    if not (len(items) in (1, 2) and all(type(value) is int for value in items)):
        raise ValueError("resize_shape must contain 1 or 2 integers")
    sizes = cast(Sequence[int], items)  # Every element passed the exact-int check.
    return (sizes[0], sizes[0]) if len(sizes) == 1 else (sizes[0], sizes[1])


def generate_step(
    input_ids: mx.array,
    model: GenerationModelLike,
    pixel_values: InputTensor | list[InputTensor] | list[list[InputTensor]] | None,
    mask: mx.array | None,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    top_k: int = DEFAULT_TOP_K,
    prompt_cache: list[CacheEntry] | None = None,
    sampler: Callable[[mx.array], mx.array] | None = None,
    logits_processors: list[Callable[[mx.array, mx.array], mx.array]] | None = None,
    prefill_step_size: int | None = DEFAULT_PREFILL_STEP_SIZE,
    seed: int | None = None,
    verbose: bool = False,
    thinking_budget_criteria: ThinkingBudgetCriteria | None = None,
    **kwargs: ModelArgument,
) -> Generator[tuple[int | mx.array | None, mx.array | None]]:
    """
    A generator producing token ids based on the given prompt from the model.

    Args:
        input_ids (mx.array): The input prompt token ids.
        model (nn.Module): The model to use for generation.
        pixel_values: The pixel values for vision models (optional).
        mask: The attention mask (optional).
        max_tokens (int): Non-negative integer limit on the generated tokens.
        temperature (float): The temperature for sampling, if 0 the argmax is used.
        top_p (float, optional): Nucleus sampling, higher means model considers
          more less likely words.
        top_k (int, optional): Restrict sampling to the top-k tokens.
        prompt_cache (list, optional): Pre-existing KV cache for the prompt.
        sampler (Callable[mx.array, mx.array], optional): A sampler for sampling a
          token from a vector of log probabilities.
        logits_processors (List[Callable[[mx.array, mx.array], mx.array]], optional):
          Functions applied to the logits of each decode step. Each takes the
          tokens so far (the last prefill chunk, then every generated token) and
          the logits, and returns the processed logits.
        prefill_step_size (int): Number of tokens to process per prefill step.
          Chunking is subject to the model's prefill policy; for example, Gemma
          image blocks must remain whole.
        seed (int, optional): With no ``sampler`` and a positive temperature,
          draws each token from a stateless stream keyed by ``seed`` and the
          token position. Ignored otherwise.
        verbose (bool): Show a progress bar during prefill.
        thinking_budget_criteria (ThinkingBudgetCriteria, optional): Consulted
          after each yielded token; a token it forces replaces the next one.
        **kwargs: Extra model inputs passed to every forward call.

    Yields:
        Tuple[int, mx.array]: The next token id and its vector of log
          probabilities.

    Raises:
        ValueError: ``max_tokens`` is not a non-negative integer.
        TypeError: A keyword names a removed sampling or cache option.
    """

    if removed := _REMOVED_OPTIONS.intersection(kwargs):
        raise TypeError(
            f"generate_step() got an unexpected keyword argument {min(removed)!r}"
        )
    if type(max_tokens) is not int or max_tokens < 0:
        raise ValueError("max_tokens must be a non-negative integer")

    language_model = model.language_model

    temperature = clamp_temperature(temperature)
    if sampler is None:
        if seed is not None and temperature > 0:
            sampler = PositionedTargetSampler(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
            )
        else:
            sampler = make_sampler(temp=temperature, top_p=top_p, top_k=top_k)

    processors = logits_processors or []
    sample_target = getattr(sampler, "sample_target", None)

    y = input_ids
    history: mx.array | None = None
    target_sample_position = 0

    # Create the KV cache for generation
    if prompt_cache is None:
        created_cache = cache.make_prompt_cache(language_model)
        if not is_cache_entry_list(created_cache):
            raise TypeError(
                "Generation requires cache entries exposing state and metadata"
            )
        prompt_cache = created_cache
    assert prompt_cache is not None

    def _step(y: mx.array, inputs_embeds: mx.array | None = None):
        nonlocal history, kwargs, target_sample_position

        step_kwargs = {
            **kwargs,
            "logits_to_keep": 1,
        }

        with mx.stream(generation_stream()):
            if "decoder_input_ids" in step_kwargs:
                outputs = language_model(
                    cache=prompt_cache,
                    **step_kwargs,
                )
            else:
                outputs = language_model(
                    y,
                    inputs_embeds=inputs_embeds,
                    cache=prompt_cache,
                    **step_kwargs,
                )

            logits = outputs.logits[:, -1, :]

            if processors:
                fed = y.flatten()
                history = fed if history is None else mx.concatenate([history, fed])
                for processor in processors:
                    logits = processor(history, logits)

            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            if callable(sample_target):
                sampled = sample_target(logprobs, position=target_sample_position)
                if not isinstance(sampled, mx.array):
                    raise TypeError("Position-aware samplers must return an MLX array")
                y = sampled
            else:
                y = sampler(logprobs)
            target_sample_position += 1

            kwargs = {
                key: kwargs[key]
                for key in getattr(model, "generation_persistent_kwargs", ())
                if key in kwargs
            }

            return y, logprobs.squeeze(0) if logprobs.shape[0] == 1 else logprobs

    with mx.stream(generation_stream()):
        # A reused prompt cache leaves only the uncached suffix here. Embedding
        # helpers see only that suffix and may return local positions, so
        # explicit caller metadata takes precedence over their derived values.
        explicit_prompt_metadata = {
            key: kwargs[key]
            for key in (
                "attention_mask_4d",
                "prompt_key_validity",
                "prompt_image_blocks",
            )
            if kwargs.get(key) is not None
        }
        # Get input embeddings (handles both multimodal and text-only)
        get_input_embeddings = model.get_input_embeddings
        if not callable(get_input_embeddings):
            raise TypeError("Generation model must implement get_input_embeddings")
        embedding_output = get_input_embeddings(
            input_ids, pixel_values, mask=mask, **kwargs
        )

        inputs_embeds = embedding_output.inputs_embeds

        kwargs.update(
            {
                k: v
                for k, v in embedding_output.to_dict().items()
                if k != "inputs_embeds" and v is not None
            }
        )
        kwargs.update(explicit_prompt_metadata)
        if explicit_prompt_metadata.get("attention_mask_4d") is not None:
            # An explicit dense mask replaces the embedding helper's compact
            # metadata, preserving the existing caller-supplied mask interface.
            kwargs.pop("prompt_key_validity", None)
            kwargs.pop("prompt_image_blocks", None)
        policy_kwargs = kwargs
        prefill_step_size = default_prefill_step_size_for_offload(
            model, prefill_step_size, DEFAULT_PREFILL_STEP_SIZE
        )
        if prefill_step_size is not None and not chunked_prefill_enabled(
            model,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            prompt_cache=prompt_cache,
            prefill_kwargs=policy_kwargs,
        ):
            prefill_step_size = None
        # Chunk whenever there is more than one prompt token left to process.
        # The chunk loop discards its output, so the [B, N, vocab] logits are
        # never evaluated; the unchunked path feeds the whole prompt to _step,
        # which reads logits[:, -1, :] and so materializes every row. Gating on
        # prefill_step_size made short prompts peak higher than long ones.
        prefill_sizes = plan_prefill_chunks(
            model,
            step_size=prefill_step_size,
            sequence_length=inputs_embeds.shape[1],
            prompt_cache=prompt_cache,
            prefill_kwargs=kwargs,
        )
        if prefill_sizes:
            # Chunked prefill with embeddings
            total_tokens = inputs_embeds.shape[1]
            with tqdm(
                total=total_tokens, desc="Prefill", unit="tok", disable=not verbose
            ) as pbar:
                for n_to_process in prefill_sizes:
                    chunk_kwargs = {
                        **kwargs,
                        "logits_to_keep": 1,
                    }
                    chunk_output = language_model(
                        inputs=input_ids[:, :n_to_process],
                        inputs_embeds=inputs_embeds[:, :n_to_process],
                        cache=prompt_cache,
                        **chunk_kwargs,
                    )
                    del chunk_output
                    evaluate([c.state for c in prompt_cache])
                    inputs_embeds = inputs_embeds[:, n_to_process:]
                    input_ids = input_ids[:, n_to_process:]
                    mx.clear_cache()
                    pbar.update(n_to_process)

        y, logprobs = _step(input_ids, inputs_embeds=inputs_embeds)

    async_evaluate(y, logprobs)

    next_y, next_logprobs = y, logprobs
    n = 0
    while True:
        if n != max_tokens:
            next_y, next_logprobs = _step(y[None])
            async_evaluate(next_y, next_logprobs)
        if n == 0:
            evaluate(y)
        if n == max_tokens:
            break

        if (n + 1) % DEFAULT_CACHE_EVAL_INTERVAL == 0:
            evaluate([c.state for c in prompt_cache])

        token: object = y.item()
        assert isinstance(token, int)
        yield token, logprobs
        if n % 256 == 0:
            mx.clear_cache()

        if thinking_budget_criteria is not None:
            forced_token_id = thinking_budget_criteria.pop_forced_token_id()
            if forced_token_id is not None:
                next_y = mx.array([forced_token_id], dtype=next_y.dtype)
        y, logprobs = next_y, next_logprobs
        n += 1
