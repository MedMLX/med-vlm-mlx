# Copyright 2023-2024 Apple Inc.

"""Samplers shared by generation paths."""

import math
from collections.abc import Callable
from functools import partial

import mlx.core as mx

MIN_SAMPLING_TEMPERATURE = 0.01


def clamp_temperature(temperature: float) -> float:
    """Clamp positive sampling temperatures, preserving zero for greedy decoding."""
    if 0 < temperature < MIN_SAMPLING_TEMPERATURE:
        return MIN_SAMPLING_TEMPERATURE
    return temperature


def validate_sampling(temperature: float, top_p: float, top_k: int) -> None:
    """Validate sampling controls even when decoding is greedy."""
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be nonnegative and finite")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")


def make_sampler(
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
) -> Callable[[mx.array], mx.array]:
    """
    Make a sampler function for use with ``generate_step``.

    Args:
        temp (float): The temperature for sampling, if 0 the argmax is used.
          Positive values below 0.01 are clamped to 0.01. Default: ``0``.
        top_p (float, optional): Nucleus sampling, higher means model considers
          more less likely words.
        top_k (int, optional): The top k tokens ranked by probability to constrain
          the sampling to.

    Returns:
        Callable[mx.array, mx.array]:
            A sampler which takes log-probabilities and returns tokens.
    """
    validate_sampling(temp, top_p, top_k)
    if temp == 0:
        return lambda x: mx.argmax(x, axis=-1)
    # Use the same filters as seeded generation, drawing from the global RNG.
    return PositionedTargetSampler(temperature=temp, top_p=top_p, top_k=top_k).__call__


def apply_top_k(
    logprobs: mx.array,
    top_k: int,
) -> mx.array:
    """
    Sample from only the top K tokens ranked by probability.

    Args:
        logprobs: A vector of log probabilities.
        top_k (int): Top k tokens to sample from.
    """
    vocab_size = logprobs.shape[-1]
    if top_k >= vocab_size:
        return logprobs
    if top_k <= 0:
        raise ValueError(
            f"`top_k` has to be an integer in the (0, {vocab_size}] interval,"
            f" but is {top_k}."
        )
    return _apply_top_k(logprobs, top_k)


@partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)
def _apply_top_k(logprobs: mx.array, top_k: int) -> mx.array:
    mask_idx = mx.argpartition(-logprobs, kth=top_k - 1, axis=-1)[..., top_k:]
    masked_logprobs = mx.put_along_axis(
        logprobs, mask_idx, mx.array(-float("inf"), logprobs.dtype), axis=-1
    )
    return masked_logprobs


@partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)
def apply_top_p(logprobs: mx.array, top_p: float) -> mx.array:
    """
    Apply top-p (nucleus) sampling to logits.

    Args:
        logprobs: A vector of log probabilities.
        top_p: The cumulative probability threshold for top-p filtering.
    Returns:
        Log probabilities with tokens outside the nucleus masked to -inf.
    """
    # An exclusive reverse scan keeps the maximum for any
    # positive top_p without subtracting a tiny probability from 1.
    sorted_logprobs = mx.sort(logprobs, axis=-1)
    sorted_probs = mx.exp(sorted_logprobs.astype(mx.float32))
    mass_above = mx.cumsum(sorted_probs, axis=-1, reverse=True, inclusive=False)
    total_mass = mass_above[..., :1] + sorted_probs[..., :1]
    num_dropped = (mass_above >= top_p * total_mass).sum(axis=-1, keepdims=True)
    num_dropped = mx.minimum(num_dropped, sorted_logprobs.shape[-1] - 1)
    threshold = mx.take_along_axis(sorted_logprobs, num_dropped, axis=-1)
    return mx.where(logprobs < threshold, -float("inf"), logprobs)


def position_seed(seed: int, position: int) -> int:
    """Derive a deterministic 32-bit PRNG seed for a token position."""
    x = (int(seed) ^ 0x9E3779B9) & 0xFFFFFFFF
    x = (x + 0x85EBCA6B) & 0xFFFFFFFF
    x = (x ^ ((int(position) + 1) * 0xC2B2AE35)) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    return int(x & 0xFFFFFFFF)


class PositionedTargetSampler:
    """Sampler with stateless target draws keyed by generated-token position."""

    def __init__(
        self,
        *,
        temperature: float,
        top_p: float,
        top_k: int = 0,
        seed: int | None = 0,
    ):
        self.temperature = clamp_temperature(float(temperature))
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.seed = 0 if seed is None else int(seed)

    def __call__(self, logprobs: mx.array, *, key: mx.array | None = None) -> mx.array:
        if self.top_k > 0:
            logprobs = apply_top_k(logprobs, self.top_k)
        if self.top_p > 0 and self.top_p < 1.0:
            return top_p_sampling(logprobs, self.top_p, self.temperature, key=key)
        return mx.random.categorical(logprobs * (1 / self.temperature), key=key)

    def sample_target(self, logprobs: mx.array, *, position: int) -> mx.array:
        """Draw one token from the PRNG stream keyed by ``seed`` and ``position``.

        ``logprobs`` has shape ``(1, vocab)``. The draw uses the row alone because
        MLX's keyed noise depends on the array shape.
        """
        key = mx.random.key(position_seed(self.seed, position))
        return self(logprobs[0], key=key)[None]


def top_p_sampling(
    logits: mx.array,
    top_p: float,
    temperature: float,
    *,
    key: mx.array | None = None,
) -> mx.array:
    """
    Apply top-p (nucleus) sampling to logits.

    Args:
        logits: The logits from the model's output. Shape [..., vocab];
            commonly [vocab] or [B, vocab].
        top_p: The cumulative probability threshold for top-p filtering.
        temperature: Temperature parameter for softmax distribution reshaping.
            Positive values below 0.01 are clamped to 0.01; zero is greedy.
        key: Optional PRNG key for position-dependent sampling.
    Returns:
        token selected based on the top-p criterion. Shape matches logits
        with the trailing vocab axis removed (e.g. [], [B], or [B, T]).
    """
    if temperature == 0:
        return mx.argmax(logits, axis=-1)
    logits = logits.astype(mx.float32) / clamp_temperature(temperature)
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    if 0 < top_p < 1:
        logprobs = apply_top_p(logprobs, top_p)
    return mx.random.categorical(logprobs, key=key)
