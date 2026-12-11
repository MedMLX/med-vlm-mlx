"""Gemma3 text decoder with image-aware masks and global/sliding-window caches."""

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Optional, cast

import mlx.core as mx
import mlx.nn as nn

from med_vlm_mlx.contracts import AttentionCache, CacheComponent, ModelArgument, evaluate
from med_vlm_mlx.models.base import (
    LanguageModelOutput,
    create_attention_mask,
    kv_sequence_length,
    scaled_dot_product_attention,
)
from med_vlm_mlx.models.cache import BatchRotatingKVCache, KVCache, RotatingKVCache
from med_vlm_mlx.models.gemma3.attention import (
    cached_attention_mask,
    image_aligned_prefill_sizes,
    prompt_position,
)
from med_vlm_mlx.models.gemma3.config import TextConfig
from med_vlm_mlx.models.rope_utils import initialize_rope


@partial(mx.compile, shapeless=True)
def _gemma_rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """Fused Gemma RMS normalization scaling by ``1 + weight``."""
    return mx.fast.rms_norm(x, 1.0 + weight, eps)


@partial(mx.compile, shapeless=True)
def _gelu_mul(gate: mx.array, up: mx.array) -> mx.array:
    """Fused tanh-approximate GELU gating."""
    return nn.gelu_approx(gate) * up


class RMSNorm(nn.Module):
    """Gemma RMS norm: normalized input is scaled by ``1 + weight``.

    The weight starts at one until checkpoint values are loaded.
    """

    def __init__(self, dims: int, eps: float = 1e-5):
        """Create ones-weighted normalization over ``dims`` channels."""
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array):
        """Normalize the last axis and scale by ``1 + weight``."""
        return _gemma_rms_norm(x, self.weight, self.eps)


class Attention(nn.Module):
    """Grouped-query attention for one Gemma3 layer.

    Layers are sliding-window except every ``sliding_window_pattern``-th layer,
    which is global. Sliding layers use the local RoPE base and no RoPE scaling;
    global layers use the global base and ``rope_scaling``.
    """

    def __init__(self, config: TextConfig, layer_idx: int):
        """Create projections, head norms and RoPE for layer ``layer_idx``.

        Layer ``layer_idx`` is sliding-window unless it is every
        ``sliding_window_pattern``-th layer; sliding layers use the local RoPE
        base without scaling, global layers the global base with
        ``rope_scaling``. Projections have no biases.
        """
        super().__init__()

        dim = config.hidden_size
        self.n_heads = n_heads = config.num_attention_heads
        self.n_kv_heads = n_kv_heads = config.num_key_value_heads
        self.repeats = n_heads // n_kv_heads
        self.head_dim = head_dim = config.head_dim
        self.layer_idx = layer_idx

        self.scale = config.query_pre_attn_scalar**-0.5

        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

        self.q_norm = RMSNorm(dims=head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(dims=head_dim, eps=config.rms_norm_eps)
        self.is_sliding = (layer_idx + 1) % config.sliding_window_pattern != 0
        self.window_size = config.sliding_window if self.is_sliding else None

        self.rope = initialize_rope(
            dims=head_dim,
            traditional=config.rope_traditional,
            base=(
                config.rope_local_base_freq
                if self.is_sliding
                else config.rope_global_base_freq
            ),
            scaling_config=None if self.is_sliding else config.rope_scaling,
        )

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: AttentionCache | None = None,
        prompt_mask: mx.array | None = None,
        image_blocks: mx.array | None = None,
        *,
        prompt_offset: int | None = None,
        mask_cache: dict[tuple[bool, int, int, int], mx.array] | None = None,
    ) -> mx.array:
        """Attend over ``x`` of shape ``(batch, length, hidden)``.

        Args:
            x: Normalized hidden states.
            mask: Mask or MLX ``"causal"`` sentinel, used only when
                ``prompt_mask`` is ``None``. An array is trimmed to the last
                ``key_len`` columns. A sliding layer adds its window to the
                sentinel natively, which requires temporally ordered keys.
            cache: Layer KV cache. RoPE positions start at ``cache.offset``.
            prompt_mask: Dense prompt mask or compact key validity. When given
                it replaces ``mask``; this layer builds only its Q-by-K slice.
            image_blocks: Compact image IDs paired with two-dimensional validity.

        Raises:
            ValueError: If ``prompt_mask`` is combined with a rotating cache that
                has ``keep > 0``, because the mask assumes a pure sliding window.
        """
        if (
            prompt_mask is not None
            and isinstance(cache, (RotatingKVCache, BatchRotatingKVCache))
            and getattr(cache, "keep", 0)
        ):
            raise ValueError(
                "Gemma image attention requires a rotating cache with keep=0"
            )
        B, L, _ = x.shape
        queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        queries = mx.transpose(
            mx.reshape(queries, (B, L, self.n_heads, -1)), (0, 2, 1, 3)
        )

        keys = mx.transpose(mx.reshape(keys, (B, L, self.n_kv_heads, -1)), (0, 2, 1, 3))
        values = mx.transpose(
            mx.reshape(values, (B, L, self.n_kv_heads, -1)), (0, 2, 1, 3)
        )

        queries = self.q_norm(queries)
        keys = self.k_norm(keys)

        # RoPE excludes each row's left padding; the prompt mask uses shared
        # padded columns. A batched cache therefore supplies two coordinates.
        offset = (
            (prompt_position(cache) if prompt_offset is None else prompt_offset)
            if prompt_mask is not None
            else 0
        )
        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        if prompt_mask is not None:
            # A full rotating cache returns keys in ring-buffer order during
            # single-token decode, so roll the mask columns to match.
            key_len = kv_sequence_length(keys)
            rotation = (
                cache.position % cache.max_size
                if isinstance(cache, (RotatingKVCache, BatchRotatingKVCache))
                and L == 1
                and key_len == cache.max_size
                and (not isinstance(cache, BatchRotatingKVCache) or cache.rotated)
                else 0
            )
            cache_key = (self.is_sliding, offset, key_len, rotation)
            if mask_cache is not None and cache_key in mask_cache:
                mask = mask_cache[cache_key]
            else:
                mask = cached_attention_mask(
                    prompt_mask,
                    offset,
                    L,
                    key_len,
                    self.window_size,
                    rotation,
                    image_blocks=image_blocks,
                )
                if mask_cache is not None:
                    mask_cache[cache_key] = mask
        elif isinstance(mask, mx.array):
            key_len = kv_sequence_length(keys)
            if mask.shape[-1] != key_len:
                mask = mask[..., -key_len:]

        output = scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache,
            scale=self.scale,
            mask=mask,
            window_size=self.window_size if isinstance(mask, str) else None,
        )
        output = mx.reshape(mx.transpose(output, (0, 2, 1, 3)), (B, L, -1))
        return self.o_proj(output)


class MLP(nn.Module):
    """Gemma3 gated feed-forward block."""

    def __init__(self, dim: int, hidden_dim: int):
        """Create the gate, up and down projections without biases."""
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        """Apply the gated tanh-approximate GELU feed-forward."""
        # Gemma uses the tanh-approximate GELU (``gelu_pytorch_tanh`` in
        # Transformers, the default of ``jax.nn.gelu``), not the exact erf form.
        return self.down_proj(_gelu_mul(self.gate_proj(x), self.up_proj(x)))


@partial(mx.compile, shapeless=True)
def clip_residual(x: mx.array, y: mx.array | None = None):
    """Return ``x`` or ``x + y``, saturated to the float16 range for float16 input.

    Float16 overflows to infinity above 65504, which large activations can
    exceed. For float16 the sum is formed in float32 and clipped to the finite
    range before casting back. Other dtypes pass through unchanged.
    """
    bound = mx.finfo(mx.float16).max
    if y is None:
        if x.dtype == mx.float16:
            return mx.clip(x.astype(mx.float32), -bound, bound).astype(mx.float16)
        else:
            return x

    if x.dtype != mx.float16:
        return x + y

    return mx.clip(x.astype(mx.float32) + y.astype(mx.float32), -bound, bound).astype(
        mx.float16
    )


@partial(mx.compile, shapeless=True)
def _post_norm_clip_residual(
    residual: mx.array,
    branch: mx.array,
    weight: mx.array,
    eps: float,
) -> mx.array:
    """Apply Gemma post-norm and float16-safe residual addition in one graph."""
    return clip_residual(residual + mx.fast.rms_norm(branch, 1.0 + weight, eps))


class TransformerBlock(nn.Module):
    """One Gemma3 decoder layer: attention, MLP and four RMS norms."""

    def __init__(self, config: TextConfig, layer_idx: int):
        """Build attention, MLP and normalization layers for ``layer_idx``."""
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.self_attn = Attention(config, layer_idx)
        self.mlp = MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: KVCache | RotatingKVCache | AttentionCache | None = None,
        prompt_mask: mx.array | None = None,
        image_blocks: mx.array | None = None,
        *,
        prompt_offset: int | None = None,
        mask_cache: dict[tuple[bool, int, int, int], mx.array] | None = None,
    ) -> mx.array:
        """Apply the attention and MLP residual blocks to ``x``.

        ``x`` has shape ``(batch, length, hidden)``. Inputs and residual sums
        are saturated to the finite float16 range before each addition.
        """
        # Clip inputs and residual sums to the finite float16 range. The sums
        # below are formed before the one-argument clip, in their input dtype.
        x = clip_residual(x)

        # Self-attention block
        r = self.self_attn(
            self.input_layernorm(x),
            mask,
            cache,
            prompt_mask,
            image_blocks,
            prompt_offset=prompt_offset,
            mask_cache=mask_cache,
        )
        h = _post_norm_clip_residual(
            x,
            r,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
        )

        # MLP block
        r = self.mlp(self.pre_feedforward_layernorm(h))
        return _post_norm_clip_residual(
            h,
            r,
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.eps,
        )


class Gemma3Model(nn.Module):
    """Gemma3 decoder stack: embedding, transformer blocks and final norm.

    ``scale_inputs_embeds`` controls whether caller-supplied ``inputs_embeds``
    are multiplied by ``sqrt(hidden_size)`` (rounded through bfloat16). Token
    embeddings looked up from ``inputs`` are always scaled.
    """

    def __init__(self, config: TextConfig, scale_inputs_embeds: bool = True):
        """Create token embeddings, ``num_hidden_layers`` blocks and the final norm."""
        super().__init__()
        self.config = config
        self.scale_inputs_embeds = scale_inputs_embeds
        self.vocab_size = config.vocab_size
        self.window_size = config.sliding_window
        self.sliding_window_pattern = config.sliding_window_pattern
        self.num_hidden_layers = config.num_hidden_layers
        assert self.vocab_size > 0
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            TransformerBlock(config=config, layer_idx=layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ]
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._prompt_meta_cache: tuple[mx.array, mx.array, bool, bool] | None = None

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: mx.array | None = None,
        mask: mx.array | None = None,
        cache: Sequence[AttentionCache | None] | None = None,
        attention_mask_4d: mx.array | None = None,
        prompt_key_validity: mx.array | None = None,
        prompt_image_blocks: mx.array | None = None,
    ):
        """Run the decoder and return normalized hidden states.

        With neither mask supplied, per-layer causal (global) or sliding-window
        masks are derived from the caches.

        Args:
            inputs: Token IDs, ``(batch, length)``; used only for the embedding
                lookup when ``inputs_embeds`` is ``None``.
            inputs_embeds: Optional embeddings, ``(batch, length, hidden)``;
                scaled here only when ``scale_inputs_embeds`` is enabled.
            mask: Explicit attention mask shared by all layers.
            cache: One cache per layer; ``None`` entries mean no cache. The
                sequence must match the layer count.
            attention_mask_4d: Boolean ``(batch, 1, prompt, prompt)`` prompt
                mask from ``image_attention_mask``; each layer slices it for the
                current cache window.
            prompt_key_validity: Compact boolean ``(batch, prompt)`` key validity.
            prompt_image_blocks: Compact int32 IDs, positive within image blocks
                and zero for text. Supply both compact arrays together, without
                ``attention_mask_4d``.

        Returns:
            Hidden states of shape ``(batch, length, hidden)``.

        Raises:
            ValueError: If the cache count differs from the layer count, or both
                ``mask`` and ``attention_mask_4d`` are given.
                When ``inputs_embeds`` is supplied, also raised if the prompt
                mask does not cover the cached prompt or this step's keys end
                inside a bidirectional image block.
        """
        if cache is not None and len(cache) != len(self.layers):
            raise ValueError("Gemma cache count must match the layer count")
        if (prompt_key_validity is None) != (prompt_image_blocks is None):
            raise ValueError(
                "Gemma compact attention requires validity and image blocks together"
            )
        if attention_mask_4d is not None and prompt_key_validity is not None:
            raise ValueError(
                "Provide dense or compact Gemma prompt attention, not both"
            )
        if (
            prompt_key_validity is not None
            and prompt_image_blocks is not None
            and (
                prompt_key_validity.ndim != 2
                or prompt_key_validity.dtype != mx.bool_
                or prompt_image_blocks.shape != prompt_key_validity.shape
                or prompt_image_blocks.dtype != mx.int32
            )
        ):
            raise ValueError(
                "Gemma compact attention requires matching boolean/int32 [batch, prompt] metadata"
            )
        prompt_mask = (
            attention_mask_4d if attention_mask_4d is not None else prompt_key_validity
        )
        embedded_tokens = inputs_embeds is None
        if inputs_embeds is None:
            h = self.embed_tokens(inputs)
        else:
            h = inputs_embeds

        if embedded_tokens or self.scale_inputs_embeds:
            h = h * mx.array(self.config.hidden_size**0.5, mx.bfloat16).astype(h.dtype)

        if cache is None:
            cache = [None] * len(self.layers)

        global_cache = next(
            (
                c
                for layer, c in zip(self.layers, cache)
                if not layer.self_attn.is_sliding
            ),
            None,
        )
        local_cache = next(
            (c for layer, c in zip(self.layers, cache) if layer.self_attn.is_sliding),
            None,
        )

        all_valid = False
        has_images = True
        if prompt_key_validity is not None and prompt_image_blocks is not None:
            in_cached_decode = (
                inputs_embeds is None
                and h.shape[1] == 1
                and any(c is not None for c in cache)
            )
            cached_meta = self._prompt_meta_cache
            if (
                in_cached_decode
                and cached_meta is not None
                and cached_meta[0] is prompt_key_validity
                and cached_meta[1] is prompt_image_blocks
            ):
                all_valid, has_images = cached_meta[2], cached_meta[3]
            else:
                all_valid_arr = mx.all(prompt_key_validity)
                has_images_arr = mx.any(prompt_image_blocks > 0)
                evaluate(all_valid_arr, has_images_arr)
                all_valid, has_images = (
                    bool(all_valid_arr.item()),
                    bool(has_images_arr.item()),
                )
                self._prompt_meta_cache = (
                    prompt_key_validity,
                    prompt_image_blocks,
                    all_valid,
                    has_images,
                )

        global_offset: int | None = None
        local_offset: int | None = None
        if prompt_mask is not None:
            for c in cache:
                if isinstance(c, (RotatingKVCache, BatchRotatingKVCache)) and getattr(
                    c, "keep", 0
                ):
                    raise ValueError(
                        "Gemma image attention requires a rotating cache with keep=0"
                    )
            global_offset = prompt_position(
                global_cache
                if global_cache is not None
                else (cache[0] if cache else None)
            )
            if inputs_embeds is not None:
                # A True entry right of this step's last key means a query here would
                # need a later key of its image block, which does not exist yet:
                # the step boundary splits that block.
                end = global_offset + h.shape[1]
                if end > prompt_mask.shape[-1]:
                    raise ValueError(
                        "Gemma prefill mask must cover the complete cached prompt"
                    )
                if (
                    prompt_image_blocks is not None
                    and has_images
                    and end < prompt_image_blocks.shape[1]
                ):
                    splits_image = bool(
                        mx.any(
                            (prompt_image_blocks[:, end - 1] > 0)
                            & (
                                prompt_image_blocks[:, end - 1]
                                == prompt_image_blocks[:, end]
                            )
                        ).item()
                    )
                elif attention_mask_4d is not None:
                    splits_image = bool(
                        mx.any(attention_mask_4d[:, :, global_offset:end, end:]).item()
                    )
                else:
                    splits_image = False
                if splits_image:
                    raise ValueError(
                        "Gemma prefill boundary splits a bidirectional image block"
                    )

            if mask is not None:
                raise ValueError("Provide either mask or attention_mask_4d, not both")

            if prompt_key_validity is not None and all_valid:
                prompt_length = prompt_key_validity.shape[1]
                if not has_images:
                    prompt_mask = None
                    prompt_image_blocks = None
                elif global_offset >= prompt_length:
                    if (
                        local_cache is None
                        or not isinstance(local_cache, BatchRotatingKVCache)
                        or not local_cache.has_left_padding()
                    ):
                        prompt_mask = None
                        prompt_image_blocks = None
                    else:
                        local_offset = prompt_position(local_cache)
                        if local_offset >= prompt_length:
                            prompt_mask = None
                            prompt_image_blocks = None

        global_mask = sliding_window_mask = None
        if mask is None and prompt_mask is None:
            global_mask = create_attention_mask(h, global_cache)
            if h.shape[1] > 1 and (
                local_cache is None
                or isinstance(local_cache, (KVCache, RotatingKVCache))
            ):
                # Multi-token steps fetch keys in temporal order, so the
                # sliding layers apply their window natively in SDPA.
                sliding_window_mask = "causal"
            else:
                sliding_window_mask = create_attention_mask(
                    h, local_cache, window_size=self.window_size
                )
        elif (
            prompt_mask is not None and local_offset is None and local_cache is not None
        ):
            if local_cache is global_cache or (
                isinstance(local_cache, RotatingKVCache)
                and isinstance(global_cache, KVCache)
                and local_cache.offset == global_cache.offset
            ):
                local_offset = global_offset
            else:
                local_offset = prompt_position(local_cache)

        mask_cache: dict[tuple[bool, int, int, int], mx.array] | None = (
            {} if prompt_mask is not None else None
        )
        for i, (layer, c) in enumerate(zip(self.layers, cache)):
            is_global = (
                i % self.sliding_window_pattern == self.sliding_window_pattern - 1
            )

            local_mask = mask
            layer_offset: int | None = None
            if mask is None and prompt_mask is None and is_global:
                local_mask = global_mask
            elif mask is None and prompt_mask is None:
                local_mask = sliding_window_mask
            elif prompt_mask is not None:
                ref_cache = global_cache if is_global else local_cache
                ref_offset = global_offset if is_global else local_offset
                if c is None and ref_cache is None:
                    layer_offset = 0
                elif c is ref_cache:
                    layer_offset = ref_offset
                elif (
                    (
                        isinstance(c, KVCache)
                        and isinstance(ref_cache, KVCache)
                        and c.offset == ref_cache.offset
                    )
                    or (
                        isinstance(c, RotatingKVCache)
                        and isinstance(ref_cache, RotatingKVCache)
                        and c.offset == ref_cache.offset
                    )
                    or (
                        isinstance(c, BatchRotatingKVCache)
                        and isinstance(ref_cache, BatchRotatingKVCache)
                        and c.buffer_offset == ref_cache.buffer_offset
                    )
                ):
                    layer_offset = ref_offset

            h = layer(
                h,
                local_mask,
                c,
                prompt_mask,
                prompt_image_blocks,
                prompt_offset=layer_offset,
                mask_cache=mask_cache,
            )

        return self.norm(h)


class LanguageModel(nn.Module):
    """Gemma3 decoder stack plus its vocabulary projection."""

    def __init__(self, config: TextConfig):
        """Create the decoder and a bias-free output projection."""
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.model = Gemma3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def chunked_prefill_policy(
        self,
        *,
        prefill_kwargs: Mapping[str, ModelArgument] | None = None,
        **kwargs: object,
    ) -> bool:
        """Allow aligned compact prompts; keep explicit bidirectional masks whole.

        The HTTP batcher receives this decoder without the outer vision model's
        policy. Future-visible entries identify image blocks in its prepared mask.
        Compact prompts use ``prefill_chunk_sizes`` to align image boundaries.
        """
        mask = (prefill_kwargs or {}).get("attention_mask_4d")
        if mask is not None and not isinstance(mask, mx.array):
            raise TypeError("Gemma prompt attention must be an MLX array")
        has_image_blocks = isinstance(mask, mx.array) and bool(
            mx.any(mx.triu(mask, k=1)).item()
        )
        return not has_image_blocks

    def prefill_chunk_sizes(
        self,
        *,
        step_size: int,
        sequence_length: int,
        prompt_cache: Sequence[CacheComponent] | None,
        prefill_kwargs: Mapping[str, ModelArgument],
    ) -> list[int]:
        """Keep every row's bidirectional image block in one prefill forward."""
        blocks = prefill_kwargs.get("prompt_image_blocks")
        if blocks is not None and not isinstance(blocks, mx.array):
            raise TypeError("Gemma image blocks must be an MLX array")
        first_cache = prompt_cache[0] if prompt_cache else None
        offset = prompt_position(cast(AttentionCache | None, first_cache))
        return image_aligned_prefill_sizes(blocks, offset, sequence_length, step_size)

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: mx.array | None = None,
        cache: Sequence[AttentionCache | None] | None = None,
        attention_mask_4d: mx.array | None = None,
        prompt_key_validity: mx.array | None = None,
        prompt_image_blocks: mx.array | None = None,
        **kwargs: ModelArgument,
    ):
        """Run the decoder and project hidden states to vocabulary logits."""
        out = self.model(
            inputs,
            inputs_embeds=inputs_embeds,
            mask=mask,
            cache=cache,
            attention_mask_4d=attention_mask_4d,
            prompt_key_validity=prompt_key_validity,
            prompt_image_blocks=prompt_image_blocks,
        )
        logits_to_keep = kwargs.get("logits_to_keep")
        if isinstance(logits_to_keep, int) and 0 < logits_to_keep < out.shape[1]:
            out = out[:, -logits_to_keep:, :]
        out = self.lm_head(out)
        return LanguageModelOutput(logits=out)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """Supply an omitted tied head without replacing a saved output head.

        The loader passes the full multimodal checkpoint namespace here.
        Checking an unprefixed key would overwrite an existing native head
        with the input embedding on every load.
        """
        sanitized = {
            k: v for k, v in weights.items() if "self_attn.rotary_emb.inv_freq" not in k
        }
        head_key = "language_model.lm_head.weight"
        if head_key not in sanitized:
            sanitized[head_key] = sanitized["language_model.model.embed_tokens.weight"]
        return sanitized

    @property
    def layers(self):
        """Return the decoder blocks in execution order."""
        return self.model.layers

    @property
    def head_dim(self):
        """Return the per-head width from the text config."""
        return self.config.head_dim

    @property
    def n_kv_heads(self):
        """Return the number of key/value heads from the text config."""
        return self.config.num_key_value_heads

    def make_cache(self):
        """Return per-layer caches: ``KVCache`` (global) or ``RotatingKVCache``.

        Sliding layers get a rotating cache of ``sliding_window`` entries with
        ``keep=0``, which the image attention mask requires because it assumes a
        pure sliding window.
        """
        caches: list[KVCache | RotatingKVCache] = []
        for i in range(self.config.num_hidden_layers):
            if (
                i % self.config.sliding_window_pattern
                == self.config.sliding_window_pattern - 1
            ):
                caches.append(KVCache())
            else:
                caches.append(
                    RotatingKVCache(
                        max_size=self.config.sliding_window,
                        keep=0,
                    )
                )
        return caches
