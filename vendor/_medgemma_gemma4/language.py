from collections.abc import Callable, Sequence
from functools import lru_cache, partial
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx.nn import RMSNorm

from _medgemma_gemma4.config import TextConfig
from _medgemma_gemma4.rope import initialize_rope
from med_vlm_mlx.contracts import JSONValue, ModelArgument
from med_vlm_mlx.models.base import (
    LanguageModelOutput,
    create_attention_mask,
    create_causal_mask,
    scaled_dot_product_attention,
)
from med_vlm_mlx.models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    KVCache,
    RotatingKVCache,
)


@partial(mx.compile, shapeless=True)
def geglu(gate: mx.array, x: mx.array) -> mx.array:
    return nn.gelu_approx(gate) * x


@partial(mx.compile, shapeless=True)
def _post_norm_residual(residual: mx.array, h: mx.array, weight: mx.array, eps: float) -> mx.array:
    return residual + mx.fast.rms_norm(h, weight, eps)


@partial(mx.compile, shapeless=True)
def _post_norm_residual_scale(
    residual: mx.array,
    h: mx.array,
    weight: mx.array,
    eps: float,
    layer_scalar: mx.array,
) -> mx.array:
    return (residual + mx.fast.rms_norm(h, weight, eps)) * layer_scalar


@partial(mx.compile, shapeless=True)
def _experts_combine(y: mx.array, top_k_weights: mx.array) -> mx.array:
    return (mx.expand_dims(top_k_weights, -1) * y).sum(-2)


@lru_cache(maxsize=8)
def _make_router_topk(
    top_k: int,
) -> Callable[[mx.array, mx.array], tuple[mx.array, mx.array]]:
    @mx.compile
    def _topk(
        expert_scores: mx.array, per_expert_scale: mx.array
    ) -> tuple[mx.array, mx.array]:
        top_k_indices = mx.argpartition(expert_scores, kth=-top_k, axis=-1)[..., -top_k:]
        top_k_indices = mx.stop_gradient(top_k_indices)
        top_k_weights = mx.take_along_axis(expert_scores, top_k_indices, axis=-1)
        top_k_weights = mx.softmax(top_k_weights, axis=-1)
        top_k_weights = top_k_weights * per_expert_scale[top_k_indices]
        return top_k_indices, top_k_weights

    return _topk


class RMSNormNoScale(nn.Module):
    """RMSNorm without learnable scale (with_scale=False, scale_shift=0.0)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, None, self.eps)


class RMSNormZeroShift(nn.Module):
    """Gemma4 RMSNorm with scale_shift=0.0 (weight used directly, no +1 offset)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


@partial(mx.compile, shapeless=True)
def logit_softcap(softcap: float, x: mx.array) -> mx.array:
    return mx.tanh(x / softcap) * softcap


class MLP(nn.Module):
    def __init__(self, config: TextConfig, layer_idx: int = 0):
        super().__init__()
        first_kv_shared_layer_idx = config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )
        is_kv_shared_layer = layer_idx >= first_kv_shared_layer_idx > 0
        use_double_wide = (
            getattr(config, "use_double_wide_mlp", False) and is_kv_shared_layer
        )
        intermediate_size = config.intermediate_size * (2 if use_double_wide else 1)

        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(geglu(self.gate_proj(x), self.up_proj(x)))


class Router(nn.Module):
    """Expert router: norm -> scale -> project -> top-k -> renormalize."""

    def __init__(self, config: TextConfig):
        super().__init__()
        if config.num_experts is None or config.top_k_experts is None:
            raise ValueError("Router requires num_experts and top_k_experts in TextConfig")
        self.config = config
        self.num_experts = config.num_experts
        self.top_k_experts = config.top_k_experts
        self.eps = config.rms_norm_eps
        self.proj = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        self.scale = mx.ones((config.hidden_size,))
        self.per_expert_scale = mx.ones((self.num_experts,))
        self._root_size = config.hidden_size**-0.5
        self._scaled_weight_cache: tuple[mx.array, mx.array] | None = None

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        cached = self._scaled_weight_cache
        if cached is not None and cached[0] is self.scale:
            scaled_weight = cached[1]
        else:
            scaled_weight = self.scale * self._root_size
            self._scaled_weight_cache = (self.scale, scaled_weight)
        x = mx.fast.rms_norm(x, scaled_weight, self.eps)
        expert_scores = self.proj(x)
        return _make_router_topk(self.top_k_experts)(
            expert_scores, self.per_expert_scale
        )


class GeGLU(nn.Module):
    """GELU-gated linear unit activation for SwitchGLU."""

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return geglu(gate, x)


class Experts(nn.Module):
    """Sparse MoE using SwitchGLU with gather_mm."""

    def __init__(self, config: TextConfig):
        super().__init__()
        from _medgemma_gemma4.experts import SwitchGLU

        if config.num_experts is None or config.moe_intermediate_size is None:
            raise ValueError(
                "Experts requires num_experts and moe_intermediate_size in TextConfig"
            )
        self.switch_glu = SwitchGLU(
            input_dims=config.hidden_size,
            hidden_dims=config.moe_intermediate_size,
            num_experts=config.num_experts,
            activation=GeGLU(),
            bias=False,
        )

    def __call__(
        self, x: mx.array, top_k_indices: mx.array, top_k_weights: mx.array
    ) -> mx.array:
        y = self.switch_glu(x, top_k_indices)
        return _experts_combine(y, top_k_weights)


class Attention(nn.Module):
    def __init__(
        self,
        config: TextConfig,
        layer_idx: int,
        kv_shared_only: bool = False,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if config.layer_types is None:
            raise ValueError("Attention requires layer_types in TextConfig")
        self.layer_type = config.layer_types[layer_idx]
        self.is_sliding = self.layer_type == "sliding_attention"
        self.kv_shared_only = kv_shared_only

        self.head_dim = (
            config.global_head_dim
            if self.layer_type == "full_attention"
            and hasattr(config, "global_head_dim")
            and config.global_head_dim
            else config.head_dim
        )

        dim = config.hidden_size
        self.n_heads = config.num_attention_heads

        # K-eq-V for full attention layers (26B/31B models)
        self.use_k_eq_v = (
            getattr(config, "attention_k_eq_v", False) and not self.is_sliding
        )
        if (
            not self.is_sliding
            and config.num_global_key_value_heads is not None
            and (self.use_k_eq_v or config.per_layer_config is not None)
        ):
            self.n_kv_heads = config.num_global_key_value_heads
        else:
            self.n_kv_heads = config.num_key_value_heads

        self.scale = 1.0

        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        if not kv_shared_only:
            self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
            if not self.use_k_eq_v:
                self.v_proj = nn.Linear(
                    dim, self.n_kv_heads * self.head_dim, bias=False
                )
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if not kv_shared_only:
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.v_norm = RMSNormNoScale(self.head_dim, eps=config.rms_norm_eps)

        # RoPE (with partial rotation support)
        layer_key = "sliding_attention" if self.is_sliding else "full_attention"
        rope_params: dict[str, JSONValue] = (config.rope_parameters or {}).get(
            layer_key, {}
        )
        raw_theta = rope_params.get("rope_theta", 10000.0)
        rope_theta = (
            float(raw_theta)
            if isinstance(raw_theta, (int, float)) and not isinstance(raw_theta, bool)
            else 10000.0
        )

        self.rope = initialize_rope(
            dims=self.head_dim,
            traditional=config.rope_traditional,
            base=rope_theta,
            scaling_config=rope_params,
            max_position_embeddings=config.max_position_embeddings,
        )

        # KV sharing (2B/4B models)
        first_kv_shared_layer_idx = config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )
        self.is_kv_shared_layer = layer_idx >= first_kv_shared_layer_idx > 0

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: KVCache | RotatingKVCache | BatchKVCache | BatchRotatingKVCache | None = None,
        shared_kv: tuple[mx.array, mx.array] | None = None,
        offset: int | mx.array | None = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array], int | mx.array]:
        B, L, _ = x.shape

        queries = mx.reshape(self.q_proj(x), (B, L, self.n_heads, self.head_dim))
        queries = self.q_norm(queries)

        if shared_kv is not None:
            keys, values = shared_kv
            resolved_offset: int | mx.array = 0 if offset is None else offset
        else:
            keys = mx.reshape(self.k_proj(x), (B, L, self.n_kv_heads, self.head_dim))

            # k_eq_v: values from raw k_proj (before k_norm)
            if self.use_k_eq_v:
                values = keys
            else:
                values = mx.reshape(
                    self.v_proj(x), (B, L, self.n_kv_heads, self.head_dim)
                )

            resolved_offset = cache.offset if cache is not None else 0

            keys = self.k_norm(keys)
            keys = mx.transpose(keys, (0, 2, 1, 3))
            keys = self.rope(keys, offset=resolved_offset)

            values = self.v_norm(values)
            values = mx.transpose(values, (0, 2, 1, 3))

            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)

        queries = mx.transpose(queries, (0, 2, 1, 3))
        queries = self.rope(queries, offset=resolved_offset)

        window_size = (
            self.config.sliding_window
            if (self.is_sliding and isinstance(mask, str) and mask == "causal")
            else None
        )
        output = scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache=cache,
            scale=self.scale,
            mask=mask,
            window_size=window_size,
        )
        output = mx.reshape(mx.transpose(output, (0, 2, 1, 3)), (B, L, -1))

        return self.o_proj(output), (keys, values), resolved_offset


class DecoderLayer(nn.Module):
    def __init__(
        self,
        config: TextConfig,
        layer_idx: int,
        kv_shared_only: bool = False,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if config.layer_types is None:
            raise ValueError("DecoderLayer requires layer_types in TextConfig")
        self.layer_type = config.layer_types[layer_idx]
        self.self_attn = Attention(config, layer_idx, kv_shared_only=kv_shared_only)
        self.mlp = MLP(config, layer_idx)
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

        # MoE (26B model)
        self.enable_moe = getattr(config, "enable_moe_block", False)
        if self.enable_moe:
            self.router = Router(config)
            self.experts = Experts(config)
            self.post_feedforward_layernorm_1 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.post_feedforward_layernorm_2 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.pre_feedforward_layernorm_2 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )

        # Per-layer input gating (2B/4B models)
        self.hidden_size_per_layer_input = getattr(
            config, "hidden_size_per_layer_input", 0
        )
        if self.hidden_size_per_layer_input:
            self.per_layer_input_gate = nn.Linear(
                config.hidden_size, self.hidden_size_per_layer_input, bias=False
            )
            self.per_layer_projection = nn.Linear(
                self.hidden_size_per_layer_input, config.hidden_size, bias=False
            )
            self.post_per_layer_input_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.per_layer_input_gate = None
            self.per_layer_projection = None
            self.post_per_layer_input_norm = None

        # Layer scalar (all text layers)
        self.layer_scalar = mx.ones((1,))

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: KVCache | RotatingKVCache | BatchKVCache | BatchRotatingKVCache | None = None,
        per_layer_input: mx.array | None = None,
        shared_kv: tuple[mx.array, mx.array] | None = None,
        offset: int | mx.array | None = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array], int | mx.array]:
        residual = x

        h = self.input_layernorm(x)
        h, shared_kv, offset = self.self_attn(
            h, mask, cache, shared_kv=shared_kv, offset=offset
        )
        h = _post_norm_residual(
            residual,
            h,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
        )

        residual = h

        if self.enable_moe:
            h1 = self.pre_feedforward_layernorm(h)
            h1 = self.mlp(h1)
            h1 = self.post_feedforward_layernorm_1(h1)

            top_k_indices, top_k_weights = self.router(h)
            h2 = self.pre_feedforward_layernorm_2(h)
            h2 = self.experts(h2, top_k_indices, top_k_weights)
            h2 = self.post_feedforward_layernorm_2(h2)

            h = h1 + h2
        else:
            h = self.pre_feedforward_layernorm(h)
            h = self.mlp(h)

        has_pli = (
            self.per_layer_input_gate is not None
            and self.per_layer_projection is not None
            and self.post_per_layer_input_norm is not None
            and per_layer_input is not None
        )
        if not has_pli:
            return (
                _post_norm_residual_scale(
                    residual,
                    h,
                    self.post_feedforward_layernorm.weight,
                    self.post_feedforward_layernorm.eps,
                    self.layer_scalar,
                ),
                shared_kv,
                offset,
            )

        h = _post_norm_residual(
            residual,
            h,
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.eps,
        )

        if (
            self.per_layer_input_gate is not None
            and self.per_layer_projection is not None
            and self.post_per_layer_input_norm is not None
            and per_layer_input is not None
        ):
            residual = h
            gate = geglu(self.per_layer_input_gate(h), per_layer_input)
            gate = self.per_layer_projection(gate)
            h = _post_norm_residual_scale(
                residual,
                gate,
                self.post_per_layer_input_norm.weight,
                self.post_per_layer_input_norm.eps,
                self.layer_scalar,
            )
            return h, shared_kv, offset

        return h * self.layer_scalar, shared_kv, offset


class Gemma4TextModel(nn.Module):
    def __init__(self, config: TextConfig, kv_shared_only: bool = False):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.window_size = config.sliding_window
        self.sliding_window_pattern = config.sliding_window_pattern
        self.num_hidden_layers = config.num_hidden_layers

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_scale = config.hidden_size**0.5
        num_kv_shared = getattr(config, "num_kv_shared_layers", 0)
        first_kv_shared = config.num_hidden_layers - num_kv_shared
        self.layers = [
            DecoderLayer(
                config,
                layer_idx=i,
                kv_shared_only=kv_shared_only
                or (num_kv_shared > 0 and i >= first_kv_shared),
            )
            for i in range(config.num_hidden_layers)
        ]
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.first_kv_shared_layer_idx = first_kv_shared
        self.previous_kvs = list(range(len(self.layers)))
        if num_kv_shared > 0:
            n_layers = len(self.layers)
            shared_start = n_layers - num_kv_shared
            kvs_by_type: dict[str, int] = {}
            for i in range(shared_start):
                kvs_by_type[self.layers[i].layer_type] = i
            for j in range(shared_start, n_layers):
                self.previous_kvs[j] = kvs_by_type[self.layers[j].layer_type]

        # Per-layer input embeddings (2B/4B models)
        self.hidden_size_per_layer_input = config.hidden_size_per_layer_input
        if self.hidden_size_per_layer_input:
            self.embed_tokens_per_layer = nn.Embedding(
                config.vocab_size_per_layer_input,
                config.num_hidden_layers * config.hidden_size_per_layer_input,
            )
            self.embed_tokens_per_layer_scale = config.hidden_size_per_layer_input**0.5
            self.per_layer_input_scale = 2.0**-0.5
            self.per_layer_projection_scale = config.hidden_size**-0.5
            self.per_layer_model_projection = nn.Linear(
                config.hidden_size,
                config.num_hidden_layers * config.hidden_size_per_layer_input,
                bias=False,
            )
            self.per_layer_projection_norm = RMSNormZeroShift(
                config.hidden_size_per_layer_input, eps=config.rms_norm_eps
            )
        else:
            self.embed_tokens_per_layer = None
            self.per_layer_input_scale = None
            self.per_layer_projection_scale = None
            self.per_layer_model_projection = None
            self.per_layer_projection_norm = None

    def get_per_layer_inputs(self, input_ids: mx.array) -> mx.array:
        assert self.embed_tokens_per_layer is not None
        assert self.embed_tokens_per_layer_scale is not None
        result = self.embed_tokens_per_layer(input_ids)
        result = result * self.embed_tokens_per_layer_scale
        return result.reshape(
            *input_ids.shape,
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )

    def project_per_layer_inputs(
        self,
        inputs_embeds: mx.array,
        per_layer_inputs: mx.array | None = None,
    ) -> mx.array:
        assert self.per_layer_model_projection is not None
        assert self.per_layer_projection_scale is not None
        assert self.per_layer_projection_norm is not None
        assert self.per_layer_input_scale is not None
        per_layer_projection = self.per_layer_model_projection(inputs_embeds)
        per_layer_projection = per_layer_projection * self.per_layer_projection_scale
        per_layer_projection = per_layer_projection.reshape(
            *inputs_embeds.shape[:-1],
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )
        per_layer_projection = self.per_layer_projection_norm(per_layer_projection)

        if per_layer_inputs is None:
            return per_layer_projection

        return (per_layer_projection + per_layer_inputs) * self.per_layer_input_scale

    def _block_sequence_ids_for_mask(self, mm_token_type_ids: mx.array) -> mx.array:
        is_vision = (mm_token_type_ids == 1) | (mm_token_type_ids == 2)
        prev = mx.concatenate(
            [
                mx.zeros_like(is_vision[:, :1]),
                is_vision[:, :-1],
            ],
            axis=1,
        )
        starts = is_vision & ~prev
        group_ids = mx.cumsum(starts.astype(mx.int32), axis=1) - 1
        return mx.where(is_vision, group_ids, mx.zeros_like(group_ids) - 1)

    def _apply_blockwise_bidirectional_overlay(
        self,
        base_mask: mx.array,
        mm_token_type_ids: mx.array | None,
    ) -> mx.array:
        if mm_token_type_ids is None:
            return base_mask
        if mm_token_type_ids.shape[1] != base_mask.shape[-1]:
            return base_mask
        if base_mask.shape[-2] != base_mask.shape[-1]:
            return base_mask

        block_sequence_ids = self._block_sequence_ids_for_mask(mm_token_type_ids)
        q_blocks = mx.expand_dims(block_sequence_ids, -1)
        k_blocks = mx.expand_dims(block_sequence_ids, -2)
        same_block = (q_blocks != -1) & (q_blocks == k_blocks)
        return base_mask | mx.expand_dims(same_block, 1)

    def _make_masks(
        self,
        h: mx.array,
        cache: Sequence[KVCache | RotatingKVCache | BatchKVCache | BatchRotatingKVCache | None],
        mm_token_type_ids: mx.array | None = None,
    ) -> list[mx.array | str | None]:
        """Create attention masks, deduplicated by layer type."""
        mask: dict[str, mx.array | str | None] = {}
        masks: list[mx.array | str | None] = []
        has_visual_tokens = (
            mm_token_type_ids is not None
            and int(
                cast(
                    int,
                    mx.sum((mm_token_type_ids == 1) | (mm_token_type_ids == 2)).item(),
                )
            )
            > 0
        )
        # Audio spans are sequential; keep mixed image+audio prompts causal to
        # avoid the vision block overlay dominating quantized unified models.
        use_bidirectional_vision = (
            getattr(self.config, "use_bidirectional_attention", None) == "vision"
            and mm_token_type_ids is not None
            and has_visual_tokens
            and h.shape[1] > 1
        )
        for layer, c in zip(self.layers, cache, strict=True):
            if layer.layer_type not in mask:
                if layer.layer_type == "full_attention":
                    # Full attention can use MLX's causal mask even when
                    # prefilling against an existing KV prefix. Only materialize
                    # a mask for batch left-padding or the Gemma 4 vision
                    # bidirectional overlay.
                    return_array = (
                        use_bidirectional_vision
                        or getattr(c, "left_padding", None) is not None
                    )
                    mask["full_attention"] = create_attention_mask(
                        h, c, return_array=return_array
                    )
                elif layer.layer_type == "sliding_attention":
                    if (
                        not use_bidirectional_vision
                        and h.shape[1] > 1
                        and (
                            c is None
                            or (
                                isinstance(c, (KVCache, RotatingKVCache))
                                and getattr(c, "keep", 0) == 0
                            )
                        )
                    ):
                        # Multi-token temporal caches apply the sliding window
                        # natively in SDPA without materializing an [1,1,L,L] mask.
                        mask["sliding_attention"] = "causal"
                    else:
                        return_array = (
                            (
                                h.shape[1] > 1
                                and c is not None
                                and int(cast(int, mx.max(mx.array(c.offset)).item())) > 0
                            )
                            or use_bidirectional_vision
                            or h.shape[1] > self.window_size
                        )
                        mask["sliding_attention"] = create_attention_mask(
                            h, c, window_size=self.window_size, return_array=return_array
                        )
                if (
                    use_bidirectional_vision
                    and isinstance(mask[layer.layer_type], str)
                    and mask[layer.layer_type] == "causal"
                ):
                    window = (
                        self.window_size
                        if layer.layer_type == "sliding_attention"
                        else None
                    )
                    mask[layer.layer_type] = create_causal_mask(
                        h.shape[1], window_size=window
                    )
                layer_mask = mask[layer.layer_type]
                if use_bidirectional_vision and isinstance(layer_mask, mx.array):
                    mask[layer.layer_type] = self._apply_blockwise_bidirectional_overlay(
                        layer_mask,
                        mm_token_type_ids,
                    )
            masks.append(mask[layer.layer_type])
        return masks

    def __call__(
        self,
        inputs: mx.array | None = None,
        inputs_embeds: mx.array | None = None,
        mask: mx.array | None = None,
        cache: (
            Sequence[
                KVCache | RotatingKVCache | BatchKVCache | BatchRotatingKVCache | None
            ]
            | None
        ) = None,
        per_layer_inputs: mx.array | None = None,
        mm_token_type_ids: mx.array | None = None,
        token_type_ids: mx.array | None = None,
        logits_to_keep: int | None = None,
    ) -> mx.array:
        if inputs_embeds is None:
            if inputs is None:
                raise ValueError("Gemma4TextModel requires inputs or inputs_embeds")
            h = self.embed_tokens(inputs)
            h = h * self.embed_scale
        else:
            h = inputs_embeds

        # Per-layer inputs (2B/4B models)
        if self.hidden_size_per_layer_input:
            if inputs is not None and per_layer_inputs is None:
                per_layer_inputs = self.get_per_layer_inputs(inputs)
            elif per_layer_inputs is not None:
                target_len = h.shape[1]
                if per_layer_inputs.shape[1] != target_len:
                    cache_offset = next(
                        (
                            int(c.offset)
                            for c in (cache or [])
                            if c is not None and hasattr(c, "offset")
                        ),
                        0,
                    )
                    max_start = max(per_layer_inputs.shape[1] - target_len, 0)
                    start = min(cache_offset, max_start)
                    per_layer_inputs = per_layer_inputs[:, start : start + target_len]
            if per_layer_inputs is not None or inputs is not None:
                per_layer_inputs = self.project_per_layer_inputs(h, per_layer_inputs)

        # Build cache + masks
        resolved_cache: list[
            KVCache | RotatingKVCache | BatchKVCache | BatchRotatingKVCache | None
        ]
        if cache is None:
            resolved_cache = [None] * len(self.layers)
        else:
            resolved_cache = [*cache, *([None] * (len(self.layers) - len(cache)))]

        if mask is None:
            if mm_token_type_ids is None:
                mm_token_type_ids = token_type_ids
            masks = self._make_masks(h, resolved_cache, mm_token_type_ids)
        else:
            masks = [mask] * len(self.layers)

        # Forward through layers
        layer_inputs: list[mx.array | None]
        if per_layer_inputs is not None:
            layer_inputs = [
                per_layer_inputs[:, :, i, :] for i, _ in enumerate(self.layers)
            ]
        else:
            layer_inputs = [None] * len(self.layers)

        keep = int(logits_to_keep) if logits_to_keep else 0
        trim_before_layer = self.first_kv_shared_layer_idx
        trimmed_prefix = 0
        intermediates: list[tuple[tuple[mx.array, mx.array] | None, int | mx.array | None]] = [
            (None, None)
        ] * len(self.layers)
        for idx, (layer, c, m, prev_idx, pli) in enumerate(
            zip(
                self.layers,
                resolved_cache,
                masks,
                self.previous_kvs,
                layer_inputs,
                strict=True,
            )
        ):
            if 0 < keep < h.shape[1] and idx == trim_before_layer:
                trimmed_prefix = h.shape[1] - keep
                h = h[:, -keep:, :]
            if pli is not None and pli.shape[1] != h.shape[1]:
                pli = pli[:, -h.shape[1] :, :]
            if isinstance(m, mx.array) and m.shape[-2] != h.shape[1]:
                m = m[..., -h.shape[1] :, :]
            kvs, offset = intermediates[prev_idx]
            if trimmed_prefix and offset is not None:
                offset = offset + trimmed_prefix
            h, next_kvs, next_offset = layer(
                h, m, c, per_layer_input=pli, shared_kv=kvs, offset=offset
            )
            intermediates[idx] = (next_kvs, next_offset)

        h = self.norm(h)

        return h


class LanguageModel(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.model = Gemma4TextModel(config)
        self.final_logit_softcapping = getattr(config, "final_logit_softcapping", None)

    def logits_from_hidden(self, hidden: mx.array) -> mx.array:
        logits = self.model.embed_tokens.as_linear(hidden)
        if self.final_logit_softcapping is not None:
            logits = logit_softcap(self.final_logit_softcapping, logits)
        return logits

    def chunked_prefill_policy(
        self,
        *,
        input_ids: mx.array | None = None,
        inputs_embeds: mx.array | None = None,
        prompt_cache: object = None,
        prefill_kwargs: dict[str, object] | None = None,
    ) -> bool:
        del input_ids, inputs_embeds, prompt_cache
        resolved_kwargs = prefill_kwargs or {}
        if getattr(self, "no_chunked_prefill", False):
            return False

        token_types = resolved_kwargs.get("mm_token_type_ids")
        if token_types is None:
            token_types = resolved_kwargs.get("token_type_ids")
        if (
            getattr(self.config, "use_bidirectional_attention", None) == "vision"
            and isinstance(token_types, mx.array)
        ):
            has_visual = (
                int(cast(int, mx.sum((token_types == 1) | (token_types == 2)).item()))
                > 0
            )
            has_audio = int(cast(int, mx.sum(token_types == 3).item())) > 0
            if has_visual and not has_audio:
                return False

        return True

    def __call__(
        self,
        inputs: mx.array | None = None,
        inputs_embeds: mx.array | None = None,
        mask: mx.array | None = None,
        cache: (
            Sequence[
                KVCache | RotatingKVCache | BatchKVCache | BatchRotatingKVCache | None
            ]
            | None
        ) = None,
        per_layer_inputs: mx.array | None = None,
        *,
        mm_token_type_ids: mx.array | None = None,
        token_type_ids: mx.array | None = None,
        logits_to_keep: int | None = None,
        **kwargs: ModelArgument,
    ) -> LanguageModelOutput:
        """Run the decoder and project hidden states to vocabulary logits.

        Generation forwards its whole per-request input set (attention masks,
        vision caches, processor outputs) to every forward call, as it does for
        Gemma 3. Inputs this decoder does not read arrive in ``kwargs`` and are
        ignored.
        """
        out = self.model(
            inputs,
            inputs_embeds=inputs_embeds,
            mask=mask,
            cache=cache,
            per_layer_inputs=per_layer_inputs,
            mm_token_type_ids=mm_token_type_ids,
            token_type_ids=token_type_ids,
            logits_to_keep=logits_to_keep,
        )
        if logits_to_keep:
            out = out[:, -int(logits_to_keep) :, :]
        out = self.logits_from_hidden(out)
        return LanguageModelOutput(
            logits=out,
        )

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        sanitized: dict[str, mx.array] = {}
        for k, v in weights.items():
            if "self_attn.rotary_emb" in k:
                continue
            if self._is_unused_shared_kv_weight(k):
                continue
            if any(
                s in k for s in ["input_max", "input_min", "output_max", "output_min"]
            ) and ("vision_tower" not in k and "audio_tower" not in k):
                continue
            sanitized[k] = v
        return sanitized

    def _is_unused_shared_kv_weight(self, key: str) -> bool:
        prefix = "language_model.model.layers."
        if not key.startswith(prefix):
            return False

        parts = key[len(prefix) :].split(".")
        if len(parts) < 4 or parts[1] != "self_attn":
            return False

        try:
            layer_idx = int(parts[0])
        except ValueError:
            return False
        if layer_idx >= len(self.model.layers):
            return False

        attn = self.model.layers[layer_idx].self_attn
        if not getattr(attn, "is_kv_shared_layer", False):
            return False

        return parts[2] in {"k_proj", "v_proj", "k_norm", "v_norm"}

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    @property
    def head_dim(self) -> int:
        return self.config.head_dim

    @property
    def n_kv_heads(self) -> int:
        return self.config.num_key_value_heads

    @property
    def quant_predicate(
        self,
    ) -> Callable[[str, nn.Module], bool | dict[str, int]]:
        def predicate(path: str, m: nn.Module) -> bool | dict[str, int]:
            if not hasattr(m, "to_quantized"):
                return False
            if "router" in path:
                return {"group_size": 64, "bits": 8}
            return True

        return predicate

    def make_cache(self) -> list[KVCache | RotatingKVCache]:
        caches: list[KVCache | RotatingKVCache] = []
        layer_types = self.config.layer_types or []
        for layer_type in layer_types[: self.model.first_kv_shared_layer_idx]:
            if layer_type == "full_attention":
                caches.append(KVCache())
            else:
                caches.append(
                    RotatingKVCache(
                        max_size=self.config.sliding_window,
                        keep=0,
                    )
                )
        return caches
