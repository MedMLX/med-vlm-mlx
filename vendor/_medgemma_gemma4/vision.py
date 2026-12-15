from functools import partial
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from _medgemma_gemma4.config import VisionConfig
from _medgemma_gemma4.rope import rotate_half as _rotate_half
from med_vlm_mlx.contracts import einsum, numpy_to_mlx


@partial(mx.compile, shapeless=True)
def _vision_rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    x_float = x.astype(mx.float32)
    var = mx.mean(x_float * x_float, axis=-1, keepdims=True)
    return (x_float * mx.rsqrt(var + eps) * weight.astype(mx.float32)).astype(x.dtype)


@partial(mx.compile, shapeless=True)
def _vision_rms_norm_no_scale(x: mx.array, eps: float) -> mx.array:
    x_float = x.astype(mx.float32)
    var = mx.mean(x_float * x_float, axis=-1, keepdims=True)
    return (x_float * mx.rsqrt(var + eps)).astype(x.dtype)


@partial(mx.compile, shapeless=True)
def _vision_geglu(gate: mx.array, up: mx.array) -> mx.array:
    return nn.gelu_approx(gate) * up


@mx.compile
def _apply_rope_part(x_part: mx.array, cos_d: mx.array, sin_d: mx.array) -> mx.array:
    return x_part * cos_d + _rotate_half(x_part) * sin_d


class ClippableLinear(nn.Module):
    """Linear layer with optional input/output clamping.

    Matches PyTorch's Gemma4ClippableLinear: wraps nn.Linear, clamps input/output.
    Clip bounds are stored as buffers in the checkpoint (scalar tensors).
    Initialized to ±inf so clamping is a no-op until real values are loaded.
    When use_clipping=False, behaves as a standard nn.Linear (no clip params).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        use_clipping: bool = True,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.use_clipping = use_clipping
        if use_clipping:
            self.input_min = mx.array(float("-inf"))
            self.input_max = mx.array(float("inf"))
            self.output_min = mx.array(float("-inf"))
            self.output_max = mx.array(float("inf"))

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_clipping:
            x = mx.clip(x, self.input_min, self.input_max)
        x = self.linear(x)
        if self.use_clipping:
            x = mx.clip(x, self.output_min, self.output_max)
        return x


def one_hot(indices: mx.array, num_classes: int) -> mx.array:
    """One-hot encoding."""
    return (mx.expand_dims(indices, -1) == mx.arange(num_classes)).astype(mx.float32)


class VisionRMSNorm(nn.Module):
    """RMS normalization with learned scale: normed * weight.

    Matches PyTorch Gemma4RMSNorm(with_scale=True): full float32 computation.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return _vision_rms_norm(x, self.weight, self.eps)


class VisionRMSNormNoScale(nn.Module):
    """RMS normalization without learnable scale (parameter-free).

    Matches PyTorch Gemma4RMSNorm(with_scale=False): full float32 computation.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return _vision_rms_norm_no_scale(x, self.eps)


class RMSNorm(nn.Module):
    """Standard Gemma4 RMSNorm: weight applied directly."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


def precompute_multidimensional_rope(
    positions: mx.array, head_dim: int, base_frequency: float, dtype: mx.Dtype
) -> tuple[tuple[mx.array, mx.array], ...]:
    """Precompute per-dimension ``(cos, sin)`` tables once per vision forward pass."""
    if positions.ndim == 2:
        half = head_dim // 2
        freq_exponents = (2.0 / head_dim) * mx.arange(0, half).astype(mx.float32)
        timescale = mx.power(base_frequency, freq_exponents)
        sinusoid_inp = positions[..., None].astype(mx.float32) / timescale
        cos_val = mx.cos(sinusoid_inp)
        sin_val = mx.sin(sinusoid_inp)
        cos_val = mx.expand_dims(
            mx.concatenate([cos_val, cos_val], axis=-1).astype(dtype), axis=2
        )
        sin_val = mx.expand_dims(
            mx.concatenate([sin_val, sin_val], axis=-1).astype(dtype), axis=2
        )
        return ((cos_val, sin_val),)

    ndim = positions.shape[-1]
    channels_per_dim = 2 * (head_dim // (2 * ndim))
    half_per_dim = channels_per_dim // 2
    freq_exponents = (2.0 / channels_per_dim) * mx.arange(0, half_per_dim).astype(
        mx.float32
    )
    timescale = mx.power(base_frequency, freq_exponents)
    pos_f = positions.astype(mx.float32)
    parts: list[tuple[mx.array, mx.array]] = []
    for d in range(ndim):
        sinusoid_inp = pos_f[..., d : d + 1] / timescale
        cos_d = mx.cos(sinusoid_inp)
        sin_d = mx.sin(sinusoid_inp)
        cos_d = mx.expand_dims(
            mx.concatenate([cos_d, cos_d], axis=-1).astype(dtype), axis=2
        )
        sin_d = mx.expand_dims(
            mx.concatenate([sin_d, sin_d], axis=-1).astype(dtype), axis=2
        )
        parts.append((cos_d, sin_d))
    return tuple(parts)


def apply_multidimensional_rope(
    inputs: mx.array,
    positions: mx.array,
    base_frequency: float = 100.0,
    rope_cos_sin: tuple[tuple[mx.array, mx.array], ...] | None = None,
) -> mx.array:
    """Apply multidimensional RoPE matching PT's apply_multidimensional_rope.

    Splits the head dimension into ndim parts and applies rotate_half
    independently to each part (one per spatial dimension). This is critical:
    rotate_half must NOT mix features across spatial dimensions.

    inputs: [B, L, N, H], positions: [B, L, 2] or [B, L].
    """
    head_dim = inputs.shape[-1]
    if rope_cos_sin is None:
        rope_cos_sin = precompute_multidimensional_rope(
            positions, head_dim, base_frequency, inputs.dtype
        )

    if positions.ndim == 2:
        cos_val, sin_val = rope_cos_sin[0]
        return _apply_rope_part(inputs, cos_val, sin_val)

    ndim = positions.shape[-1]
    channels_per_dim = 2 * (head_dim // (2 * ndim))
    result_parts = [
        _apply_rope_part(
            inputs[..., d * channels_per_dim : (d + 1) * channels_per_dim],
            rope_cos_sin[d][0],
            rope_cos_sin[d][1],
        )
        for d in range(ndim)
    ]
    return mx.concatenate(result_parts, axis=-1)


class VisionAttention(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        raw_theta = (config.rope_parameters or {}).get("rope_theta", 100.0)
        self.rope_base_frequency = (
            float(raw_theta)
            if isinstance(raw_theta, (int, float)) and not isinstance(raw_theta, bool)
            else 100.0
        )

        clip = getattr(config, "use_clipped_linears", False)
        self.q_proj = ClippableLinear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=False,
            use_clipping=clip,
        )
        self.k_proj = ClippableLinear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
            use_clipping=clip,
        )
        self.v_proj = ClippableLinear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
            use_clipping=clip,
        )
        self.o_proj = ClippableLinear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            use_clipping=clip,
        )

        self.q_norm = VisionRMSNorm(self.head_dim)
        self.k_norm = VisionRMSNorm(self.head_dim)
        self._v_norm = VisionRMSNormNoScale()

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        mask: mx.array | None = None,
        rope_cos_sin: tuple[tuple[mx.array, mx.array], ...] | None = None,
    ) -> mx.array:
        B, L, _ = x.shape

        q = mx.reshape(self.q_proj(x), (B, L, self.num_heads, self.head_dim))
        k = mx.reshape(self.k_proj(x), (B, L, self.num_kv_heads, self.head_dim))
        v = mx.reshape(self.v_proj(x), (B, L, self.num_kv_heads, self.head_dim))

        q = self.q_norm(q)
        k = self.k_norm(k)
        v = self._v_norm(v)

        # Apply 2D RoPE
        q = apply_multidimensional_rope(
            q, positions, self.rope_base_frequency, rope_cos_sin=rope_cos_sin
        )
        k = apply_multidimensional_rope(
            k, positions, self.rope_base_frequency, rope_cos_sin=rope_cos_sin
        )

        # Transpose to [B, H, L, D] for SDPA
        q = mx.transpose(q, (0, 2, 1, 3))
        k = mx.transpose(k, (0, 2, 1, 3))
        v = mx.transpose(v, (0, 2, 1, 3))

        # Pad head_dim to fused SDPA-supported size (64, 80, 128) to avoid NaN
        # from all-masked padding rows in non-fused fallback path
        from _medgemma_gemma4.attention import ensure_fused_sdpa

        attn_output = ensure_fused_sdpa(q, k, v, scale=1.0, mask=mask)

        # [B, H, L, D] -> [B, L, H*D]
        attn_output = mx.reshape(mx.transpose(attn_output, (0, 2, 1, 3)), (B, L, -1))

        return self.o_proj(attn_output)


class VisionMLP(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        clip = getattr(config, "use_clipped_linears", False)
        self.gate_proj = ClippableLinear(
            config.hidden_size, config.intermediate_size, bias=False, use_clipping=clip
        )
        self.up_proj = ClippableLinear(
            config.hidden_size, config.intermediate_size, bias=False, use_clipping=clip
        )
        self.down_proj = ClippableLinear(
            config.intermediate_size, config.hidden_size, bias=False, use_clipping=clip
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(_vision_geglu(self.gate_proj(x), self.up_proj(x)))


class VisionTransformerBlock(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.self_attn = VisionAttention(config)
        self.mlp = VisionMLP(config)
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
        positions: mx.array,
        mask: mx.array | None = None,
        rope_cos_sin: tuple[tuple[mx.array, mx.array], ...] | None = None,
    ) -> mx.array:
        normed = self.input_layernorm(x)
        attn_out = self.self_attn(
            normed, positions, mask, rope_cos_sin=rope_cos_sin
        )
        attn_out = self.post_attention_layernorm(attn_out)
        h = x + attn_out

        normed_h = self.pre_feedforward_layernorm(h)
        ffw_out = self.mlp(normed_h)
        ffw_out = self.post_feedforward_layernorm(ffw_out)
        return h + ffw_out


class VisionPatchEmbedder(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.patch_size = config.patch_size
        self.position_embedding_size = config.position_embedding_size
        self.input_proj = nn.Linear(
            3 * self.patch_size**2, self.hidden_size, bias=False
        )
        self.position_embedding_table = mx.ones(
            (2, self.position_embedding_size, self.hidden_size)
        )

    def _position_embeddings(
        self, patch_positions: mx.array, padding_positions: mx.array | None
    ) -> mx.array:
        pos = mx.clip(patch_positions, 0, self.position_embedding_size - 1)
        position_embeddings = (
            self.position_embedding_table[0][pos[..., 0]]
            + self.position_embedding_table[1][pos[..., 1]]
        )
        if padding_positions is not None:
            position_embeddings = mx.where(
                mx.expand_dims(padding_positions, -1),
                mx.zeros((), dtype=position_embeddings.dtype),
                position_embeddings,
            )
        return position_embeddings

    def _patchify(self, pixel_values: mx.array) -> mx.array:
        # pixel_values: [B, C, H, W] (channel-first from processor)
        B, C, H, W = pixel_values.shape
        p = self.patch_size
        pH = H // p
        pW = W // p

        # Reshape: [B, C, pH, p, pW, p] -> permute to [B, pH, pW, p, p, C] -> [B, pH*pW, p*p*C]
        patches = mx.reshape(pixel_values, (B, C, pH, p, pW, p))
        patches = mx.transpose(patches, (0, 2, 4, 3, 5, 1))
        patches = mx.reshape(patches, (B, pH * pW, C * p * p))
        patches = 2 * (patches - 0.5)
        return self.input_proj(patches.astype(self.input_proj.weight.dtype))

    def embed_patches(
        self,
        pixel_values: mx.array,
        patch_positions: mx.array,
        padding_positions: mx.array,
    ) -> mx.array:
        pixel_values = 2 * (pixel_values - 0.5)
        hidden_states = self.input_proj(
            pixel_values.astype(self.input_proj.weight.dtype)
        )
        position_embeddings = self._position_embeddings(
            patch_positions, padding_positions
        )
        return hidden_states + position_embeddings

    def __call__(
        self,
        pixel_values: mx.array,
        patch_positions: mx.array,
        padding_positions: mx.array | None,
    ) -> mx.array:
        hidden_states = self._patchify(pixel_values)
        position_embeddings = self._position_embeddings(
            patch_positions, padding_positions
        )
        return hidden_states + position_embeddings


class VisionPooler(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.default_output_length = config.default_output_length
        self.root_hidden_size = self.hidden_size**0.5

    def _avg_pool_by_positions(
        self, x: mx.array, patch_positions: mx.array, length: int
    ) -> tuple[mx.array, mx.array]:
        input_seq_len = x.shape[1]
        k = int((input_seq_len // length) ** 0.5)
        k_squared = k**2

        clamped = mx.clip(patch_positions, 0, None)
        max_x = mx.max(clamped[..., 0], axis=-1, keepdims=True) + 1
        kernel_idxs = mx.floor(clamped.astype(mx.float32) / k).astype(mx.int32)
        kernel_idxs = kernel_idxs[..., 0] + (max_x // k) * kernel_idxs[..., 1]
        weights = one_hot(kernel_idxs, length).astype(mx.float32) / k_squared
        output = einsum("bLl,bLd->bld", weights, x).astype(x.dtype)
        mask = mx.logical_not(mx.all(weights == 0, axis=1))
        return output, mask

    def __call__(
        self,
        hidden_states: mx.array,
        patch_positions: mx.array,
        padding_positions: mx.array,
        output_length: int | None = None,
    ) -> tuple[mx.array, mx.array]:
        # Zero out padding tokens before pooling (matches HF's masked_fill)
        hidden_states = mx.where(
            mx.expand_dims(padding_positions, -1), 0.0, hidden_states
        )

        length = output_length or self.default_output_length
        if hidden_states.shape[1] == length:
            mask = padding_positions
        else:
            hidden_states, mask = self._avg_pool_by_positions(
                hidden_states, patch_positions, length
            )
        hidden_states = hidden_states * self.root_hidden_size
        return hidden_states, mask


class VisionTransformerModel(nn.Module):
    """Holds just the transformer layers (maps to vision_tower.encoder in weights)."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.layers = [
            VisionTransformerBlock(config) for _ in range(config.num_hidden_layers)
        ]

    def __call__(
        self,
        hidden_states: mx.array,
        positions: mx.array,
        mask: mx.array | None,
        rope_cos_sin: tuple[tuple[mx.array, mx.array], ...] | None = None,
    ) -> mx.array:
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, mask, rope_cos_sin=rope_cos_sin
            )
        return hidden_states


class VisionModel(nn.Module):
    """Top-level vision encoder matching PyTorch's Gemma4VisionEncoder.

    Weight key structure:
      vision_tower.patch_embedder.*
      vision_tower.encoder.layers.*
    """

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.patch_size = config.patch_size
        self.pooling_kernel_size = config.pooling_kernel_size
        self.default_output_length = config.default_output_length
        self.max_patches = self.default_output_length * self.pooling_kernel_size**2

        self.patch_embedder = VisionPatchEmbedder(config)
        self.encoder = VisionTransformerModel(config)
        self.pooler = VisionPooler(config)

        if config.standardize:
            self.std_bias = mx.zeros((config.hidden_size,))
            self.std_scale = mx.ones((config.hidden_size,))

    def _patch_positions_single(
        self, H: int, W: int, max_patches: int | None = None
    ) -> tuple[
        np.ndarray[tuple[int, ...], np.dtype[np.int32]],
        np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
        int,
    ]:
        """Compute patch positions and padding mask for a single image."""
        if max_patches is None:
            max_patches = self.max_patches
        pH = H // self.patch_size
        pW = W // self.patch_size
        num_patches = pH * pW

        grid_x = np.arange(pW)
        grid_y = np.arange(pH)
        gx, gy = np.meshgrid(grid_x, grid_y, indexing="xy")
        real_positions = np.stack([gx.flatten(), gy.flatten()], axis=-1)

        num_padding = max_patches - num_patches
        if num_padding > 0:
            pad_positions = np.full((num_padding, 2), -1, dtype=np.int64)
            patch_positions = np.concatenate([real_positions, pad_positions], axis=0)
        else:
            patch_positions = real_positions[:max_patches]

        padding_mask = np.zeros(max_patches, dtype=bool)
        if num_padding > 0:
            padding_mask[num_patches:] = True

        return (
            cast(
                np.ndarray[tuple[int, ...], np.dtype[np.int32]],
                patch_positions.astype(np.int32),
            ),
            cast(np.ndarray[tuple[int, ...], np.dtype[np.bool_]], padding_mask),
            num_patches,
        )

    def __call__(
        self,
        pixel_values: mx.array | list[mx.array],
        pixel_position_ids: mx.array | list[mx.array] | None = None,
    ) -> mx.array:
        # Handle list of different-sized images: process each individually
        if isinstance(pixel_values, list):
            all_real: list[mx.array] = []
            position_items: list[mx.array | None] = (
                list(pixel_position_ids)
                if isinstance(pixel_position_ids, list)
                else [None] * len(pixel_values)
            )
            for img, pos in zip(pixel_values, position_items, strict=True):
                if pos is None and img.ndim == 3:
                    img = img[None]
                result = self(img, pos)
                all_real.append(result[0])  # remove batch dim
            return mx.concatenate(all_real, axis=0)[None]

        pool_sq = self.pooling_kernel_size**2
        output_length = self.default_output_length

        unpadded_grid_shape = None
        if isinstance(pixel_position_ids, list):
            raise ValueError(
                "pixel_position_ids may only be a list when pixel_values is a list"
            )
        if pixel_position_ids is not None:
            if pixel_values.ndim == 2:
                pixel_values = pixel_values[None]
            if pixel_position_ids.ndim == 2:
                pixel_position_ids = pixel_position_ids[None]
            if pixel_values.ndim == 4:
                bsz, frames, seq_len, patch_dim = pixel_values.shape
                pixel_values = mx.reshape(
                    pixel_values, (bsz * frames, seq_len, patch_dim)
                )
                pixel_position_ids = mx.reshape(
                    pixel_position_ids, (bsz * frames, seq_len, 2)
                )

            patch_positions = pixel_position_ids
            padding_positions = mx.all(patch_positions == -1, axis=-1)
            batch_size = pixel_values.shape[0]
            output_length = pixel_values.shape[1] // pool_sq
            inputs_embeds = self.patch_embedder.embed_patches(
                pixel_values, patch_positions, padding_positions
            )
            # Bidirectional attention mask [B, 1, L, L] for SDPA. Use -1e4 not
            # -inf: padded query rows would otherwise be all-masked and the
            # softmax backward yields NaN (forward is fine, gradients aren't).
            valid_mask = ~padding_positions
            attn_mask = mx.expand_dims(valid_mask, 1) * mx.expand_dims(valid_mask, 2)
            mask_fill = mx.array(-1e4, dtype=inputs_embeds.dtype)
            attn_mask = mx.where(
                attn_mask, mx.array(0.0, dtype=inputs_embeds.dtype), mask_fill
            )
            attn_mask = mx.expand_dims(attn_mask, 1)
        else:
            batch_size, _C, H, W = pixel_values.shape
            pH = H // self.patch_size
            pW = W // self.patch_size
            num_real = pH * pW
            output_length = num_real // pool_sq
            positions, padding_mask, _ = self._patch_positions_single(
                H, W, max_patches=num_real
            )
            # Tile for batch
            patch_positions = numpy_to_mlx(
                cast(
                    np.ndarray[tuple[int, ...], np.dtype[np.int32]],
                    np.tile(positions[None], (batch_size, 1, 1)),
                )
            )
            padding_positions = numpy_to_mlx(
                cast(
                    np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
                    np.tile(padding_mask[None], (batch_size, 1)),
                )
            )
            inputs_embeds = self.patch_embedder(
                pixel_values, patch_positions, None
            )
            # Every patch on the resized pixel_values grid is valid, so SDPA needs no mask.
            attn_mask = None
            k = self.pooling_kernel_size
            if pH % k == 0 and pW % k == 0 and output_length == (pH // k) * (pW // k):
                unpadded_grid_shape = (pH // k, k, pW // k, k)

        rope_cos_sin = None
        if self.encoder.layers:
            first_attn = self.encoder.layers[0].self_attn
            rope_cos_sin = precompute_multidimensional_rope(
                patch_positions,
                first_attn.head_dim,
                first_attn.rope_base_frequency,
                inputs_embeds.dtype,
            )

        hidden_states = self.encoder(
            inputs_embeds, patch_positions, attn_mask, rope_cos_sin=rope_cos_sin
        )

        if unpadded_grid_shape is not None:
            oH, kH, oW, kW = unpadded_grid_shape
            pooled = mx.reshape(
                mx.reshape(
                    hidden_states.astype(mx.float32),
                    (batch_size, oH, kH, oW, kW, self.config.hidden_size),
                ).mean(axis=(2, 4)),
                (batch_size, output_length, self.config.hidden_size),
            ).astype(hidden_states.dtype) * self.pooler.root_hidden_size
            hidden_states = mx.reshape(
                pooled, (1, batch_size * output_length, self.config.hidden_size)
            )
        else:
            pooled, pool_mask = self.pooler(
                hidden_states,
                patch_positions,
                padding_positions,
                output_length=output_length,
            )

            valid_mask = pool_mask if pool_mask.shape[1] == output_length else ~pool_mask

            all_real = []
            for i in range(batch_size):
                n_valid = int(
                    cast(int, valid_mask[i].astype(mx.int32).sum().item())
                )
                all_real.append(pooled[i, :n_valid])

            hidden_states = mx.concatenate(all_real, axis=0)[None]

        if self.config.standardize:
            hidden_states = (hidden_states - self.std_bias) * self.std_scale

        return hidden_states

    @staticmethod
    def sanitize(weights: dict[str, mx.array]) -> dict[str, mx.array]:
        sanitized: dict[str, mx.array] = {}
        for k, v in weights.items():
            sanitized[k] = v
        return sanitized
