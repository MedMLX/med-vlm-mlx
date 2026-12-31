from functools import partial

import mlx.core as mx
import mlx.nn as nn

from _medgemma_gemma4.config import VisionConfig
from _medgemma_gemma4.rope import rotate_half as _rotate_half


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
        self, patch_positions: mx.array
    ) -> mx.array:
        pos = mx.clip(patch_positions, 0, self.position_embedding_size - 1)
        position_embeddings = (
            self.position_embedding_table[0][pos[..., 0]]
            + self.position_embedding_table[1][pos[..., 1]]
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

    def __call__(self, pixel_values: mx.array, patch_positions: mx.array) -> mx.array:
        return self._patchify(pixel_values) + self._position_embeddings(patch_positions)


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

        self.patch_embedder = VisionPatchEmbedder(config)
        self.encoder = VisionTransformerModel(config)
        self.root_hidden_size = config.hidden_size**0.5

        if config.standardize:
            self.std_bias = mx.zeros((config.hidden_size,))
            self.std_scale = mx.ones((config.hidden_size,))

    def __call__(self, pixel_values: mx.array | list[mx.array]) -> mx.array:
        """Encode processor-sized images and pool each complete patch grid."""
        if isinstance(pixel_values, list):
            return mx.concatenate(
                [self(img[None] if img.ndim == 3 else img) for img in pixel_values], axis=1
            )

        batch_size, _, height, width = pixel_values.shape
        k = self.pooling_kernel_size
        stride = self.patch_size * k
        if height % stride or width % stride:
            raise ValueError(f"Image dimensions must be multiples of {stride}")
        rows, cols = height // self.patch_size, width // self.patch_size
        indices = mx.arange(rows * cols, dtype=mx.int32)
        positions = mx.stack([indices % cols, indices // cols], axis=-1)
        patch_positions = mx.broadcast_to(positions, (batch_size, rows * cols, 2))
        inputs_embeds = self.patch_embedder(pixel_values, patch_positions)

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
            inputs_embeds, patch_positions, None, rope_cos_sin=rope_cos_sin
        )

        grid = mx.reshape(
            hidden_states.astype(mx.float32),
            (batch_size, rows // k, k, cols // k, k, self.config.hidden_size),
        )
        pooled = grid.mean(axis=(2, 4)).astype(hidden_states.dtype) * self.root_hidden_size
        hidden_states = mx.reshape(pooled, (1, -1, self.config.hidden_size))

        if self.config.standardize:
            hidden_states = (hidden_states - self.std_bias) * self.std_scale

        return hidden_states

    @staticmethod
    def sanitize(weights: dict[str, mx.array]) -> dict[str, mx.array]:
        sanitized: dict[str, mx.array] = {}
        for k, v in weights.items():
            sanitized[k] = v
        return sanitized
