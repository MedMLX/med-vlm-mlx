from collections.abc import Mapping

import mlx.core as mx
import mlx.nn as nn

from med_vlm_mlx.contracts import JSONValue, evaluate


def _float_setting(
    config: Mapping[str, JSONValue], key: str, default: float
) -> float:
    value = config.get(key, default)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return default


class ProportionalRoPE(nn.Module):
    def __init__(
        self,
        dims: int,
        rotated_dims: int | None = None,
        traditional: bool = False,
        base: float = 10000.0,
        factor: float | None = None,
        scaling_config: Mapping[str, JSONValue] | None = None,
    ) -> None:
        super().__init__()
        self.dims = dims
        self.traditional = traditional

        resolved_config = scaling_config or {}
        factor = (
            _float_setting(resolved_config, "factor", 1.0)
            if factor is None
            else factor
        )
        if rotated_dims is None:
            partial_rotary_factor = _float_setting(
                resolved_config, "partial_rotary_factor", 1.0
            )
            rotated_dims = 2 * int(partial_rotary_factor * dims // 2)

        if rotated_dims > dims:
            raise ValueError("rotated_dims should be smaller than dims")

        self.rope_angles = rotated_dims // 2
        nope_angles = dims // 2 - self.rope_angles

        if self.rope_angles > 0:
            exponents = mx.arange(0, 2 * self.rope_angles, 2, dtype=mx.float32) / dims
            freqs = factor * mx.power(base, exponents)
            if nope_angles > 0:
                freqs = mx.concatenate(
                    [freqs, mx.full((nope_angles,), mx.inf, dtype=mx.float32)]
                )
            self._freqs = freqs
        else:
            self._freqs = mx.full((dims // 2,), mx.inf, dtype=mx.float32)
        self.eval_cached_arrays()

    @property
    def freqs(self) -> mx.array:
        return self._freqs

    def eager_eval_arrays(self) -> list[mx.array]:
        return [self._freqs]

    def eval_cached_arrays(self) -> None:
        arrays = self.eager_eval_arrays()
        if arrays:
            evaluate(*arrays)

    def __call__(self, x: mx.array, offset: int | mx.array = 0) -> mx.array:
        if self.rope_angles <= 0:
            return x

        return mx.fast.rope(
            x,
            self.dims,
            traditional=self.traditional,
            base=None,
            scale=1.0,
            offset=offset,
            freqs=self._freqs,
        )


def rotate_half(x: mx.array) -> mx.array:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return mx.concatenate([-x2, x1], axis=-1)


def initialize_rope(
    dims: int,
    base: float,
    traditional: bool,
    scaling_config: Mapping[str, JSONValue],
    max_position_embeddings: int,
) -> nn.RoPE | ProportionalRoPE:
    del max_position_embeddings
    rope_type = scaling_config.get("rope_type", "default")
    if rope_type == "default":
        return nn.RoPE(dims, traditional=traditional, base=base)
    if rope_type == "proportional":
        return ProportionalRoPE(
            dims=dims,
            traditional=traditional,
            base=base,
            scaling_config=scaling_config,
        )
    raise ValueError(f"Unsupported Gemma 4 rotary embedding: {rope_type}")
