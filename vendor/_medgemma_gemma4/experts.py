import math
from collections.abc import Callable, Sequence
from typing import cast

import mlx.core as mx
import mlx.nn as nn

from _medgemma_gemma4.activations import swiglu

GLOBAL_SCALE_SUFFIXES = ("weight_scale_2", "weight_global_scale")
EXPERT_WEIGHT_SUFFIXES = (
    "weight",
    "scales",
    "biases",
    *GLOBAL_SCALE_SUFFIXES,
)


def expert_scale_rows(scale: mx.array, shape: Sequence[int]) -> mx.array:
    """Broadcast a tensor or per-expert factor over its output rows."""
    scale = mx.reshape(scale, ()) if scale.size == 1 else mx.reshape(scale, (*shape[:-1], -1))
    return mx.broadcast_to(scale, shape)


def expand_expert_scales(
    weights: dict[str, mx.array], prefixes: Sequence[str]
) -> None:
    """Keep independent global factors when concatenating output rows."""
    for prefix in prefixes:
        for suffix in GLOBAL_SCALE_SUFFIXES:
            key = f"{prefix}.{suffix}"
            if key in weights:
                weights[key] = expert_scale_rows(
                    weights[key], weights[f"{prefix}.weight"].shape[:-1]
                )


def stack_expert_projection(
    weights: dict[str, mx.array],
    source: str,
    projection: str,
    target: str,
    num_experts: int,
) -> None:
    for suffix in (*EXPERT_WEIGHT_SUFFIXES, "bias"):
        if f"{source}.0.{projection}.{suffix}" in weights:
            weights[f"{target}.{suffix}"] = mx.stack(
                [
                    weights.pop(f"{source}.{i}.{projection}.{suffix}")
                    for i in range(num_experts)
                ]
            )


def split_expert_projection(
    weights: dict[str, mx.array], source: str, targets: Sequence[str]
) -> None:
    """Split fused output rows, including each row's quantization parameters."""
    weight_key = f"{source}.weight"
    if source in weights:
        weights[weight_key] = weights.pop(source)
    if weight_key not in weights:
        return
    if weights[weight_key].ndim != 3:
        raise ValueError(
            f"{source} has shape {weights[weight_key].shape}; expected "
            "[num_experts, output_rows, input_columns]"
        )
    shape = weights[weight_key].shape[:-1]
    for suffix in (*EXPERT_WEIGHT_SUFFIXES, "bias"):
        key = f"{source}.{suffix}"
        if key not in weights:
            continue
        value = weights.pop(key)
        if suffix in GLOBAL_SCALE_SUFFIXES:
            value = expert_scale_rows(value, shape)
        axis = -1 if suffix in (*GLOBAL_SCALE_SUFFIXES, "bias") else -2
        parts = mx.split(value, len(targets), axis=axis)
        for target, part in zip(targets, parts, strict=True):
            weights[f"{target}.{suffix}"] = mx.contiguous(part)


def move_expert_projection(
    weights: dict[str, mx.array], source: str, target: str
) -> None:
    for suffix in (*EXPERT_WEIGHT_SUFFIXES, "bias"):
        key = (
            source if suffix == "weight" and source in weights else f"{source}.{suffix}"
        )
        if key in weights:
            weights[f"{target}.{suffix}"] = weights.pop(key)


def _gather_sort(
    x: mx.array, indices: mx.array
) -> tuple[mx.array, mx.array, mx.array]:
    *_, m = indices.shape
    indices = indices.flatten()
    order = mx.argsort(indices)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // m], indices[order], inv_order


def _scatter_unsort(
    x: mx.array, inv_order: mx.array, shape: Sequence[int] | None = None
) -> mx.array:
    x = x[inv_order]
    if shape is not None:
        x = mx.unflatten(x, 0, shape)
    return x


class QuantizedSwitchLinear(nn.Module):
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        bias: bool = True,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
    ):
        super().__init__()

        scale = math.sqrt(1 / input_dims)
        self.weight, self.scales, *biases = mx.quantize(
            mx.random.uniform(
                low=-scale,
                high=scale,
                shape=(num_experts, output_dims, input_dims),
            ),
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
        self.biases = biases[0] if biases else None

        if bias:
            self.bias = mx.zeros((num_experts, output_dims))

        self.group_size = group_size
        self.bits = bits
        self.mode = mode

        self.freeze()

    @property
    def input_dims(self) -> int:
        return self.scales.shape[2] * self.group_size

    @property
    def output_dims(self) -> int:
        return self.weight.shape[1]

    @property
    def num_experts(self) -> int:
        return self.weight.shape[0]

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        biases_val: mx.array | None = None
        if "biases" in self:
            biases_val = cast(mx.array, self["biases"])
        x = mx.gather_qmm(
            x,
            cast(mx.array, self["weight"]),
            cast(mx.array, self["scales"]),
            biases_val,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=sorted_indices,
        )
        if "bias" in self:
            x = x + mx.expand_dims(cast(mx.array, self["bias"])[indices], -2)
        return x


class SwitchLinear(nn.Module):
    def __init__(
        self, input_dims: int, output_dims: int, num_experts: int, bias: bool = True
    ):
        super().__init__()
        scale = math.sqrt(1 / input_dims)
        self.weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(num_experts, output_dims, input_dims),
        )

        if bias:
            self.bias = mx.zeros((num_experts, output_dims))

    @property
    def input_dims(self) -> int:
        return self.weight.shape[2]

    @property
    def output_dims(self) -> int:
        return self.weight.shape[1]

    @property
    def num_experts(self) -> int:
        return self.weight.shape[0]

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        x = mx.gather_mm(
            x,
            cast(mx.array, self["weight"]).swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )
        if "bias" in self:
            x = x + mx.expand_dims(cast(mx.array, self["bias"])[indices], -2)
        return x

    def to_quantized(
        self, group_size: int = 64, bits: int = 4, mode: str = "affine"
    ) -> QuantizedSwitchLinear:
        num_experts, output_dims, input_dims = self.weight.shape
        ql = QuantizedSwitchLinear(
            input_dims,
            output_dims,
            num_experts,
            False,
            group_size,
            bits,
            mode=mode,
        )
        ql.weight, ql.scales, *biases = mx.quantize(
            self.weight, group_size, bits, mode=mode
        )
        ql.biases = biases[0] if biases else None

        if "bias" in self:
            ql.bias = self.bias
        return ql


class SwiGLU(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return swiglu(gate, x)


class SwitchGLU(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        activation: Callable[[mx.array, mx.array], mx.array] | None = None,
        bias: bool = False,
    ):
        super().__init__()

        self.gate_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.up_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.down_proj = SwitchLinear(hidden_dims, input_dims, num_experts, bias=bias)
        self.activation = SwiGLU() if activation is None else activation
        self.num_experts = num_experts

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))

        do_sort = indices.size >= 64
        idx = indices
        inv_order: mx.array | None = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        if self.training:
            idx = mx.stop_gradient(idx)
        sorted_indices = do_sort
        if (
            hasattr(self.gate_proj, "mode")
            and self.gate_proj.num_experts != self.num_experts
        ):
            # Expert partitioning must not lower GatherQMM's B/E >= 4
            # threshold: NVFP4 vector and matrix kernels round differently.
            sorted_indices = do_sort and indices.size >= 4 * self.num_experts
        x_up = self.up_proj(x, idx, sorted_indices=sorted_indices)
        x_gate = self.gate_proj(x, idx, sorted_indices=sorted_indices)
        x = self.down_proj(
            self.activation(x_up, x_gate),
            idx,
            sorted_indices=sorted_indices,
        )

        if inv_order is not None:
            x = _scatter_unsort(x, inv_order, indices.shape)

        return x.squeeze(-2)
