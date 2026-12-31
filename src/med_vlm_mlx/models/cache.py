"""Attention KV caches for dense and rotating decode layouts.

Every cache stores keys and values as ``(batch, heads, tokens, head_dim)``
buffers, where key and value widths may differ. ``offset`` counts logical tokens
(per row in batched caches) while allocated storage can be longer; ``state``
exposes only the logical prefix so snapshots stay independent of the allocation
step.
"""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx

from med_vlm_mlx.contracts import (
    CacheComponent,
    CacheFactory,
    CacheModel,
    StateTree,
    StateView,
    parse_int,
)

type ArrayPairState = tuple[mx.array | None, mx.array | None]


def _state_items(value: StateTree, count: int | None = None) -> Sequence[StateTree]:
    """Validate the serialized sequence before unpacking native cache state."""
    if not isinstance(value, (list, tuple)):
        raise TypeError("Cache state must be a list or tuple")
    if count is not None and len(value) != count:
        raise ValueError(f"Cache state requires {count} items; received {len(value)}")
    return value


def _array_pair_state(value: StateTree) -> ArrayPairState:
    """Read the optional key/value tensors used by dense caches."""
    keys, values = _state_items(value, 2)
    if keys is not None and not isinstance(keys, mx.array):
        raise TypeError("Cache keys must be an MLX array or None")
    if values is not None and not isinstance(values, mx.array):
        raise TypeError("Cache values must be an MLX array or None")
    if (keys is None) != (values is None):
        raise ValueError("Cache keys and values must both be present or both be None")
    return keys, values


def _metadata_ints(value: StateTree, count: int) -> list[int]:
    return [parse_int(item) for item in _state_items(value, count)]


def create_causal_mask(
    N: int,
    offset: int = 0,
    window_size: int | None = None,
) -> mx.array:
    """Build a causal mask of shape ``[N, offset + N]``.

    ``window_size`` limits each query to the preceding window. The mask is
    boolean, with ``True`` marking allowed key positions.
    """
    rinds = mx.arange(offset + N)
    linds = mx.arange(offset, offset + N) if offset else rinds
    linds = linds[:, None]
    rinds = rinds[None]
    mask = linds >= rinds
    if window_size is not None:
        mask = mask & (linds < rinds + window_size)
    return mask


def make_prompt_cache(model: CacheModel) -> list[CacheComponent]:
    """
    Construct the model's cache for use in generation.

    This function will defer the cache construction to the model if it has a
    ``make_cache`` method, otherwise it will make a default KV cache.
    Native MLX model factories supply generation cache entries with state;
    their dynamic module lookup does not expose this return type in MLX stubs.

    Args:
        model (nn.Module): The language model.
    """
    if isinstance(model, CacheFactory):
        return model.make_cache()
    return [KVCache() for _ in range(len(model.layers))]


def create_attention_mask(
    N: int, offset: int, return_array: bool, window_size: int | None
) -> mx.array | str | None:
    """Choose the mask form a cache forwards to an attention layer.

    Returns ``None`` for single-token decoding without a window, ``"causal"``
    when the attention layer may build its own causal mask, and an explicit
    array when a window or an array result is required.
    """
    if window_size is not None:
        return create_causal_mask(N, offset, window_size=window_size)
    elif N == 1:
        return None
    elif return_array:
        return create_causal_mask(N, offset, window_size=window_size)
    else:
        return "causal"


class BaseCache:
    """Common cache contract: state round trip and trimming."""

    @property
    def state(self) -> StateView:
        """Return the empty state of a cache that stores nothing."""
        return []

    @state.setter
    def state(self, v: StateTree, /) -> None:
        """Accept only an empty state."""
        if v is not None and v:
            raise ValueError("This cache has no state but a state was set.")

    @property
    def meta_state(self) -> StateView:
        """Return the empty metadata of a cache without configuration."""
        return ""

    @meta_state.setter
    def meta_state(self, v: StateTree, /) -> None:
        """Accept only empty metadata."""
        if v is not None and v:
            raise ValueError("This cache has no meta_state but a meta_state was set.")

    def is_trimmable(self) -> bool:
        """Report whether tokens can be removed from the end."""
        return False

    def size(self) -> int:
        """
        Return the size (i.e. sequence length) of the cache.

        Not every cache is required to implement this, in which case the size
        will always be 0 (though the cache may not be empty).
        """
        return 0

    def empty(self) -> bool:
        """
        Return if the cache is empty or not.
        """
        raise NotImplementedError("Cache sub-class must implement this.")


class KVCache(BaseCache):
    """Append attention keys and values in 256-token allocation increments.

    Inputs have shape ``(batch, heads, tokens, head_dim)``; key and value head
    widths can differ. ``offset`` is the logical token count, while allocated
    buffers can be longer. ``state`` and ``update_and_fetch`` expose only the
    logical prefix.
    """

    step = 256

    def __init__(self) -> None:
        """Create an empty dense cache."""
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Append one step of keys and values and return the logical prefix.

        Storage grows in ``step``-token increments; the returned arrays are
        sliced to ``offset`` so attention never reads spare capacity.
        """
        prev = self.offset
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            k_shape = (B, n_kv_heads, n_steps * self.step, k_head_dim)
            v_shape = (B, n_kv_heads, n_steps * self.step, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                assert self.values is not None
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        assert self.keys is not None and self.values is not None
        self.offset += keys.shape[2]
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def size(self) -> int:
        """Return the number of cached tokens."""
        return self.offset

    @property
    def state(self) -> tuple[mx.array | None, mx.array | None]:
        """Return keys and values sliced to the logical offset."""
        if self.keys is None or self.offset == self.keys.shape[2]:
            return self.keys, self.values
        else:
            assert self.values is not None
            return (
                self.keys[..., : self.offset, :],
                self.values[..., : self.offset, :],
            )

    @state.setter
    def state(self, v: StateTree, /) -> None:
        self.keys, self.values = _array_pair_state(v)
        self.offset = 0 if self.keys is None else self.keys.shape[2]

    def is_trimmable(self) -> bool:
        """Report that dense KV entries can be trimmed."""
        return True

    def trim(self, n: int) -> int:
        """Drop up to ``n`` trailing tokens, returning the number removed."""
        if n <= 0:
            return 0
        n = min(self.offset, n)
        self.offset -= n
        return n

    def make_mask(
        self, N: int, return_array: bool = False, window_size: int | None = None
    ) -> mx.array | str | None:
        """Build the mask for ``N`` new tokens against this cache."""
        return create_attention_mask(
            N, offset=self.offset, return_array=return_array, window_size=window_size
        )

    def empty(self) -> bool:
        """Report whether no keys have been stored."""
        return self.keys is None


class RotatingKVCache(BaseCache):
    """Keep a rotating window of attention keys and values.

    ``offset`` counts all tokens processed and ``position`` is a buffer cursor,
    so they diverge after rotation. Single-token updates may return ring-buffer
    order; ``temporal_order`` reorders it. Chunked updates can temporarily
    exceed ``max_size`` to preserve each query's window. A rotated cache cannot
    be trimmed back to an arbitrary earlier prefix.
    """

    step = 256

    def __init__(self, max_size: int) -> None:
        """Create an empty cache whose window holds ``max_size`` tokens."""
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0
        self.max_size: int = max_size
        self.position: int = 0

    def _trim(
        self, trim_size: int, v: mx.array, append: mx.array | None = None
    ) -> mx.array:
        to_cat = [v[..., trim_size:, :] if trim_size > 0 else v]
        if append is not None:
            to_cat.append(append)
        return mx.concatenate(to_cat, axis=2)

    def temporal_order(self, v: mx.array) -> mx.array:
        """
        Rearrange the cache into temporal order, slicing off the end if unused.
        """
        if self.position == v.shape[2]:
            return v
        elif self.position < self.offset:
            return mx.concatenate(
                [v[..., self.position :, :], v[..., : self.position, :]], axis=2
            )
        else:
            return v[..., : self.position, :]

    def _update_concat(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        if self.keys is None:
            self.keys = keys
            self.values = values
        else:
            assert self.values is not None
            # Put the keys/values in temporal order to
            # preserve context
            self.keys = self.temporal_order(self.keys)
            self.values = self.temporal_order(self.values)
            self.position = self.keys.shape[2]

            # The largest size is self.max_size + S - 1 to ensure
            # every token gets at least self.max_size context
            trim_size = self.position - self.max_size + 1
            self.keys = self._trim(trim_size, self.keys, keys)
            self.values = self._trim(trim_size, self.values, values)
        assert self.keys is not None and self.values is not None
        self.offset += keys.shape[2]
        self.position = self.keys.shape[2]
        return self.keys, self.values

    def _update_in_place(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        # May not have hit the max size yet, so potentially
        # keep growing the cache
        B, n_kv_heads, S, k_head_dim = keys.shape
        prev = self.offset
        if self.keys is None or (
            prev >= self.keys.shape[2] and self.keys.shape[2] < self.max_size
        ):
            v_head_dim = values.shape[3]
            new_size = min(self.step, self.max_size - prev)
            k_shape = (B, n_kv_heads, new_size, k_head_dim)
            v_shape = (B, n_kv_heads, new_size, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                assert self.values is not None
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
            self.position = prev

        assert self.keys is not None and self.values is not None
        # Trim if needed
        trim_size = self.keys.shape[2] - self.max_size
        if trim_size > 0:
            self.keys = self._trim(trim_size, self.keys)
            self.values = self._trim(trim_size, self.values)
            self.position = self.max_size

        # Rotate
        if self.position == self.max_size:
            self.position = 0

        # Assign
        self.keys[..., self.position : self.position + S, :] = keys
        self.values[..., self.position : self.position + S, :] = values
        self.offset += S
        self.position += S

        # If the buffer is not full, slice off the end
        if self.offset < self.max_size:
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        return self.keys, self.values

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Append keys and values, rotating the window once it is full.

        Single-token steps may return ring-buffer order for the attention
        layer; multi-token steps concatenate in temporal order.
        """
        if keys.shape[2] == 1:
            return self._update_in_place(keys, values)
        return self._update_concat(keys, values)

    def size(self) -> int:
        """Return the number of cached tokens within the window."""
        return min(self.offset, self.max_size)

    @property
    def state(self) -> tuple[mx.array | None, mx.array | None]:
        """Return ring-buffer keys and values without reordering them."""
        if self.keys is not None and self.offset < self.keys.shape[2]:
            assert self.values is not None
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        else:
            return self.keys, self.values

    @state.setter
    def state(self, v: StateTree, /) -> None:
        self.keys, self.values = _array_pair_state(v)

    @property
    def meta_state(self):
        """Return window size, offset and buffer cursor as text."""
        return tuple(map(str, (self.max_size, self.offset, self.position)))

    @meta_state.setter
    def meta_state(self, v: StateTree, /) -> None:
        self.max_size, self.offset, self.position = _metadata_ints(v, 3)

    def is_trimmable(self) -> bool:
        """Report whether the cache has not rotated yet."""
        return self.offset < self.max_size

    def trim(self, n: int) -> int:
        """Drop up to ``n`` trailing tokens from the offset and cursor."""
        if not self.is_trimmable() or n <= 0:
            return 0
        n = min(self.offset, self.position, n)
        self.offset -= n
        self.position -= n
        return n

    def make_mask(
        self, N: int, window_size: int | None = None, return_array: bool = False
    ):
        """Build the mask for ``N`` new tokens, unrolling a full window."""
        if N > 1:
            window_size = window_size or self.max_size
            offset = min(self.max_size - 1, self.offset)
            if offset + N > window_size or return_array:
                return create_causal_mask(N, offset, window_size=window_size)
            else:
                return "causal"
        else:
            if window_size is None:
                return None
            # May need a mask for when window_size < max_size
            if self.offset >= window_size and self.max_size > window_size:
                idx = self.position
                if idx >= self.max_size:
                    idx = 0
                mask_size = self.offset + 1 if self.offset < self.max_size else self.max_size
                mask = mx.arange(mask_size) >= (mask_size - window_size)
                mask = mx.roll(mask, idx + 1)
                return mask

    def empty(self) -> bool:
        """Report whether no keys have been stored."""
        return self.keys is None
