"""MLX Metal cache-limit setup aligned with medmlx-core."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import cast

import mlx.core as mx
from medmlx_core import runtime as medmlx_runtime
from medmlx_core.errors import InvalidInputError

_CACHE_LIMIT_VARIABLE = "MEDMLX_MLX_CACHE_LIMIT_MB"
_GIB = 1 << 30
_MIB = 1 << 20


def _fallback_cache_limit_bytes() -> int | None:
    """Mirror ``medmlx_core.runtime.apply_default_cache_limit`` on core 0.3.7."""
    raw = os.environ.get(_CACHE_LIMIT_VARIABLE)
    if raw is not None and raw.strip():
        text = raw.strip().casefold()
        if text in {"off", "unlimited", "none"}:
            return None
        if not (text.isdigit() and text.isascii()):
            raise InvalidInputError(
                f"{_CACHE_LIMIT_VARIABLE} must be a non-negative integer (MiB) or "
                f"'unlimited'; got {raw!r}"
            )
        return int(text) * _MIB
    total = medmlx_runtime.probe_mlx_runtime().memory_bytes
    if total is None:
        return _GIB
    if total <= 24 * _GIB:
        return 512 * _MIB
    if total <= 48 * _GIB:
        return _GIB
    return 2 * _GIB


def apply_default_cache_limit() -> int | None:
    """Honor ``medmlx_core.runtime.apply_default_cache_limit`` (or matching cap)."""
    apply_limit: object = getattr(medmlx_runtime, "apply_default_cache_limit", None)
    if callable(apply_limit):
        return cast(Callable[[object], int | None], apply_limit)(mx)
    target = _fallback_cache_limit_bytes()
    if target is None:
        return None
    setter: object = getattr(mx, "set_cache_limit", None)
    if callable(setter):
        cast(Callable[[int], int], setter)(target)
        return target
    return None
