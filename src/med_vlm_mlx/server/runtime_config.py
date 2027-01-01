"""Server settings that can be changed at runtime, without a restart."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import (
    Literal,
    TypedDict,
    cast,
)

from med_vlm_mlx.contracts import JSONObject, JSONValue

type SettingValue = str | int | float | bool | None
type KnobType = Literal["int", "float_or_none"]


class KnobSpec(TypedDict):
    """Internal specification of one runtime setting."""

    type: KnobType
    default: SettingValue
    help: str


class KnobSchema(TypedDict):
    """JSON-serializable view of one runtime setting."""

    name: str
    type: KnobType
    default: SettingValue
    reload_kinds: list[str]
    allowed: list[str] | None
    help: str


class KnobRejection(TypedDict):
    """Reason a requested setting change was not applied."""

    name: str
    reason: str


# The built-in constructors ARE the numeric validation boundary. They accept
# raw decoded JSON here so invalid containers/null retain Python's original
# TypeError text; on success their results are always int/float, respectively.
_json_int = cast(Callable[[JSONValue], int], int)
_json_float = cast(Callable[[JSONValue], float], float)

DEFAULT_TOKEN_QUEUE_TIMEOUT = 600.0

logger = logging.getLogger("med_vlm_mlx.server")

_KNOB_SPEC: dict[str, KnobSpec] = {
    "token_queue_timeout": {
        "type": "float_or_none",
        "default": DEFAULT_TOKEN_QUEUE_TIMEOUT,
        "help": "Token queue wait timeout in seconds. Use null to disable the timeout.",
    },
    "vision_cache_size": {
        "type": "int",
        "default": 20,
        "help": "Vision feature cache capacity.",
    },
}


def _env_token_queue_timeout() -> float | None:
    raw = os.environ.get("MLX_VLM_TOKEN_QUEUE_TIMEOUT", "")
    if raw == "":
        return DEFAULT_TOKEN_QUEUE_TIMEOUT
    try:
        timeout = float(raw)
    except ValueError:
        logger.warning(
            "Invalid MLX_VLM_TOKEN_QUEUE_TIMEOUT=%r; falling back to %ss.",
            raw,
            DEFAULT_TOKEN_QUEUE_TIMEOUT,
        )
        return DEFAULT_TOKEN_QUEUE_TIMEOUT
    return timeout if 0 < timeout <= threading.TIMEOUT_MAX else None


@dataclass
class RuntimeConfig:
    """Runtime-tunable generation and cache settings guarded by a lock.

    Values read from the environment at startup are retained as per-setting
    defaults so ``apply_changes(op="replace")`` can restore them.
    """

    token_queue_timeout: float | None = DEFAULT_TOKEN_QUEUE_TIMEOUT
    vision_cache_size: int = 20

    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )
    _env_defaults: dict[str, SettingValue] = field(
        default_factory=dict[str, SettingValue], repr=False, compare=False
    )

    @classmethod
    def from_env(cls) -> RuntimeConfig:
        """Read settings from their environment variables.

        The resolved values also become the defaults restored by a later
        ``replace`` update.
        """
        cfg = cls(
            token_queue_timeout=_env_token_queue_timeout(),
            vision_cache_size=int(os.environ.get("MLX_VLM_VISION_CACHE_SIZE", "20")),
        )
        cfg._env_defaults = {name: getattr(cfg, name) for name in _KNOB_SPEC}
        return cfg

    def schema(self) -> list[KnobSchema]:
        """Return each setting's type, default, allowed values and reload kinds."""
        return [
            {
                "name": name,
                "type": spec["type"],
                "default": spec["default"],
                "reload_kinds": sorted(self.reload_kinds({name: spec["default"]})),
                "allowed": None,
                "help": spec["help"],
            }
            for name, spec in _KNOB_SPEC.items()
        ]

    def current(self) -> dict[str, SettingValue]:
        """Return a snapshot of the current setting values."""
        with self._lock:
            return {name: getattr(self, name) for name in _KNOB_SPEC}

    def apply_changes(
        self, payload: JSONObject, op: str = "merge"
    ) -> tuple[dict[str, SettingValue], list[KnobRejection]]:
        """Apply requested settings and report accepted and rejected entries.

        ``op="replace"`` first restores the startup environment values. Unknown
        names and values failing type or range validation are rejected without
        changing the others.
        """
        if op == "replace":
            with self._lock:
                for name in _KNOB_SPEC:
                    restored = self._env_defaults.get(name, _KNOB_SPEC[name]["default"])
                    setattr(self, name, restored)
        return self._apply_validated(payload)

    def _apply_validated(
        self, payload: JSONObject
    ) -> tuple[dict[str, SettingValue], list[KnobRejection]]:
        applied: dict[str, SettingValue] = {}
        rejected: list[KnobRejection] = []
        with self._lock:
            for name, raw in payload.items():
                if name not in _KNOB_SPEC:
                    rejected.append({"name": name, "reason": "unknown knob"})
                    continue
                spec = _KNOB_SPEC[name]
                try:
                    value = _coerce(spec["type"], raw)
                    if (
                        name == "token_queue_timeout"
                        and isinstance(value, (int, float))
                        and value < 0
                    ):
                        value = None
                except (TypeError, ValueError, OverflowError) as exc:
                    rejected.append({"name": name, "reason": str(exc)})
                    continue
                setattr(self, name, value)
                applied[name] = value
        return applied, rejected

    def fingerprint(self) -> str:
        """Identify the settings used when loading the model."""
        with self._lock:
            blob = json.dumps([("vision_cache_size", self.vision_cache_size)]).encode()
        return hashlib.sha256(blob).hexdigest()

    @staticmethod
    def reload_kinds(applied: dict[str, SettingValue]) -> set[str]:
        """Queue timeouts apply immediately. Only the vision cache needs a reload."""
        return {"text_generation"} if "vision_cache_size" in applied else set()


def _coerce(kind: KnobType, raw: JSONValue) -> SettingValue:
    if isinstance(raw, bool):
        raise ValueError("must be a number, not a boolean")
    if kind == "int":
        count = _json_int(raw)
        if count < 0 or (isinstance(raw, float) and not raw.is_integer()):
            raise ValueError("must be a whole number, zero or greater")
        return count
    if raw is None or raw == "":
        return None
    value = _json_float(raw)
    # NaN fails this comparison too. A longer wait overflows the queue's timer.
    if not value <= threading.TIMEOUT_MAX:
        raise ValueError(f"must be at most {threading.TIMEOUT_MAX:.0f}; null disables it")
    return None if value == 0 else value
