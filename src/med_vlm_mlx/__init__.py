"""MedGemma multimodal inference on MLX."""

import atexit
import os
import sys
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from med_vlm_mlx._stream_cleanup import clear_mlx_streams
from med_vlm_mlx.version import __version__

if TYPE_CHECKING:
    from med_vlm_mlx.convert import convert as convert
    from med_vlm_mlx.generate import (
        BatchResponse as BatchResponse,
    )
    from med_vlm_mlx.generate import (
        BatchStats as BatchStats,
    )
    from med_vlm_mlx.generate import (
        GenerationResult as GenerationResult,
    )
    from med_vlm_mlx.generate import (
        PromptCacheState as PromptCacheState,
    )
    from med_vlm_mlx.generate import (
        batch_generate as batch_generate,
    )
    from med_vlm_mlx.generate import (
        generate as generate,
    )
    from med_vlm_mlx.generate import (
        stream_generate as stream_generate,
    )
    from med_vlm_mlx.medmlx import load_model as load_model
    from med_vlm_mlx.medmlx import run as run
    from med_vlm_mlx.prompt_utils import (
        apply_chat_template as apply_chat_template,
    )
    from med_vlm_mlx.prompt_utils import (
        get_message_json as get_message_json,
    )
    from med_vlm_mlx.session import ChatResult as ChatResult
    from med_vlm_mlx.session import Session as Session
    from med_vlm_mlx.tool_calls import chat as chat
    from med_vlm_mlx.utils import (
        load as load,
    )
    from med_vlm_mlx.utils import (
        prepare_inputs as prepare_inputs,
    )
    from med_vlm_mlx.utils import (
        process_image as process_image,
    )
    from med_vlm_mlx.vision_cache import VisionFeatureCache as VisionFeatureCache

# MLX streams are thread-local and must be released before interpreter teardown.
atexit.register(clear_mlx_streams)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BatchResponse": ("med_vlm_mlx.generate", "BatchResponse"),
    "BatchStats": ("med_vlm_mlx.generate", "BatchStats"),
    "ChatResult": ("med_vlm_mlx.session", "ChatResult"),
    "GenerationResult": ("med_vlm_mlx.generate", "GenerationResult"),
    "PromptCacheState": ("med_vlm_mlx.generate", "PromptCacheState"),
    "Session": ("med_vlm_mlx.session", "Session"),
    "VisionFeatureCache": ("med_vlm_mlx.vision_cache", "VisionFeatureCache"),
    "apply_chat_template": ("med_vlm_mlx.prompt_utils", "apply_chat_template"),
    "batch_generate": ("med_vlm_mlx.generate", "batch_generate"),
    "chat": ("med_vlm_mlx.tool_calls", "chat"),
    "convert": ("med_vlm_mlx.convert", "convert"),
    "generate": ("med_vlm_mlx.generate", "generate"),
    "get_message_json": ("med_vlm_mlx.prompt_utils", "get_message_json"),
    "load": ("med_vlm_mlx.utils", "load"),
    "load_model": ("med_vlm_mlx.medmlx", "load_model"),
    "prepare_inputs": ("med_vlm_mlx.utils", "prepare_inputs"),
    "process_image": ("med_vlm_mlx.utils", "process_image"),
    "run": ("med_vlm_mlx.medmlx", "run"),
    "stream_generate": ("med_vlm_mlx.generate", "stream_generate"),
}

__all__ = [
    "BatchResponse",
    "BatchStats",
    "ChatResult",
    "GenerationResult",
    "PromptCacheState",
    "Session",
    "VisionFeatureCache",
    "__version__",
    "apply_chat_template",
    "batch_generate",
    "chat",
    "convert",
    "generate",
    "get_message_json",
    "load",
    "load_model",
    "prepare_inputs",
    "process_image",
    "run",
    "stream_generate",
]


# Submodules whose names collide with top-level function exports.
_SHADOWED_SUBMODULES = frozenset({"convert", "generate"})


class _MedVlmModule(ModuleType):
    def __setattr__(self, name: str, value: object) -> None:
        if name in _SHADOWED_SUBMODULES and isinstance(value, ModuleType):
            return
        super().__setattr__(name, value)


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    return getattr(import_module(module_name), attr_name)


sys.modules[__name__].__class__ = _MedVlmModule
