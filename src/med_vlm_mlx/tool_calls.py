"""Chat turns, Gemma 4 function calls, and OpenAI assistant/tool history."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast
from uuid import uuid4

import mlx.core as mx
import numpy as np
from PIL import Image
from pydantic import TypeAdapter

from med_vlm_mlx.contracts import ImageSource, JSONObject, JSONValue
from med_vlm_mlx.generate import GenerationResult, PromptCacheState, generate
from med_vlm_mlx.generate.common import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
)
from med_vlm_mlx.generate.types import GenerateTextKwargs, ProcessorLike
from med_vlm_mlx.models.protocols import require_generation_model
from med_vlm_mlx.prompt_utils import apply_chat_template
from med_vlm_mlx.vision_cache import VisionFeatureCache

_OBJECT = TypeAdapter(JSONObject)
_LIST = TypeAdapter(list[JSONObject])
_CALL = re.compile(r"<\|tool_call>(.*?)<tool_call\|>", re.S)
_THOUGHT = re.compile(r"<\|channel>thought\b.*?(?:<channel\|>|$)", re.S)


class _Schema(Protocol):
    def validate(self, instance: object) -> None: ...


class _Factory(Protocol):
    def __call__(self, schema: JSONObject) -> _Schema: ...
    def check_schema(self, schema: JSONObject) -> None: ...


class _HasTokenizer(Protocol):
    tokenizer: object


class _Library(Protocol):
    Draft202012Validator: _Factory
    ValidationError: type[Exception]
    SchemaError: type[Exception]


def _inline(schema: JSONValue) -> None:
    if isinstance(schema, dict):
        if "$ref" in schema or "$dynamicRef" in schema:
            raise ValueError("Function parameters must use inline JSON schemas")
        for value in schema.values():
            _inline(value)
    elif isinstance(schema, list):
        for value in schema:
            _inline(value)


def normalize_images(
    image: ImageSource | Sequence[ImageSource] | None,
) -> list[ImageSource] | None:
    """Accept one image source or a sequence without iterating characters of a string."""
    if image is None:
        return None
    if isinstance(image, (str, Path, Image.Image, np.ndarray, mx.array)):
        return [image]
    items = list(image)
    return items or None


class ToolTurn:
    """Validate declared functions, replay matched results, and decode one assistant turn."""

    def __init__(self, tools: list[JSONObject], choice: str = "auto"):
        if not tools or choice not in {"auto", "required", "none"}:
            raise ValueError(
                "Declare functions and select auto, required, or none tool choice"
            )
        self.tools = tools
        self.choice = choice
        self.library = cast(_Library, import_module("jsonschema"))
        self.validators: dict[str, _Schema] = {}
        branches: list[JSONValue] = []
        for tool in tools:
            fn = _OBJECT.validate_python(tool.get("function"), strict=True)
            name = fn.get("name")
            if (
                tool.get("type") != "function"
                or not isinstance(name, str)
                or not re.fullmatch(r"[a-zA-Z_][\w.-]*", name)
                or name in self.validators
            ):
                raise ValueError("Each function needs a unique name")
            schema = _OBJECT.validate_python(fn.get("parameters"), strict=True)
            if schema.get("type") != "object":
                raise ValueError("Function parameters must be an object schema")
            _inline(schema)
            try:
                self.library.Draft202012Validator.check_schema(schema)
            except self.library.SchemaError as exc:
                raise ValueError(str(exc)) from exc
            self.validators[name] = self.library.Draft202012Validator(schema)
            branches.append(
                {
                    "type": "object",
                    "properties": {"name": {"const": name}, "arguments": schema},
                    "required": ["name", "arguments"],
                    "additionalProperties": False,
                }
            )
        self.schema: JSONObject | None = (
            {"anyOf": branches} if choice == "required" else None
        )

    def _function(self, value: JSONValue) -> JSONObject:
        fn = _OBJECT.validate_python(value, strict=True)
        name = fn.get("name")
        if not isinstance(name, str) or name not in self.validators:
            raise ValueError(f"Undeclared function: {name!r}")
        raw = fn.get("arguments")
        args = (
            _OBJECT.validate_json(raw)
            if isinstance(raw, str)
            else _OBJECT.validate_python(raw, strict=True)
        )
        try:
            self.validators[name].validate(args)
        except self.library.ValidationError as exc:
            raise ValueError(f"Invalid arguments for {name}: {exc}") from exc
        return {"name": name, "arguments": args}

    def history(self, messages: list[JSONObject]) -> list[JSONObject]:
        pending: dict[str, JSONValue] = {}
        history: list[JSONObject] = []
        for msg in messages:
            role = msg.get("role")
            if role == "tool":
                ref = msg.get("tool_call_id")
                if not isinstance(ref, str) or ref not in pending:
                    raise ValueError("Tool result must reference a pending call ID")
                name = pending.pop(ref)
                if msg.get("name", name) != name or not isinstance(
                    msg.get("content"), str
                ):
                    raise ValueError(
                        "Tool result requires matching name and text content"
                    )
                history.append({**msg, "name": name})
                continue
            if pending:
                raise ValueError("Supply all tool results before continuing")
            if "tool_calls" in msg:
                calls: list[JSONValue] = []
                for call in _LIST.validate_python(msg["tool_calls"], strict=True):
                    ref = call.get("id")
                    if (
                        role != "assistant"
                        or call.get("type") != "function"
                        or not isinstance(ref, str)
                        or not ref
                        or ref in pending
                    ):
                        raise ValueError("Assistant function calls need unique IDs")
                    fn = self._function(call.get("function"))
                    pending[ref] = fn["name"]
                    calls.append({**call, "function": fn})
                history.append({**msg, "tool_calls": calls})
            else:
                history.append(msg)
        if pending:
            raise ValueError("Supply a tool result for each pending call")
        if not history or history[0].get("role") != "system":
            instruction = (
                "Answer the question directly without calling any functions."
                if self.choice == "none"
                else "Use the available functions when needed. After receiving tool "
                "results, answer the question using those results."
            )
            history.insert(0, {"role": "system", "content": instruction})
        return history

    def assistant(self, output: str) -> JSONObject:
        functions: list[JSONObject] = []
        if self.schema is not None:
            functions.append(self._function(_OBJECT.validate_json(output)))
            text = ""
        else:
            visible = _THOUGHT.sub("", output)
            parse = cast(
                Callable[[str], JSONObject],
                import_module("_medgemma_gemma4.tool_parser").parse_tool_call,
            )
            functions.extend(
                self._function(parse(m[1])) for m in _CALL.finditer(visible)
            )
            text = _CALL.sub("", visible).strip()
            if self.choice == "none" and functions:
                raise ValueError("Model emitted a function call with tool_choice='none'")
            if (
                "<|tool_call>" in text
                or "<tool_call|>" in text
                or not (functions or text)
            ):
                raise ValueError("Incomplete MedGemma 2 tool response")
        message: JSONObject = {"role": "assistant", "content": text or None}
        if functions:
            message["tool_calls"] = [
                {
                    "id": uuid4().hex,
                    "type": "function",
                    "function": {
                        "name": fn["name"],
                        "arguments": json.dumps(fn["arguments"], allow_nan=False),
                    },
                }
                for fn in functions
            ]
        return message

    def truncated(self, output: str) -> JSONObject:
        """Return the text before a function call that the token limit cut short."""
        text = ""
        if self.schema is None:
            text = _THOUGHT.sub("", output).partition("<|tool_call>")[0].strip()
        return {"role": "assistant", "content": text or None}


def required_processor(
    tokenizer: object, schema: JSONObject
) -> Callable[[mx.array, mx.array], mx.array]:
    from _medgemma_gemma4.structured import build_json_schema_logits_processor

    return build_json_schema_logits_processor(tokenizer, schema)


def chat_turn(
    model: object,
    processor: object,
    messages: list[JSONObject],
    *,
    tools: list[JSONObject] | None = None,
    tool_choice: str = "auto",
    image: ImageSource | Sequence[ImageSource] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    top_k: int = DEFAULT_TOP_K,
    prefill_step_size: int | None = None,
    prompt_cache_state: PromptCacheState | None = None,
    vision_cache: VisionFeatureCache | None = None,
) -> tuple[JSONObject, GenerationResult]:
    """Run one chat turn on MedGemma 1/1.5 or MedGemma 2 and return message + metrics."""
    native = require_generation_model(model)
    images = normalize_images(image)
    has_tool_history = any(
        msg.get("role") == "tool" or "tool_calls" in msg for msg in messages
    )
    opts: GenerateTextKwargs = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "max_tokens": max_tokens,
    }
    if prefill_step_size is not None:
        opts["prefill_step_size"] = prefill_step_size
    if prompt_cache_state is not None:
        opts["prompt_cache_state"] = prompt_cache_state
    if vision_cache is not None:
        opts["vision_cache"] = vision_cache

    if tools is None and not has_tool_history:
        if tool_choice not in {"auto", "none"}:
            raise ValueError("tool_choice='required' requires declared tools")
        prompt = apply_chat_template(
            processor,
            native.config,
            messages,
            num_images=len(images or ()),
        )
        if not isinstance(prompt, str):
            raise TypeError("Expected a rendered chat prompt")
        result = generate(
            native, cast(ProcessorLike, processor), prompt, image=images, **opts
        )
        text = (
            _THOUGHT.sub("", result.text).strip()
            if native.config.model_type == "gemma4"
            else result.text
        )
        return {"role": "assistant", "content": text or None}, result

    if native.config.model_type != "gemma4":
        raise ValueError("Function calling requires MedGemma 2")
    turn = ToolTurn(tools or [], tool_choice)
    rendered_history = turn.history(messages)
    if tool_choice != "none" or has_tool_history:
        prompt = apply_chat_template(
            processor,
            native.config,
            rendered_history,
            tools=cast(list[JSONValue], turn.tools),
            num_images=len(images or ()),
        )
    else:
        prompt = apply_chat_template(
            processor,
            native.config,
            rendered_history,
            num_images=len(images or ()),
        )
    if not isinstance(prompt, str):
        raise TypeError("Expected a rendered chat prompt")
    if turn.schema is not None:
        opts["logits_processors"] = [
            required_processor(cast(_HasTokenizer, processor).tokenizer, turn.schema)
        ]
    result = generate(
        native, cast(ProcessorLike, processor), prompt, image=images, **opts
    )
    return turn.assistant(result.text), result


def chat(
    model: object,
    processor: object,
    messages: list[JSONObject],
    *,
    tools: list[JSONObject] | None = None,
    tool_choice: str = "auto",
    image: ImageSource | Sequence[ImageSource] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    top_k: int = DEFAULT_TOP_K,
    prefill_step_size: int | None = None,
    prompt_cache_state: PromptCacheState | None = None,
    vision_cache: VisionFeatureCache | None = None,
) -> JSONObject:
    """Return one assistant message for MedGemma 1/1.5 or MedGemma 2.

    Supports plain multi-turn chat on both Gemma 3 and Gemma 4 checkpoints, and
    schema-validated function calling on MedGemma 2 (Gemma 4) when ``tools``
    are supplied. Pass ``prompt_cache_state`` and ``vision_cache`` (or use
    :class:`Session`) to reuse KV and image features across turns.
    """
    message, _ = chat_turn(
        model,
        processor,
        messages,
        tools=tools,
        tool_choice=tool_choice,
        image=image,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        prefill_step_size=prefill_step_size,
        prompt_cache_state=prompt_cache_state,
        vision_cache=vision_cache,
    )
    return message
