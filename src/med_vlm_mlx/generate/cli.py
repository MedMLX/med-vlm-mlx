"""Text generation from medical image and text prompts on Metal."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import cast

import mlx.core as mx
from medmlx_core.runtime import apply_default_cache_limit
from medmlx_core.typing import MlxRuntime
from pydantic import TypeAdapter

from med_vlm_mlx.contracts import ImageSource, JSONObject
from med_vlm_mlx.generate.common import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE
from med_vlm_mlx.generate.dispatch import generate
from med_vlm_mlx.generate.types import GenerateTextKwargs, ProcessorLike
from med_vlm_mlx.models.protocols import require_generation_model
from med_vlm_mlx.prompt_utils import apply_chat_template
from med_vlm_mlx.utils import load

DEFAULT_MODEL_PATH = "mlx-community/medgemma-1.5-4b-it-4bit"
DEFAULT_SEED = 0
DEFAULT_THINKING_START_TOKEN = "<think>"
DEFAULT_THINKING_END_TOKEN = "</think>"


class GenerationCLIArguments(argparse.Namespace):
    """Validated parser values for the medical text-generation entry point."""

    model: str
    revision: str | None
    image: list[str] | None
    prompt: list[str]
    system: str | None
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    seed: int
    prefill_step_size: int | None
    chat_jsonl: bool
    verbose: bool


def positive_int(value: str) -> int:
    """Parse a positive token count before a checkpoint is loaded."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_arguments(argv: list[str] | None = None) -> GenerationCLIArguments:
    """Parse the supported medical inputs and autoregressive sampling controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--revision", help="Hugging Face checkpoint revision.")
    parser.add_argument("--image", nargs="+", help="Image paths or URLs.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", nargs="+")
    mode.add_argument(
        "--chat-jsonl",
        action="store_true",
        help="Read tool turns from stdin and retain the model until EOF.",
    )
    parser.add_argument("--system", help="Optional system instruction.")
    parser.add_argument("--max-tokens", type=positive_int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--prefill-step-size", type=positive_int)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv, namespace=GenerationCLIArguments())
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be nonnegative and finite")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    if args.top_k < 0:
        parser.error("--top-k must be nonnegative")
    return args


def main() -> None:
    """Load a maintained architecture and generate text on the Metal device."""
    args = parse_arguments()
    if not mx.metal.is_available():
        raise RuntimeError("Medical inference requires an Apple Silicon Mac with Metal")
    mx.set_default_device(mx.gpu)
    apply_default_cache_limit(cast(MlxRuntime, mx))
    mx.random.seed(args.seed)
    loaded_model, loaded_processor = load(
        args.model,
        revision=args.revision,
        trust_remote_code=False,
    )
    model = require_generation_model(loaded_model)
    processor = cast(ProcessorLike, loaded_processor)
    if args.chat_jsonl:
        from med_vlm_mlx.session import Session

        objects = TypeAdapter(list[JSONObject])
        strings = TypeAdapter(list[str])
        session = Session.from_loaded(model, processor)
        try:
            for line in sys.stdin:
                if not line.strip():
                    continue
                packet = TypeAdapter(JSONObject).validate_json(line)
                raw_tools = packet.get("tools")
                tools = (
                    objects.validate_python(raw_tools)
                    if raw_tools is not None
                    else None
                )
                raw_image = packet.get("image")
                if raw_image is None:
                    line_images: list[ImageSource] | None = (
                        list[ImageSource](args.image) if args.image else None
                    )
                elif isinstance(raw_image, str):
                    line_images = [raw_image]
                else:
                    line_images = list[ImageSource](strings.validate_python(raw_image))
                raw_max_tokens = packet.get("max_tokens", args.max_tokens)
                turn_max_tokens = TypeAdapter(int).validate_python(
                    raw_max_tokens, strict=True
                )
                result = session.chat(
                    objects.validate_python(packet["messages"]),
                    tools=tools,
                    tool_choice=TypeAdapter(str).validate_python(
                        packet.get("tool_choice", "auto")
                    ),
                    image=line_images,
                    max_tokens=turn_max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    prefill_step_size=args.prefill_step_size,
                )
                print(json.dumps(result.message, allow_nan=False), flush=True)
        finally:
            session.close()
        return
    messages: list[JSONObject] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": " ".join(args.prompt)})
    prompt = apply_chat_template(
        processor,
        model.config,
        messages,
        num_images=len(args.image or []),
    )
    if not isinstance(prompt, str):
        raise TypeError("The medical chat template must return text")
    options: GenerateTextKwargs = {
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
    }
    if args.prefill_step_size is not None:
        options["prefill_step_size"] = args.prefill_step_size
    result = generate(
        model,
        processor,
        prompt,
        image=args.image,
        verbose=args.verbose,
        **options,
    )
    if not args.verbose:
        print(result.text)
