"""Request and response models for the compatible HTTP API."""

import os
from typing import (
    TYPE_CHECKING,
    Literal,
    Required,
    cast,
)

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing_extensions import TypedDict

from med_vlm_mlx.contracts import JSONObject, JSONValue

if TYPE_CHECKING:
    from med_vlm_mlx.server.generation import GenerationMetrics

from med_vlm_mlx.generate import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
)
from med_vlm_mlx.generate.ar import normalize_resize_shape
from med_vlm_mlx.sample_utils import validate_sampling


def get_server_max_tokens():
    """Read the default output limit from ``MLX_VLM_MAX_TOKENS``."""
    return int(os.environ.get("MLX_VLM_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)))


_TOOL_REQUEST_FIELDS = ("tool_parser",)
_TOOL_ITEM_TYPES = frozenset(
    {
        "function_call",
        "function_call_output",
        "shell_call",
        "shell_call_output",
        "apply_patch_call",
        "apply_patch_call_output",
        "tool_use",
        "tool_result",
    }
)
# Removed features. Request models accept unknown fields, so these must fail
# loudly instead of being dropped and changing what the caller asked for.
_REMOVED_REQUEST_FIELDS = {
    "stop": "custom stop sequences are unavailable",
    "context_management": "context compaction is outside the medical runtime",
    "adapter_path": "adapter loading is outside the medical runtime",
}
# Removed sampling options, with the values that never changed the output.
# OpenAI-compatible clients send several of these by default.
_REMOVED_SAMPLING_FIELDS: dict[str, tuple[object, ...]] = {
    "min_p": (0,),
    "top_n_sigma": (0,),
    "p_less": (False,),
    "typical_p": (1,),
    "repetition_penalty": (1, 0),
    "presence_penalty": (0,),
    "frequency_penalty": (0,),
    "logit_bias": ({},),
}
_VIDEO_PART_TYPES = frozenset({"video", "input_video", "video_url"})
_AUDIO_PART_TYPES = frozenset({"audio", "input_audio"})


def _reject_unsupported_items(value: object) -> None:
    # A stack rather than recursion: request data sets the nesting depth.
    pending = [value]
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending.extend(cast(list[object], value))
        elif isinstance(value, dict):
            item = cast(dict[str, object], value)
            _reject_unsupported_item(item)
            pending.append(item.get("content"))


def _reject_unsupported_item(item: dict[str, object]) -> None:
    kind = item.get("type")
    if kind is not None and not isinstance(kind, str):
        raise ValueError("Content item type must be a string")
    if kind in _VIDEO_PART_TYPES:
        raise ValueError("Video inputs are outside the medical runtime")
    if kind in _AUDIO_PART_TYPES:
        raise ValueError("Audio inputs are outside the medical runtime")
    if (
        kind in _TOOL_ITEM_TYPES
    ):
        raise ValueError("Tool calling is outside the medical runtime")
    if kind in ("image_url", "input_image"):
        source = item.get("image_url")
        if isinstance(source, dict):
            source = cast(dict[str, object], source).get("url")
        if not isinstance(source, str):
            raise ValueError("HTTP images require a base64 data:image URI")
        header, separator, data = source.partition(",")
        if not (
            separator
            and data
            and header.startswith("data:image/")
            and header.endswith(";base64")
        ):
            # The Python image loader accepts URLs and paths; the HTTP boundary
            # must not let request data read the server's network or filesystem.
            raise ValueError("HTTP images require a base64 data:image URI")


def _reject_unsupported_inputs(cls: type[BaseModel], data: object) -> object:
    """Validate media transport and reject unsupported request options.

    Request models accept unknown fields, so without this check these inputs
    would be dropped silently instead of failing validation.
    """
    if not isinstance(data, dict):
        return data
    request = cast(dict[str, object], data)
    if request.get("n") is not None and (type(request["n"]) is not int or request["n"] != 1):
        raise ValueError("Only n=1 is supported")
    if request.get("max_completion_tokens") is not None:
        if request.get("max_tokens") is not None:
            raise ValueError("Choose either max_tokens or max_completion_tokens")
        request = dict(request)
        request["max_tokens"] = request.pop("max_completion_tokens")
    for field in _TOOL_REQUEST_FIELDS:
        if request.get(field) is not None:
            raise ValueError(
                f"{field} is unsupported: tool calling is outside the medical runtime"
            )
    for field, reason in _REMOVED_REQUEST_FIELDS.items():
        if request.get(field) is not None:
            raise ValueError(f"{field} is unsupported: {reason}")
    for field, neutral in _REMOVED_SAMPLING_FIELDS.items():
        value = request.get(field)
        if value is not None and value not in neutral:
            raise ValueError(
                f"{field} is unsupported: sampling takes temperature, top_p, "
                "top_k and seed"
            )
    response_format = request.get("response_format")
    if response_format is not None and response_format != {"type": "text"}:
        raise ValueError(
            "response_format is unsupported: structured output is outside the "
            "medical runtime"
        )
    for field in ("messages", "input"):
        _reject_unsupported_items(request.get(field))
    # The OpenAI API reads null as an omitted option, for example "seed": null.
    return {field: value for field, value in request.items() if value is not None}


class FlexibleBaseModel(BaseModel):
    """Base model that ignores/accepts any unknown OpenAI SDK fields."""

    model_config = ConfigDict(extra="allow")


# OpenAI API Models


class ResponseInputTextParam(TypedDict, total=False):
    """Text content part of a Responses API input message."""

    text: Required[str]
    type: Required[
        Literal["input_text", "text"]
    ]  # The type of the input item. Always `input_text`.


class ResponseInputImageParam(TypedDict, total=False):
    """Image content part; file IDs are declared but rejected by the server."""

    detail: Literal["high", "low", "auto"]
    """The detail level of the image to be sent to the model.

    One of `high`, `low`, or `auto`. Validation preserves omission of this key.
    """
    type: Required[
        Literal["input_image"]
    ]  # The type of the input item. Always `input_image`.
    image_url: str | None
    file_id: str | None
    """A file reference. This server currently rejects file IDs."""


class ImageUrl(TypedDict, total=False):
    """URL wrapper used by chat-style image parts."""

    url: Required[str]


class ResponseImageUrlParam(TypedDict, total=False):
    """Chat-style image part carrying a required URL object."""

    type: Required[
        Literal["image_url"]
    ]  # The type of the input item. Always`image_url`.
    image_url: Required[ImageUrl]


type ResizeShapeInput = tuple[int] | tuple[int, int]

type ResponseInputContentParam = (
    ResponseInputTextParam | ResponseInputImageParam | ResponseImageUrlParam
)

type ResponseInputMessageContentListParam = list[ResponseInputContentParam]


class ResponseOutputText(TypedDict, total=False):
    """Text item of an assistant response."""

    text: Required[str]
    type: Required[
        Literal["output_text"]
    ]  # The type of the output item. Always `output_text`


type ResponseOutputMessageContentList = list[ResponseOutputText]


class ChatMessage(FlexibleBaseModel):
    """One chat message; ``content`` is text or a list of typed parts."""

    role: Literal["user", "assistant", "system", "developer", "tool"] = Field(
        ...,
        description="Role of the message sender.",
    )
    content: (
        str
        | ResponseInputMessageContentListParam
        | ResponseOutputMessageContentList
        | None
    ) = Field(default=None, description="Content of the message.")
    reasoning_content: str | None = Field(
        default=None,
        description="Thinking/reasoning content (when thinking is enabled).",
    )
    reasoning: str | None = Field(
        default=None,
        description=(
            "Deprecated alias for reasoning_content, kept for backward compatibility."
        ),
    )

    @model_validator(mode="after")
    def sync_reasoning_aliases(self):
        """Mirror ``reasoning`` and ``reasoning_content`` onto each other."""
        if self.reasoning_content is None and self.reasoning is not None:
            self.reasoning_content = self.reasoning
        elif self.reasoning is None and self.reasoning_content is not None:
            self.reasoning = self.reasoning_content
        return self


class PromptTokensDetails(BaseModel):
    """Prompt token breakdown reported by compatible APIs."""

    cached_tokens: int = 0


class GenerationTimings(BaseModel):
    """Per-request timing breakdown."""

    prompt_n: int
    cache_n: int
    predicted_n: int
    prompt_ms: float
    prompt_per_token_ms: float
    prompt_per_second: float
    predicted_ms: float
    predicted_per_token_ms: float
    predicted_per_second: float
    peak_memory: float = 0.0

    @staticmethod
    def _derive_gen_tps(token_times: list[float]) -> float | None:
        if len(token_times) < 2:
            return None
        elapsed = token_times[-1] - token_times[0]
        return (len(token_times) - 1) / elapsed if elapsed > 0 else None

    @classmethod
    def from_metrics(
        cls,
        metrics: "GenerationMetrics",
        prompt_tokens: int,
        output_tokens: int,
    ) -> "GenerationTimings":
        """Build timings from one request's generation metrics.

        ``prompt_n`` excludes cached prompt tokens; rates are zero when the
        metric needed to derive them is missing or zero.
        """
        generation_tps = getattr(metrics, "rate", None)
        if generation_tps is None:
            generation_tps = metrics.generation_tps or cls._derive_gen_tps(
                metrics.token_times
            )
        cached_tokens = metrics.cached_tokens
        prompt_n = max(0, int(prompt_tokens) - int(cached_tokens))
        prompt_s = prompt_tokens / metrics.prompt_tps if metrics.prompt_tps else 0.0
        prompt_ms = prompt_s * 1000.0
        predicted_ms = (
            output_tokens / generation_tps * 1000.0 if generation_tps else 0.0
        )
        return cls(
            prompt_n=prompt_n,
            cache_n=int(cached_tokens),
            predicted_n=int(output_tokens),
            prompt_ms=prompt_ms,
            prompt_per_token_ms=(prompt_ms / prompt_n) if prompt_n else 0.0,
            prompt_per_second=(prompt_n / prompt_s) if prompt_s else 0.0,
            predicted_ms=predicted_ms,
            predicted_per_token_ms=(
                predicted_ms / output_tokens if output_tokens else 0.0
            ),
            predicted_per_second=float(generation_tps or 0.0),
            peak_memory=float(metrics.peak_memory or 0.0),
        )


class StreamingTimings(BaseModel):
    """Timing data available while a response is still streaming."""

    predicted_per_second: float | None = None


class VLMRequest(FlexibleBaseModel):
    """Sampling, media and thinking options shared by text requests."""

    model: str = Field(
        ...,
        description="The path to the local model directory or Hugging Face repo.",
    )
    max_tokens: int = Field(
        default_factory=get_server_max_tokens,
        ge=1,
        validate_default=True,
        description="Maximum number of tokens to generate.",
    )
    temperature: float = Field(
        DEFAULT_TEMPERATURE, description="Temperature for sampling."
    )
    top_p: float = Field(DEFAULT_TOP_P, description="Top-p sampling.")
    top_k: int = Field(0, strict=True, description="Top-k sampling.")
    seed: int = Field(DEFAULT_SEED, description="Seed for random generation.")
    enable_thinking: bool | None = Field(
        default=None,
        description=(
            "Override server thinking mode for this request. If omitted, the "
            "server default set by --enable-thinking is used."
        ),
    )
    reasoning: JSONValue | None = Field(
        default=None,
        description="OpenAI-compatible reasoning configuration.",
    )
    reasoning_effort: str | None = Field(
        default=None,
        description="OpenAI-compatible reasoning effort.",
    )
    thinking_budget: int | None = Field(
        default=None, description="Max thinking tokens."
    )
    thinking_start_token: str | None = Field(
        default=None, description="Thinking start token."
    )
    thinking_end_token: str | None = Field(
        default=None, description="Thinking end token."
    )
    logprobs: bool | None = Field(
        default=None,
        description="Return log-probabilities for each output token.",
    )
    top_logprobs: int | None = Field(
        default=None,
        description=(
            "Number of most-likely tokens to return at each position "
            "(0-20). Requires logprobs=true. The server-side cap is set by "
            "the TOP_LOGPROBS_K env var; values above the cap are clamped."
        ),
    )
    resize_shape: ResizeShapeInput | None = Field(
        default=None,
        description=(
            "Fit each image within this box, keeping its aspect ratio, before the "
            "model's own image resize. Provide one integer for a square or two "
            "for (width, height)."
        ),
    )

    @field_validator("resize_shape", mode="before")
    @classmethod
    def normalize_resize_shape_field(cls, value: object) -> tuple[int, int] | None:
        """Normalize one or two sizes to a ``(width, height)`` tuple."""
        return normalize_resize_shape(value)

    @model_validator(mode="after")
    def check_sampling(self):
        """Reject invalid controls before resolving or loading the model."""
        validate_sampling(self.temperature, self.top_p, self.top_k)
        return self


class GenerationRequest(VLMRequest):
    """
    Inherits from VLMRequest and adds additional fields for the generation request.
    """

    stream: bool = Field(
        False, description="Whether to stream the response chunk by chunk."
    )


class UsageStats(BaseModel):
    """OpenAI-compatible usage statistics for chat completions. Throughput and
    memory metrics live in `GenerationTimings` (sibling `timings` field on the
    response) to keep this object spec-clean."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_tokens_details: PromptTokensDetails = Field(
        default_factory=PromptTokensDetails
    )

    @classmethod
    def from_metrics(
        cls, metrics: "GenerationMetrics", prompt_tokens: int, completion_tokens: int
    ) -> "UsageStats":
        """Build usage counts, including cached prompt tokens, from metrics."""
        return cls(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=PromptTokensDetails(
                cached_tokens=metrics.cached_tokens
            ),
        )


class StreamOptions(BaseModel):
    """Streaming options accepted by chat completions."""

    include_usage: bool = False


class ChatRequest(GenerationRequest):
    """Chat completion request with messages and unsupported-feature checks."""

    tools: list[JSONObject] | None = None
    tool_choice: Literal["auto", "required", "none"] | None = None
    messages: list[ChatMessage]
    stream_options: StreamOptions | None = None
    _reject_unsupported = model_validator(mode="before")(_reject_unsupported_inputs)


class TopLogprob(BaseModel):
    """One alternative token at a log-probability position."""

    token: str
    logprob: float
    bytes: list[int] | None = None


class ChatLogprobContent(BaseModel):
    """Log probability of one generated token and its alternatives."""

    token: str
    logprob: float
    bytes: list[int] | None = None
    top_logprobs: list[TopLogprob] = []


class ChatLogprobs(BaseModel):
    """Log probabilities for a whole completion."""

    content: list[ChatLogprobContent] = []


class ChatChoice(BaseModel):
    """One non-streamed completion choice."""

    index: int = 0
    finish_reason: str = "stop"
    message: ChatMessage
    logprobs: ChatLogprobs | None = None


class ChatResponse(BaseModel):
    """Non-streamed ``chat.completion`` response."""

    id: str = ""
    object: str = "chat.completion"
    created: int = 0
    model: str = ""
    choices: list[ChatChoice] = []
    usage: UsageStats | None = None
    timings: GenerationTimings | None = None


class ChatStreamChoice(BaseModel):
    """One streamed choice delta."""

    index: int = 0
    finish_reason: str | None = None
    delta: ChatMessage
    logprobs: ChatLogprobs | None = None


class ChatStreamChunk(BaseModel):
    """One ``chat.completion.chunk`` stream event."""

    id: str = ""
    object: str = "chat.completion.chunk"
    created: int = 0
    model: str = ""
    choices: list[ChatStreamChoice] = []
    usage: UsageStats | None = None
    timings: GenerationTimings | StreamingTimings | None = None


# Models for Anthropic-compatible /v1/messages endpoint


class ModelInfo(BaseModel):
    """One entry in the model listing."""

    id: str
    object: str
    created: int
    loaded: bool = Field(
        default=False, description="Whether the model is loaded in this server process."
    )


class ModelsResponse(BaseModel):
    """Model listing response."""

    object: Literal["list"]
    data: list[ModelInfo]
