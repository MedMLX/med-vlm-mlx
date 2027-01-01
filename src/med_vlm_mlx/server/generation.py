"""Generation worker and request metrics for the HTTP server."""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from collections.abc import Callable
from contextlib import closing, nullcontext
from dataclasses import dataclass, field
from itertools import count
from queue import Empty as QueueEmpty
from queue import Queue
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING, ReadOnly, cast

import mlx.core as mx
import numpy as np
from fastapi import HTTPException
from typing_extensions import TypedDict

from med_vlm_mlx._stream_cleanup import clear_mlx_streams
from med_vlm_mlx.contracts import (
    ImageSource,
    JSONObject,
    JSONValue,
    ProcessedInputs,
    array_int_list,
)
from med_vlm_mlx.generate import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_PREFILL_STEP_SIZE,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    stream_generate,
)
from med_vlm_mlx.generate.common import GenerationResult
from med_vlm_mlx.generate.types import (
    GenerateTextKwargs,
    ProcessorLike,
    TokenizerLike,
    resolve_tokenizer,
)
from med_vlm_mlx.models.protocols import (
    GenerationConfigLike,
    GenerationModelLike,
    require_generation_model,
)
from med_vlm_mlx.sample_utils import (
    PositionedTargetSampler,
    clamp_temperature,
)
from med_vlm_mlx.server.runtime import runtime
from med_vlm_mlx.server.state_types import (
    GenerationEvent,
    MetricsEnvelope,
    MetricsSnapshot,
    RequestFailure,
    RequestLogState,
)
from med_vlm_mlx.tokenizer_utils import ServerTokenStreamer, make_streaming_detokenizer
from med_vlm_mlx.tool_calls import required_processor
from med_vlm_mlx.utils import (
    load,
    prepare_inputs,
    should_add_special_tokens,
)

if TYPE_CHECKING:
    from med_vlm_mlx.vision_cache import VisionFeatureCache

logger = logging.getLogger("med_vlm_mlx.server")

DEFAULT_LOG_PROGRESS_INTERVAL = 10
DEFAULT_ENABLE_THINKING = False
METRICS_HISTORY_LIMIT = 100
METRICS_RECENT_LIMIT = 32
_REQUEST_IDS = count()


def get_prefill_step_size():
    """Return the prefill chunk size configured by ``PREFILL_STEP_SIZE``."""
    return int(os.environ.get("PREFILL_STEP_SIZE", str(DEFAULT_PREFILL_STEP_SIZE)))


def get_server_max_tokens():
    """Return the default output limit configured by ``MLX_VLM_MAX_TOKENS``."""
    return int(os.environ.get("MLX_VLM_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)))


def get_token_queue_timeout():
    """Return the live token queue timeout in seconds, or ``None`` when disabled."""
    return runtime.config.token_queue_timeout


def get_log_progress_interval():
    """Number of decoded tokens between INFO progress messages (0 disables)."""
    raw = os.environ.get(
        "MLX_VLM_LOG_PROGRESS_INTERVAL", str(DEFAULT_LOG_PROGRESS_INTERVAL)
    )
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Invalid MLX_VLM_LOG_PROGRESS_INTERVAL=%r; falling back to %d.",
            raw,
            DEFAULT_LOG_PROGRESS_INTERVAL,
        )
        return DEFAULT_LOG_PROGRESS_INTERVAL


def get_server_enable_thinking():
    """Read the default thinking mode from ``MLX_VLM_ENABLE_THINKING``."""
    raw = os.environ.get("MLX_VLM_ENABLE_THINKING")
    if raw is None:
        return DEFAULT_ENABLE_THINKING
    return raw.lower() in ("1", "true", "yes", "on")


def get_server_thinking_budget():
    """Read the default thinking budget in tokens, if configured."""
    raw = os.environ.get("MLX_VLM_THINKING_BUDGET")
    return None if raw is None else int(raw)


def get_server_thinking_start_token():
    """Read the configured thinking start marker, if any."""
    return os.environ.get("MLX_VLM_THINKING_START_TOKEN")


def get_server_thinking_end_token():
    """Read the configured thinking end marker, if any."""
    return os.environ.get("MLX_VLM_THINKING_END_TOKEN")


def count_prompt_tokens(raw_inputs: ProcessedInputs) -> int:
    """Count elements in array input IDs, or entries in a list/string.

    Array padding and every batch row count toward the total; this helper does
    not inspect an attention mask. For a list it returns the outer length, not
    a recursive token count, and for a string it returns the character count.
    """
    input_ids = raw_inputs["input_ids"]
    if isinstance(input_ids, (mx.array, np.ndarray)):
        return int(input_ids.size)
    if isinstance(input_ids, (list, str)):
        return len(input_ids)
    raise TypeError(f"object of type '{type(input_ids).__name__}' has no len()")


def get_top_logprobs_k():
    """Max per-token top_logprobs honored by the server (0 = disabled).

    Set via TOP_LOGPROBS_K env var. OpenAI caps this at 20. When 0, requests
    with top_logprobs>0 still succeed but the top_logprobs list stays empty.
    """
    k = int(os.environ.get("TOP_LOGPROBS_K", 0))
    return max(0, min(k, 20))


def _token_window_rate(token_times: list[float], window: int) -> float | None:
    if len(token_times) < 2:
        return None
    subset = token_times[-window:]
    if len(subset) < 2:
        return None
    elapsed = subset[-1] - subset[0]
    if elapsed <= 0:
        return None
    return (len(subset) - 1) / elapsed


def _token_window_rate_first(token_times: list[float], window: int) -> float | None:
    if len(token_times) < 2:
        return None
    subset = token_times[:window]
    if len(subset) < 2:
        return None
    elapsed = subset[-1] - subset[0]
    if elapsed <= 0:
        return None
    return (len(subset) - 1) / elapsed


class ServerMetricsStore:
    """Keep process-local lifetime counters and a bounded recent-success history.

    Failed requests update the failure counters and last error but are not added
    to the recent-success deque. Snapshots copy the stored top-level mappings;
    reset starts a new accounting interval.
    """

    def __init__(self, history_limit: int = METRICS_HISTORY_LIMIT):
        """Create counters with a bounded recent-success history."""
        self.history_limit = history_limit
        self.reset()

    def reset(self):
        """Reset counters and history for a new accounting interval."""
        self.started_at = time.time()
        self._lock = Lock()
        self._latest: MetricsEnvelope | None = None
        self._recent: deque[MetricsEnvelope] = deque(maxlen=self.history_limit)
        self._requests_started = 0
        self._requests_completed = 0
        self._requests_failed = 0
        self._streaming_requests = 0
        self._in_flight = 0
        self._prompt_tokens_total = 0
        self._completion_tokens_total = 0
        self._generated_tokens_total = 0
        self._request_time_total_s = 0.0
        self._decode_time_total_s = 0.0
        self._last_request_at: float | None = None
        self._last_error: RequestFailure | None = None

    def begin_request(self, *, endpoint: str, model: str, stream: bool):
        """Count a request start and take an in-flight slot."""
        with self._lock:
            self._requests_started += 1
            self._in_flight += 1
            if stream:
                self._streaming_requests += 1
            in_flight = self._in_flight
        logger.info(
            "Request started: endpoint=%s model=%s stream=%s in_flight=%d",
            endpoint,
            model,
            stream,
            in_flight,
        )

    def record_success(self, envelope: MetricsEnvelope):
        """Record one completed request and its token and time totals."""
        payload: MetricsEnvelope = {**envelope}
        with self._lock:
            self._requests_completed += 1
            self._in_flight = max(0, self._in_flight - 1)
            self._latest = payload
            self._recent.append(payload)
            self._last_request_at = payload.get("timestamp_unix")
            self._prompt_tokens_total += int(payload.get("prompt_tokens") or 0)
            self._completion_tokens_total += int(payload.get("completion_tokens") or 0)
            self._generated_tokens_total += int(payload.get("generated_tokens") or 0)
            self._request_time_total_s += float(payload.get("request_elapsed_s") or 0.0)
            self._decode_time_total_s += float(payload.get("decode_elapsed_s") or 0.0)
            in_flight = self._in_flight
        logger.info(
            "Request completed: endpoint=%s model=%s stream=%s "
            "prompt_tokens=%d generated_tokens=%d elapsed=%.3fs "
            "prefill=%.1f tok/s decode=%.1f tok/s finish_reason=%s in_flight=%d",
            payload.get("endpoint"),
            payload.get("model"),
            payload.get("stream"),
            int(payload.get("prompt_tokens") or 0),
            int(payload.get("generated_tokens") or 0),
            float(payload.get("request_elapsed_s") or 0.0),
            float(payload.get("prefill_tok_s") or 0.0),
            float(payload.get("decode_tok_s") or 0.0),
            payload.get("finish_reason"),
            in_flight,
        )

    def record_failure(self, *, endpoint: str, model: str, stream: bool, error: str):
        """Record one failed request and keep it as the last error."""
        with self._lock:
            self._requests_failed += 1
            self._in_flight = max(0, self._in_flight - 1)
            self._last_request_at = time.time()
            self._last_error = {
                "timestamp_unix": self._last_request_at,
                "endpoint": endpoint,
                "model": model,
                "stream": bool(stream),
                "error": error,
            }
            in_flight = self._in_flight
        logger.warning(
            "Request failed: endpoint=%s model=%s stream=%s error=%s in_flight=%d",
            endpoint,
            model,
            stream,
            error,
            in_flight,
        )

    def snapshot(self) -> MetricsSnapshot:
        """Return copied latest and recent records plus aggregate counters."""
        with self._lock:
            latest: MetricsEnvelope | None = (
                {**self._latest} if self._latest is not None else None
            )
            recent: list[MetricsEnvelope] = [
                {**item} for item in list(self._recent)[-METRICS_RECENT_LIMIT:]
            ]
            requests_completed = self._requests_completed
            avg_request_time = (
                self._request_time_total_s / requests_completed
                if requests_completed > 0
                else 0.0
            )
            avg_request_tok_s = (
                self._completion_tokens_total / self._request_time_total_s
                if self._request_time_total_s > 0
                else 0.0
            )
            avg_decode_tok_s = (
                self._generated_tokens_total / self._decode_time_total_s
                if self._decode_time_total_s > 0
                else 0.0
            )
            last_error: RequestFailure | None = (
                {**self._last_error} if self._last_error is not None else None
            )
            last_request_at = self._last_request_at
            return {
                "latest": latest,
                "recent": recent,
                "summary": {
                    "uptime_s": max(0.0, time.time() - self.started_at),
                    "requests_started": self._requests_started,
                    "requests_completed": requests_completed,
                    "requests_failed": self._requests_failed,
                    "streaming_requests": self._streaming_requests,
                    "in_flight": self._in_flight,
                    "prompt_tokens_total": self._prompt_tokens_total,
                    "completion_tokens_total": self._completion_tokens_total,
                    "generated_tokens_total": self._generated_tokens_total,
                    "avg_request_time_s": avg_request_time,
                    "avg_request_tok_s": avg_request_tok_s,
                    "avg_decode_tok_s": avg_decode_tok_s,
                    "last_request_at": last_request_at,
                    "last_error": last_error,
                },
            }


def _prompt_eval_time_from_tps(
    prompt_tokens: int, prompt_tps: float | None
) -> float | None:
    if prompt_tokens <= 0 or prompt_tps is None or prompt_tps <= 0:
        return None
    return prompt_tokens / prompt_tps


def _decode_elapsed_from_metrics(
    token_times: list[float],
    generated_tokens: int,
    generation_tps: float | None,
) -> float | None:
    if len(token_times) >= 2:
        elapsed = token_times[-1] - token_times[0]
        if elapsed > 0:
            return elapsed
    if generated_tokens > 0 and generation_tps is not None and generation_tps > 0:
        return generated_tokens / generation_tps
    return None


def build_metrics_envelope(
    *,
    endpoint: str,
    model: str,
    stream: bool,
    prompt_tokens: int,
    completion_tokens: int,
    generated_tokens: int,
    request_elapsed_s: float,
    request_started_s: float,
    token_times: list[float] | None = None,
    prompt_tps: float | None = None,
    generation_tps: float | None = None,
    peak_memory_gb: float | None = None,
    finish_reason: str | None = None,
    image_count: int = 0,
    thinking_enabled: bool = False,
) -> MetricsEnvelope:
    """Assemble one request's metrics record.

    ``ttft_s`` is measured from ``request_started_s`` to the first token;
    ``reasoning_tokens`` is the part of ``generated_tokens`` outside
    ``completion_tokens``. Decode rates use measured token times and fall back
    to the reported generation rate.
    """
    token_times = token_times or []
    ttft_s = max(0.0, token_times[0] - request_started_s) if token_times else None
    decode_elapsed_s = _decode_elapsed_from_metrics(
        token_times, generated_tokens, generation_tps
    )
    decode_tok_s = None
    if generation_tps is not None and generation_tps > 0:
        decode_tok_s = generation_tps
    elif decode_elapsed_s is not None and decode_elapsed_s > 0 and generated_tokens > 0:
        decode_tok_s = generated_tokens / decode_elapsed_s
    prompt_eval_time_s = _prompt_eval_time_from_tps(prompt_tokens, prompt_tps)
    request_tok_s = (
        completion_tokens / request_elapsed_s if request_elapsed_s > 0 else 0.0
    )
    return {
        "timestamp_unix": time.time(),
        "endpoint": endpoint,
        "model": model,
        "stream": bool(stream),
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "generated_tokens": int(generated_tokens),
        "reasoning_tokens": max(0, int(generated_tokens) - int(completion_tokens)),
        "total_tokens": int(prompt_tokens) + int(completion_tokens),
        "prompt_eval_time_s": prompt_eval_time_s,
        "prefill_tok_s": prompt_tps,
        "ttft_s": ttft_s,
        "decode_elapsed_s": decode_elapsed_s,
        "request_elapsed_s": request_elapsed_s,
        "request_tok_s": request_tok_s,
        "decode_tok_s": decode_tok_s,
        "sliding_decode_tok_s_first_32": _token_window_rate_first(token_times, 32),
        "sliding_decode_tok_s_first_64": _token_window_rate_first(token_times, 64),
        "sliding_decode_tok_s_last_32": _token_window_rate(token_times, 32),
        "sliding_decode_tok_s_last_64": _token_window_rate(token_times, 64),
        "peak_memory_gb": peak_memory_gb,
        "finish_reason": finish_reason,
        "image_count": int(image_count),
        "thinking_enabled": bool(thinking_enabled),
    }


def load_model_resources(model_path: str):
    """
    Loads model, processor, and config based on paths.
    Handles potential loading errors.
    """
    try:
        logger.info("Loading model: %s", model_path)
        model, processor = load(model_path)
        model = require_generation_model(model)
        config = model.config
        # The registered MLX model and processor expose dynamic child attributes.
        # Prove their callable surfaces before narrowing this loader boundary.
        assert callable(getattr(model, "get_input_embeddings", None))
        assert callable(getattr(model, "language_model", None))
        assert isinstance(getattr(config, "model_type", None), str)
        if not isinstance(processor, ProcessorLike):
            processor = resolve_tokenizer(processor)
        logger.info("Model and processor loaded successfully.")
        return model, processor, config
    except (FileNotFoundError, ValueError, KeyError, OSError) as e:
        logger.exception("Error loading model %s: %s", model_path, e)
        raise HTTPException(status_code=400, detail="Failed to load model") from e


# =============================================================================
# ResponseGenerator - one GPU thread serving queued requests in order
# =============================================================================


class ServerTemplateKwargs(TypedDict, total=False, extra_items=ReadOnly[JSONValue]):
    """Chat-template options derived from a generation request."""

    tools: list[JSONValue]
    enable_thinking: bool
    reasoning: bool
    reasoning_effort: str
    reasoning_strength: str
    thinking_budget: int
    thinking_start_token: str
    thinking_end_token: str


@dataclass
class GenerationArguments:
    """Arguments for a generation request."""

    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int = 0
    seed: int | None = None
    logprobs: bool = False
    enable_thinking: bool = DEFAULT_ENABLE_THINKING
    reasoning: bool | None = None
    reasoning_effort: str | None = None
    thinking_budget: int | None = None
    thinking_start_token: str | None = None
    thinking_end_token: str | None = None
    tool_schema: JSONObject | None = None
    skip_special_tokens: bool = True
    # Per-request ``(width, height)`` bound applied while loading each image.
    resize_shape: tuple[int, int] | None = None

    def __post_init__(self):
        """Clamp the sampling temperature to the supported minimum."""
        self.temperature = clamp_temperature(self.temperature)

    def to_generate_kwargs(self) -> GenerateTextKwargs:
        """Convert to kwargs dict for generate()/stream_generate()."""
        kw: GenerateTextKwargs = {
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "enable_thinking": self.enable_thinking,
        }
        if self.seed is not None:
            kw["seed"] = self.seed
        if self.thinking_budget is not None:
            kw["thinking_budget"] = self.thinking_budget
        if self.thinking_start_token is not None:
            kw["thinking_start_token"] = self.thinking_start_token
        if self.thinking_end_token is not None:
            kw["thinking_end_token"] = self.thinking_end_token
        return kw

    def to_template_kwargs(self) -> ServerTemplateKwargs:
        """Convert to kwargs for apply_chat_template()."""
        kw: ServerTemplateKwargs = {"enable_thinking": self.enable_thinking}
        if self.reasoning is not None:
            kw["reasoning"] = self.reasoning
        if self.reasoning_effort is not None:
            kw["reasoning_effort"] = self.reasoning_effort
            # Alias for chat templates that read reasoning_strength instead.
            kw["reasoning_strength"] = self.reasoning_effort
        if self.thinking_budget is not None:
            kw["thinking_budget"] = self.thinking_budget
        if self.thinking_start_token is not None:
            kw["thinking_start_token"] = self.thinking_start_token
        if self.thinking_end_token is not None:
            kw["thinking_end_token"] = self.thinking_end_token
        return kw


@dataclass
class GenerationContext:
    """Context returned when a request is queued."""

    uid: int
    prompt_tokens: int


@dataclass
class QueuedGenerationRequest:
    """Preprocessed generation request waiting for the GPU worker."""

    rqueue: Queue[GenerationEvent]
    raw_inputs: ProcessedInputs
    prompt_tokens: int
    args: GenerationArguments
    uid: int = field(default_factory=lambda: next(_REQUEST_IDS))
    images: list[ImageSource] | None = None
    request_id: str | None = None
    queued_at: float = field(default_factory=time.perf_counter)
    cancelled: Event = field(default_factory=Event)


@dataclass
class GenerationMetrics:
    """Accumulate generation counts and timing while consuming output chunks.

    A chunk can carry an explicit token count or a cumulative generation count;
    zero-token chunks do not create timing samples. ``rate`` uses tokens after
    the first nonempty chunk divided by the time between the first and last
    nonempty chunks, and is unavailable with fewer than two timestamps.
    """

    token_times: list[float] = field(default_factory=list[float])
    peak_memory: float = 0.0
    cached_tokens: int = 0
    prompt_tps: float | None = None
    generation_tps: float | None = None
    last_chunk_at: float | None = None
    last_chunk_rate: float | None = None
    generated_tokens: int = 0
    first_chunk_tokens: int = 0

    def record_chunk(self, chunk: StreamingToken | GenerationResult) -> float | None:
        """Record one output chunk and return its instantaneous token rate."""
        now = getattr(chunk, "emitted_at", None) or time.perf_counter()
        token_count = getattr(chunk, "token_count", None)
        if token_count is None:
            generation_tokens = getattr(chunk, "generation_tokens", None)
            token_count = (
                max(0, int(generation_tokens) - self.generated_tokens)
                if generation_tokens is not None
                else 1
            )
        emitted_tokens = max(0, int(token_count or 0))
        self.last_chunk_rate = None
        if emitted_tokens > 0:
            if not self.token_times:
                self.first_chunk_tokens = emitted_tokens
            self.generated_tokens += emitted_tokens
            if self.last_chunk_at is not None and now > self.last_chunk_at:
                self.last_chunk_rate = emitted_tokens / (now - self.last_chunk_at)
            self.last_chunk_at = now
            self.token_times.append(now)
        self.record_result(chunk)
        return self.last_chunk_rate

    @property
    def rate(self) -> float | None:
        """Return tokens per second after the first chunk, or ``None``."""
        if len(self.token_times) < 2:
            return None
        elapsed = self.token_times[-1] - self.token_times[0]
        measured_tokens = self.generated_tokens - self.first_chunk_tokens
        return measured_tokens / elapsed if elapsed > 0 else None

    def record_result(self, result: StreamingToken | GenerationResult) -> None:
        """Keep the largest peak memory and cached-token count, latest rates."""
        self.peak_memory = max(
            self.peak_memory, float(getattr(result, "peak_memory", 0.0) or 0.0)
        )
        prompt_tps = getattr(result, "prompt_tps", None)
        if prompt_tps is not None:
            self.prompt_tps = prompt_tps
        generation_tps = getattr(result, "generation_tps", None)
        if generation_tps is not None:
            self.generation_tps = generation_tps
        cached_tokens = getattr(result, "cached_tokens", None)
        if cached_tokens is not None:
            self.cached_tokens = max(self.cached_tokens, int(cached_tokens))


@dataclass
class StreamingToken:
    """A single token response during streaming generation.

    Diffusion models stream block-by-block: one StreamingToken per denoised
    block, with ``token_count`` carrying the number of tokens in the block.
    """

    text: str
    token: int
    logprobs: float | None
    finish_reason: str | None
    peak_memory: float = 0.0
    prompt_tps: float | None = None
    generation_tps: float | None = None
    top_logprobs: list[tuple[int, float]] | None = None
    cached_tokens: int = 0
    token_count: int = 1
    emitted_at: float | None = None


class _TokenIterator:
    """Closeable iterator over queued tokens for one generation request.

    close() cancels unfinished requests and is safe while another thread is
    blocked in __next__ waiting for the next token. A queue timeout requests
    cancellation and raises RuntimeError. A finish-reason token marks the
    iterator ended, so closing it afterward does not request cancellation.
    """

    def __init__(
        self,
        rqueue: Queue[GenerationEvent],
        cancel_fn: Callable[[], None],
        queue_timeout: float | None,
    ):
        self._rqueue = rqueue
        self._cancel_fn = cancel_fn
        self._queue_timeout = queue_timeout
        self._ended = False
        self._closed = False
        self._lock = Lock()

    def __iter__(self):
        return self

    def __next__(self) -> StreamingToken:
        if self._ended:
            raise StopIteration
        try:
            item = self._rqueue.get(timeout=self._queue_timeout)
        except QueueEmpty as exc:
            # Consumer is stalled or upstream is wedged — treat as cancel.
            self.close()
            label = (
                "without a timeout"
                if self._queue_timeout is None
                else f"for {self._queue_timeout:g}s"
            )
            raise RuntimeError(
                "Timed out waiting "
                f"{label} for the next generated token. "
                "Increase MLX_VLM_TOKEN_QUEUE_TIMEOUT for long "
                "prefills, or reduce the prompt size."
            ) from exc
        if item is None:
            self._ended = True
            raise StopIteration
        if isinstance(item, Exception):
            self._ended = True
            raise item
        if not isinstance(item, StreamingToken):
            raise RuntimeError(
                "Generation queue emitted context after token streaming began"
            )
        if item.finish_reason:
            self._ended = True
        return item

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if not self._ended:
            self._cancel_fn()

    def __del__(self):
        # Mirror generator semantics: implicit close on GC.
        self.close()


class ResponseGenerator:
    """Serve concurrent requests one at a time from a single GPU thread.

    The thread owns the model and all GPU work. FastAPI handlers submit requests
    to a queue and read tokens back from per-request queues.
    """

    def __init__(
        self,
        model_path: str,
        vision_cache: VisionFeatureCache | None = None,
        top_logprobs_k: int = 0,
        prefill_step_size: int | None = None,
    ):
        """Configure the worker and start the daemon thread that loads the model.

        ``prefill_step_size=None`` defers to ``PREFILL_STEP_SIZE``. The request
        queue, readiness event and tokenizer lock are shared with the worker thread.
        """
        self.model_path = model_path
        self.model: GenerationModelLike | None = None
        self.processor: ProcessorLike | TokenizerLike | None = None
        self.config: GenerationConfigLike | None = None
        self.vision_cache = vision_cache
        self.top_logprobs_k = top_logprobs_k
        self.prefill_step_size = (
            get_prefill_step_size()
            if prefill_step_size is None
            else int(prefill_step_size)
        )
        self.tokenizer: TokenizerLike | None = None
        self.requests: Queue[QueuedGenerationRequest | None] = Queue()
        self._stop = False
        self._requests_lock = Lock()
        self._ready = Event()
        self._load_error: Exception | None = None
        self._tokenizer_lock = Lock()
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    def _effective_prefill_step_size(self) -> int:
        prefill_step_size = getattr(self, "prefill_step_size", None)
        return (
            get_prefill_step_size()
            if prefill_step_size is None
            else int(prefill_step_size)
        )

    def stop_and_join(self, timeout: float | None = None):
        """Stop admission and wait for the admitted requests to finish.

        A worker still draining after ``timeout`` seconds continues in the background.
        """
        with self._requests_lock:
            if not self._stop:
                self._stop = True
                self.requests.put(None)
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            logger.info(
                "Generation thread still draining in-flight requests; "
                "letting it finish in the background."
            )

    def wait_until_ready(self, timeout: float | None = None):
        """Block until the worker loads its model and raise any load error.

        Returns the model, processor and config, or raises ``RuntimeError`` if
        the wait times out or resources are missing.
        """
        if not self._ready.wait(timeout):
            raise RuntimeError("Timed out waiting for generation thread to load model.")
        if self._load_error is not None:
            raise self._load_error
        if self.model is None or self.processor is None or self.config is None:
            raise RuntimeError("Generation worker became ready without model resources")
        return self.model, self.processor, self.config

    def _initialize_model(self):
        model, processor, config = load_model_resources(self.model_path)

        if os.environ.get("MLX_VLM_DRAFT_MODEL") or os.environ.get(
            "MLX_VLM_DRAFT_KIND"
        ):
            raise ValueError(
                "External speculative drafters are outside the medical runtime"
            )

        self.model = model
        self.processor = processor
        self.config = config
        self.tokenizer = resolve_tokenizer(processor)

    def generate(
        self,
        prompt: str,
        images: list[ImageSource] | None = None,
        args: GenerationArguments | None = None,
        *,
        cancelled: Event | None = None,
    ) -> tuple[GenerationContext, _TokenIterator]:
        """Prepare and enqueue a request, then wait for its worker context.

        The returned iterator can cancel an unfinished request when closed. The
        token queue timeout applies after the context is returned; the initial
        wait for that context has no timeout in this method. Admission after
        shutdown starts raises RuntimeError instead of queuing behind the stop marker.
        """
        self.wait_until_ready()
        args = args or GenerationArguments(max_tokens=get_server_max_tokens())
        rqueue: Queue[GenerationEvent] = Queue()
        request_started_at = time.perf_counter()

        # Preprocessing runs on the caller side, serialized because request
        # threads share the mutable fast-tokenizer backend.
        tokenizer_lock = getattr(self, "_tokenizer_lock", None)
        with tokenizer_lock if tokenizer_lock is not None else nullcontext():
            raw_inputs = self.cpu_preprocess(prompt, images, args.resize_shape)
        prompt_tokens = count_prompt_tokens(raw_inputs)

        request_id = f"{id(rqueue):x}"
        queued_request = QueuedGenerationRequest(
            rqueue=rqueue,
            raw_inputs=raw_inputs,
            prompt_tokens=prompt_tokens,
            args=args,
            images=images,
            request_id=request_id,
            queued_at=request_started_at,
            cancelled=cancelled if cancelled is not None else Event(),
        )
        self._enqueue_request(queued_request)
        logger.info(
            "Generation queued: request=%s prompt_tokens=%d max_tokens=%d " "images=%d",
            request_id,
            prompt_tokens,
            args.max_tokens,
            len(images or []),
        )
        # Block until the GPU thread sends back the context
        ctx = rqueue.get()
        if isinstance(ctx, Exception):
            raise ctx
        # The worker sends exactly one context before streaming any tokens.
        assert isinstance(ctx, GenerationContext)

        return ctx, _TokenIterator(
            rqueue, queued_request.cancelled.set, get_token_queue_timeout()
        )

    def _enqueue_request(self, request: QueuedGenerationRequest) -> None:
        """Order request admission atomically with the shutdown sentinel."""
        with self._requests_lock:
            if self._stop:
                raise RuntimeError("Generation worker is shutting down")
            self.requests.put(request)

    def cpu_preprocess(
        self,
        prompt: str,
        images: list[ImageSource] | None = None,
        resize_shape: tuple[int, int] | None = None,
    ) -> ProcessedInputs:
        """CPU-only: tokenize text, load images and fit them to ``resize_shape``.

        ``resize_shape`` is a ``(width, height)`` bound applied before the image
        processor's own resize. Thread-safe.
        """
        assert self.model is not None
        assert self.processor is not None
        add_special_tokens = should_add_special_tokens(self.model.config.model_type, self.processor)
        image_token_index = getattr(self.model.config, "image_token_index", None)
        return prepare_inputs(
            self.processor,
            images=images,
            prompts=prompt,
            image_token_index=image_token_index,
            resize_shape=resize_shape,
            add_special_tokens=add_special_tokens,
        )

    # -- internals --

    @staticmethod
    def _request_log_id(request: QueuedGenerationRequest) -> str:
        if request.request_id is None:
            request.request_id = f"{id(request.rqueue):x}"
        return request.request_id

    def _log_prefill_started(
        self, request: QueuedGenerationRequest
    ) -> RequestLogState:
        request_id = self._request_log_id(request)
        logger.info(
            "Prefill started: request=%s prompt_tokens=%d images=%d",
            request_id,
            request.prompt_tokens,
            len(request.images or []),
        )
        return {
            "request_id": request_id,
            "queued_at": request.queued_at,
            "generated_tokens": 0,
            "decode_started_at": None,
            "last_token_at": None,
        }

    @staticmethod
    def _log_prefill_completed(info: RequestLogState, chunk: GenerationResult) -> None:
        logger.info(
            "Prefill completed: request=%s prompt_tokens=%d cached_tokens=%d "
            "elapsed=%.3fs rate=%.1f tok/s",
            info.get("request_id"),
            chunk.prompt_tokens,
            chunk.cached_tokens,
            chunk.prompt_tokens / chunk.prompt_tps if chunk.prompt_tps > 0 else 0.0,
            chunk.prompt_tps,
        )

    @staticmethod
    def _log_decode_progress(
        uid: int,
        info: RequestLogState,
        *,
        token: int,
        text: str,
        finish_reason: str | None,
        token_count: int = 1,
    ) -> float:
        now = time.perf_counter()
        previous_tokens = int(info.get("generated_tokens", 0) or 0)
        emitted_tokens = max(0, int(token_count or 0))
        generated_tokens = previous_tokens + emitted_tokens
        info["generated_tokens"] = generated_tokens
        request_id = info.get("request_id", uid)

        previous_token_at = info.get("last_token_at")
        token_rate = None
        if emitted_tokens > 0:
            if previous_token_at is not None and now > previous_token_at:
                token_rate = emitted_tokens / (now - previous_token_at)
            info["last_token_at"] = now
        progress_rate_text = "n/a" if token_rate is None else f"{token_rate:.1f} tok/s"

        decode_started_at = info.get("decode_started_at")
        if decode_started_at is None:
            decode_started_at = now
            info["decode_started_at"] = now
            queued_at = float(info.get("queued_at", now) or now)
            logger.info(
                "Decode started: request=%s time_to_first_token=%.3fs",
                request_id,
                max(0.0, now - queued_at),
            )

        elapsed = max(0.0, now - decode_started_at)
        first_chunk_tokens = int(info.get("decode_first_chunk_tokens", 0) or 0)
        if first_chunk_tokens == 0:
            first_chunk_tokens = emitted_tokens
            info["decode_first_chunk_tokens"] = emitted_tokens
        measured_tokens = max(0, generated_tokens - first_chunk_tokens)
        rate = measured_tokens / elapsed if elapsed > 0 else 0.0
        interval = get_log_progress_interval()
        crossed_interval = interval > 0 and (
            generated_tokens // interval > previous_tokens // interval
        )
        debug_enabled = logger.isEnabledFor(logging.DEBUG)
        if debug_enabled:
            logger.debug(
                "Decode progress: request=%s generated_tokens=%d elapsed=%.3fs "
                "rate=%s token_number=%d token_id=%s text=%r",
                request_id,
                generated_tokens,
                elapsed,
                progress_rate_text,
                generated_tokens,
                token,
                text,
            )

        if finish_reason is not None:
            logger.info(
                "Decode completed: request=%s generated_tokens=%d elapsed=%.3fs "
                "rate=%.1f tok/s finish_reason=%s",
                request_id,
                generated_tokens,
                elapsed,
                rate,
                finish_reason,
            )
        elif crossed_interval and not debug_enabled:
            logger.info(
                "Decode progress: request=%s generated_tokens=%d elapsed=%.3fs "
                "rate=%s",
                request_id,
                generated_tokens,
                elapsed,
                progress_rate_text,
            )
        return now

    def _make_sampler(
        self, args: GenerationArguments
    ) -> Callable[[mx.array], mx.array] | None:
        if args.temperature == 0:
            return None
        return PositionedTargetSampler(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=DEFAULT_SEED if args.seed is None else args.seed,
        )

    def _run(self):
        try:
            self._run_impl()
        finally:
            clear_mlx_streams()

    def _run_impl(self):
        """Load the model, then serve queued requests in order until shutdown.

        ``stop_and_join`` queues the ``None`` sentinel behind every admitted
        request, so those requests finish before the thread exits.
        """
        try:
            self._initialize_model()
        except Exception as e:
            self._load_error = e
            self._ready.set()
            logger.exception("Error loading model in generation thread: %s", e)
            return

        self._ready.set()
        while (request := self.requests.get()) is not None:
            self._serve(request)

    def _serve(self, request: QueuedGenerationRequest) -> None:
        """Generate one request, ending its queue with ``None`` however it ends."""
        model, processor = self.model, self.processor
        assert model is not None
        assert processor is not None
        uid = request.uid
        try:
            if request.cancelled.is_set():
                request.rqueue.put(GenerationContext(uid, request.prompt_tokens))
                return
            args = request.args
            info = self._log_prefill_started(request)
            opts = args.to_generate_kwargs()
            opts.update(cast(GenerateTextKwargs, cast(object, request.raw_inputs)))
            opts.pop("attention_mask", None)
            opts["mask"] = cast(mx.array, request.raw_inputs.get("attention_mask"))
            opts["skip_special_tokens"] = args.skip_special_tokens
            opts["prefill_step_size"] = self._effective_prefill_step_size()
            opts["vision_cache"] = self.vision_cache
            if args.tool_schema is not None:
                opts["logits_processors"] = [
                    required_processor(self.tokenizer, args.tool_schema)
                ]
            # MedGemma 1/1.5 streams one delta per token, keeps special tokens,
            # and draws from a position-keyed stream that defaults to DEFAULT_SEED.
            streamer = None
            if model.config.model_type == "gemma3":
                streamer = ServerTokenStreamer(
                    self.tokenizer, make_streaming_detokenizer(processor)
                )
                opts["skip_special_tokens"] = False
                if (sampler := self._make_sampler(args)) is not None:
                    opts["sampler"] = sampler
            request.rqueue.put(GenerationContext(uid, request.prompt_tokens))
            previous = 0
            with closing(stream_generate(model, processor, "", **opts)) as chunks:
                for chunk in chunks:
                    if request.cancelled.is_set():
                        logger.info(
                            "Generation cancelled: request=%s generated_tokens=%d",
                            info.get("request_id", uid),
                            previous,
                        )
                        break
                    if previous == 0:
                        self._log_prefill_completed(info, chunk)
                    # A chunk without a token reports an empty generation.
                    token_count = (
                        0 if chunk.token is None else chunk.generation_tokens - previous
                    )
                    previous = chunk.generation_tokens
                    token = chunk.token if chunk.token is not None else 0
                    finish_reason = chunk.finish_reason
                    text = chunk.text
                    if streamer is not None and chunk.token is not None:
                        # The token that exhausts the budget carries the reason.
                        if chunk.generation_tokens == args.max_tokens:
                            finish_reason = finish_reason or "length"
                        text = streamer.advance(token, finish_reason)
                    score = None
                    top = None
                    # The chunk that ends a MedGemma 2 answer repeats the last token.
                    if (
                        args.logprobs
                        and chunk.logprobs is not None
                        and token_count > 0
                    ):
                        scores = mx.array(chunk.logprobs).flatten()
                        score = float(scores[token])
                        # Each model keeps its established order for tied alternatives.
                        order = (
                            mx.argsort(scores)[::-1]
                            if streamer is not None
                            else mx.argsort(-scores)
                        )
                        indices = array_int_list(order[: self.top_logprobs_k])
                        top = [(i, float(scores[i])) for i in indices]
                    emitted_at = self._log_decode_progress(
                        uid,
                        info,
                        token=token,
                        text=text,
                        finish_reason=finish_reason,
                        token_count=token_count,
                    )
                    request.rqueue.put(
                        StreamingToken(
                            text,
                            token,
                            score,
                            finish_reason,
                            peak_memory=chunk.peak_memory,
                            prompt_tps=chunk.prompt_tps,
                            generation_tps=chunk.generation_tps,
                            top_logprobs=top,
                            cached_tokens=chunk.cached_tokens,
                            token_count=token_count,
                            emitted_at=emitted_at,
                        )
                    )
                    if finish_reason is not None:
                        break
        except Exception as exc:
            logger.exception("Error in generation request: %s", exc)
            request.rqueue.put(exc)
        finally:
            request.rqueue.put(None)
