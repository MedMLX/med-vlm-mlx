import json
from threading import Lock
from typing import TYPE_CHECKING, Protocol, cast
from weakref import WeakKeyDictionary

import mlx.core as mx
import numpy as np

from med_vlm_mlx.contracts import JSONObject, array_int_list

if TYPE_CHECKING:
    from llguidance import LLMatcher, LLTokenizer
    from transformers import PreTrainedTokenizerFast

_LLGUIDANCE_MASK_KERNEL = mx.fast.metal_kernel(
    name="med_vlm_mlx_llguidance_mask",
    input_names=["logits", "mask"],
    output_names=["out"],
    source="""
        uint batch = thread_position_in_grid.y;
        uint token = thread_position_in_grid.x;
        uint word = token >> 5;
        uint bit = token & 31;
        bool allowed = word < mask_shape[1] &&
            ((as_type<uint>(mask[batch * mask_shape[1] + word]) >> bit) & 1u);
        uint offset = batch * logits_shape[1] + token;
        out[offset] = allowed ? logits[offset] : -metal::numeric_limits<T>::infinity();
    """,
)


class _MaskKernel(Protocol):
    def __call__(
        self,
        *,
        inputs: list[mx.array],
        template: list[tuple[str, mx.Dtype]],
        grid: tuple[int, int, int],
        threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, ...]],
        output_dtypes: list[mx.Dtype],
    ) -> list[mx.array]: ...


def _apply_llguidance_mask(logits: mx.array, mask: mx.array) -> mx.array:
    if logits.ndim == 1:
        logits = logits[None, :]
    if mask.ndim == 1:
        mask = mask[None, :]
    outputs = cast(_MaskKernel, _LLGUIDANCE_MASK_KERNEL)(
        inputs=[logits, mask],
        template=[("T", logits.dtype)],
        grid=(logits.shape[1], logits.shape[0], 1),
        threadgroup=(256, 1, 1),
        output_shapes=[logits.shape],
        output_dtypes=[logits.dtype],
    )
    return outputs[0]


class LLGuidanceLogitsProcessor:
    """MLX logits processor backed by llguidance.

    Accepts a single sequence or a batch. Expected shapes are input_ids as
    (seq_len,) or (batch, seq_len), and logits as (vocab,), (1, vocab), or
    (batch, vocab).
    """

    def __init__(self, grammar: str, llg_tokenizer: "LLTokenizer") -> None:
        self.grammar = grammar
        self.llg_tokenizer = llg_tokenizer
        self.is_first_token = True
        self.ll_matchers: list[LLMatcher] | None = None
        self.bitmask: np.ndarray[tuple[int, ...], np.dtype[np.int32]] | None = None
        self.bitmask_mx: mx.array | None = None

    def clone(self) -> "LLGuidanceLogitsProcessor":
        return LLGuidanceLogitsProcessor(self.grammar, self.llg_tokenizer)

    def reset(self) -> None:
        self.is_first_token = True
        self.ll_matchers = None
        self.bitmask = None
        self.bitmask_mx = None

    def _setup(self, batch_size: int) -> None:
        from llguidance import LLMatcher

        self.ll_matchers = [
            LLMatcher(self.llg_tokenizer, self.grammar) for _ in range(batch_size)
        ]
        # Fill into CPU scratch and materialize an immutable MLX copy per step
        # so pipelined async_eval never races CPU bitmask writes against GPU reads.
        words = (self.llg_tokenizer.vocab_size + 31) // 32
        self.bitmask = np.full((batch_size, words), -1, dtype=np.int32)

    def _consume_tokens(self, last_tokens: list[int]) -> None:
        assert self.ll_matchers is not None
        for i, last_token in enumerate(last_tokens):
            self.ll_matchers[i].consume_token(last_token)
            error = self.ll_matchers[i].get_error()
            if error:
                raise ValueError(f"LLGuidance matcher error: {error}")

    def _fill_next_token_mask(self) -> mx.array:
        import llguidance.numpy

        assert self.ll_matchers is not None and self.bitmask is not None
        self.bitmask.fill(-1)
        for i, matcher in enumerate(self.ll_matchers):
            llguidance.numpy.fill_next_token_bitmask(matcher, self.bitmask, i)
        self.bitmask_mx = mx.array(self.bitmask, dtype=mx.int32)
        return self.bitmask_mx

    def _apply_bitmask(self, logits: mx.array) -> mx.array:
        return _apply_llguidance_mask(logits, self._fill_next_token_mask())

    def prepare_next_token_mask(self, last_token: int) -> mx.array:
        """Advance one matcher and return its packed MLX token mask."""
        if self.is_first_token:
            self._setup(1)
            self.is_first_token = False
        else:
            self._consume_tokens([last_token])
        return self._fill_next_token_mask()

    def process_last_token(self, last_token: int, logits: mx.array) -> mx.array:
        if logits.ndim == 1:
            return self.process_last_token(last_token, mx.expand_dims(logits, 0))[0]

        if self.is_first_token:
            self._setup(logits.shape[0])
            self.is_first_token = False
        else:
            self._consume_tokens([last_token])

        return self._apply_bitmask(logits)

    def __call__(self, input_ids: mx.array, logits: mx.array) -> mx.array:
        if input_ids.ndim == 1 and logits.ndim == 2 and logits.shape[0] == 1:
            input_ids = mx.expand_dims(input_ids, 0)
        elif logits.ndim == 1:
            return self(mx.expand_dims(input_ids, 0), mx.expand_dims(logits, 0))[0]

        batch_size = input_ids.shape[0]
        if self.is_first_token:
            self._setup(batch_size)
            self.is_first_token = False
        else:
            self._consume_tokens(array_int_list(input_ids[:, -1]))

        return self._apply_bitmask(logits)


def _serialize_schema(schema: str | JSONObject) -> str:
    if isinstance(schema, str):
        return schema
    return json.dumps(schema, allow_nan=False)


# Building an llguidance tokenizer walks the entire vocab (~1.5s for a 150k
# token model), so we keep the result around for the lifetime of the process.
_llg_tokenizer_cache: WeakKeyDictionary[object, "LLTokenizer"] = (
    WeakKeyDictionary()
)
_llg_tokenizer_lock = Lock()


def build_json_schema_logits_processor(
    tokenizer: object, schema: str | JSONObject
) -> LLGuidanceLogitsProcessor:
    try:
        import llguidance as llg
        import llguidance.hf
    except ImportError as exc:
        raise ImportError(
            "llguidance is required for structured response_format generation. "
            "Install med-vlm-mlx with llguidance available."
        ) from exc

    with _llg_tokenizer_lock:
        llg_tokenizer = _llg_tokenizer_cache.get(tokenizer)
        if llg_tokenizer is None:
            llg_tokenizer = llguidance.hf.from_tokenizer(
                cast("PreTrainedTokenizerFast", tokenizer)
            )
            _llg_tokenizer_cache[tokenizer] = llg_tokenizer

    schema_text = _serialize_schema(schema)
    if hasattr(llg, "JsonCompiler"):
        grammar = llg.JsonCompiler(
            separators=(", ", ": "),
            whitespace_pattern="",
        ).compile(schema_text)
    else:
        grammar = llg.grammar_from("json_schema", schema_text)
    return LLGuidanceLogitsProcessor(grammar, llg_tokenizer)
