"""Runtime, Gemma 4 caching, structured decoding, and server lifecycle contracts."""

from __future__ import annotations

import asyncio
import importlib
import json
import threading
import time
import weakref
from collections.abc import Generator, Iterator, Sequence
from itertools import product
from pathlib import Path
from threading import Event
from typing import NoReturn, Protocol, cast

import mlx.core as mx
import pytest
from _medgemma_gemma4.config import ModelConfig, TextConfig, VisionConfig
from _medgemma_gemma4.gemma4 import Model as Gemma4Model
from _medgemma_gemma4.structured import build_json_schema_logits_processor
from _medgemma_gemma4.tool_parser import parse_tool_call
from fastapi import Request
from fastapi.testclient import TestClient
from starlette.types import Message
from transformers import PreTrainedTokenizerFast

import med_vlm_mlx.server.generation as server_generation
import med_vlm_mlx.server.openai as server_openai
from med_vlm_mlx.contracts import (
    CacheComponent,
    JSONObject,
    ModelArgument,
    array_int_list,
    evaluate,
    is_cache_entry_list,
)
from med_vlm_mlx.generate.ar import generate_step
from med_vlm_mlx.generate.common import GenerationResult
from med_vlm_mlx.generate.types import ProcessorLike, TokenEncoder, TokenizerLike
from med_vlm_mlx.models.base import InputEmbeddingsFeatures, LanguageModelOutput
from med_vlm_mlx.models.protocols import (
    GenerationConfigLike,
    GenerationModelLike,
    require_generation_model,
)
from med_vlm_mlx.server.app import app, get_cached_model, unload_model_sync
from med_vlm_mlx.server.generation import (
    GenerationArguments,
    GenerationContext,
    ResponseGenerator,
    StreamingToken,
)
from med_vlm_mlx.server.runtime import metrics_store, runtime
from med_vlm_mlx.tokenizer_utils import NaiveStreamingDetokenizer
from med_vlm_mlx.utils import StoppingCriteria, ThinkingBudgetCriteria
from med_vlm_mlx.vision_cache import VisionFeatureCache

_SERVER_APP_MOD = importlib.import_module("med_vlm_mlx.server.app")


def _tiny_gemma4_model() -> Gemma4Model:
    return Gemma4Model(
        ModelConfig(
            hidden_size=16,
            vocab_size=32,
            image_token_id=30,
            boi_token_id=28,
            eoi_token_id=29,
            pad_token_id=0,
            vision_soft_tokens_per_image=4,
            text_config=TextConfig(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                global_head_dim=8,
                num_kv_shared_layers=0,
                vocab_size=32,
                vocab_size_per_layer_input=32,
                hidden_size_per_layer_input=4,
                sliding_window=4,
                sliding_window_pattern=2,
                layer_types=["sliding_attention", "full_attention"],
                rope_parameters={
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                    "full_attention": {"rope_type": "default", "rope_theta": 10000.0},
                },
            ),
            vision_config=VisionConfig(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                global_head_dim=8,
                patch_size=2,
                pooling_kernel_size=1,
                default_output_length=4,
                position_embedding_size=16,
                rope_parameters={"rope_theta": 10000.0},
            ),
        )
    )


def test_gemma4_image_visibility_across_the_sliding_window(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _tiny_gemma4_model().language_model
    model.config.use_bidirectional_attention = "vision"
    ids = mx.array([[2, 3, 4, 5, 6, 7, 8, 9]])
    types = mx.array([[0, 1, 1, 1, 1, 1, 0, 1]])
    actual = model(ids, mm_token_type_ids=types).logits
    # Transformers allows future keys of the same image only in local layers.
    q = mx.arange(ids.shape[1])[:, None]
    k = q.T
    same_image = (q >= 1) & (q <= 5) & (k >= 1) & (k <= 5)
    sliding = (k > q - 4) & ((k <= q) | same_image)

    def reference_masks(*_args: object) -> list[mx.array]:
        return [sliding[None, None], (k <= q)[None, None]]

    monkeypatch.setattr(model.model, "_make_masks", reference_masks)
    expected = model(ids).logits
    assert mx.allclose(actual, expected, atol=1e-5).item()


def test_gemma4_reused_prefix_keeps_suffix_embeddings_aligned() -> None:
    model = _tiny_gemma4_model()
    ids = mx.array([[1, 3, 2, 5, 6, 7, 8, 9, 10]])
    logits = model.language_model(ids).logits[0, -1]
    expected = logits - mx.logsumexp(logits)
    cache = model.make_cache()
    model.language_model(ids[:, :3], cache=cache)
    assert is_cache_entry_list(cache)
    _, actual = next(generate_step(
        ids[:, 3:], require_generation_model(model), None, None,
        prompt_cache=cache, prefill_step_size=2, max_tokens=1,
    ))
    assert actual is not None and mx.allclose(actual, expected, atol=1e-5).item()


def test_vision_feature_cache_key_lookup_and_gemma4_invalidation() -> None:
    """Gemma 4 vision cache separates images, invalidates cleanly, and accepts sequences."""
    model = _tiny_gemma4_model()
    cache = VisionFeatureCache()

    px = mx.ones((1, 3, 4, 4), dtype=mx.float32)
    direct_key = cache.cache_key(px, namespace="direct")
    assert cache.get_key(direct_key) is None
    probe = mx.zeros((1, 1))
    cache.put_key(direct_key, probe)
    assert cache.get_key(direct_key) is probe
    assert cache.get(px, namespace="direct") is probe

    ids = mx.array([[1, 28, 30, 30, 30, 30, 29, 2]], dtype=mx.int32)
    emb_a1 = model.get_input_embeddings(ids, px, vision_cache=cache)
    emb_a2 = model.get_input_embeddings(ids, px, vision_cache=cache)
    assert len(cache) == 2
    assert mx.allclose(emb_a1.inputs_embeds, emb_a2.inputs_embeds).item()

    other = mx.zeros_like(px)
    emb_b = model.get_input_embeddings(ids, other, vision_cache=cache)
    assert len(cache) == 3

    model.invalidate_vision_cache()
    model.get_input_embeddings(ids, px, vision_cache=cache)
    assert len(cache) == 4
    model.update(model.parameters())
    model.get_input_embeddings(ids, px, vision_cache=cache)
    assert len(cache) == 5

    encoded = model.encode_image(other)
    from_sequence = model.get_input_embeddings(ids, cached_image_features=[encoded])
    assert mx.allclose(from_sequence.inputs_embeds, emb_b.inputs_embeds).item()


class _NoOpCache(Protocol):
    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]: ...


class _StepLanguageModel:
    def __init__(self, vocab_size: int = 8) -> None:
        self.vocab_size = vocab_size
        self.step = 0

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[CacheComponent] | None = None,
        inputs_embeds: mx.array | None = None,
        mask: mx.array | None = None,
        logits_to_keep: int | None = None,
    ) -> LanguageModelOutput:
        del inputs_embeds, mask, logits_to_keep
        next_tok = (self.step % 5) + 1
        self.step += 1
        logits = mx.full((1, inputs.shape[1], self.vocab_size), -100.0)
        logits[:, -1, next_tok] = 10.0
        if cache is not None:
            for layer_cache in cache:
                if hasattr(layer_cache, "update_and_fetch"):
                    cast(_NoOpCache, layer_cache).update_and_fetch(
                        mx.zeros((1, 1, 1, 1)), mx.zeros((1, 1, 1, 1))
                    )
        return LanguageModelOutput(logits=logits)

    def make_cache(self) -> list[CacheComponent]:
        return []


class _FakeArConfig:
    model_type = "gemma3"
    eos_token_id: list[int] | None = None


class _FakeArModel:
    def __init__(self) -> None:
        self.config = cast(GenerationConfigLike, _FakeArConfig())
        self.language_model = _StepLanguageModel()

    def __call__(
        self,
        inputs: mx.array,
        pixel_values: mx.array | None = None,
        mask: mx.array | None = None,
        **kwargs: ModelArgument,
    ) -> LanguageModelOutput:
        del pixel_values
        raw_cache = kwargs.get("cache")
        cache = (
            cast(Sequence[CacheComponent], raw_cache)
            if isinstance(raw_cache, Sequence)
            else None
        )
        raw_embeds = kwargs.get("inputs_embeds")
        inputs_embeds = raw_embeds if isinstance(raw_embeds, mx.array) else None
        return self.language_model(
            inputs, cache=cache, inputs_embeds=inputs_embeds, mask=mask
        )

    def get_input_embeddings(
        self,
        input_ids: mx.array,
        pixel_values: mx.array | None = None,
        mask: mx.array | None = None,
        **kwargs: ModelArgument,
    ) -> InputEmbeddingsFeatures:
        del pixel_values, mask, kwargs
        return InputEmbeddingsFeatures(inputs_embeds=mx.zeros((1, input_ids.shape[1], 1)))

    def make_cache(self) -> list[CacheComponent]:
        return []


def test_generate_step_logits_processor_sees_token_history() -> None:
    """Each call receives the prompt followed by every token decoded so far."""
    model = cast(GenerationModelLike, _FakeArModel())
    observed: list[list[int]] = []

    def record(tokens: mx.array, logits: mx.array) -> mx.array:
        observed.append(array_int_list(tokens))
        return logits

    outputs = [
        token
        for token, _ in generate_step(
            mx.array([[0]], dtype=mx.int32),
            model,
            None,
            None,
            max_tokens=4,
            temperature=0.0,
            logits_processors=[record],
        )
    ]
    assert outputs == [1, 2, 3, 4]
    # One lookahead step runs before generation stops at max_tokens.
    assert observed == [list(range(length)) for length in range(1, 6)]


def test_gemma4_chunked_prefill_matches_one_forward_pass() -> None:
    """Gemma 4 prefills a long prompt in chunks, with session inputs, to the full logits."""
    mx.random.seed(0)
    model = _tiny_gemma4_model()
    ids = mx.array([[2, 5, 7, 11, 13, 17, 19, 23, 3]], dtype=mx.int32)
    logits = model(ids).logits[0, -1]
    expected = logits - mx.logsumexp(logits)
    # A step of 3 splits the nine-token prompt into chunks of 3, 3 and 2,
    # crossing the four-token sliding window before the final token.
    token, logprobs = next(
        generate_step(
            ids,
            require_generation_model(model),
            None,
            None,
            max_tokens=1,
            temperature=0.0,
            prefill_step_size=3,
            # Sessions and the server pass their caches with every request.
            vision_cache=VisionFeatureCache(),
        )
    )
    assert isinstance(logprobs, mx.array)
    assert [token] == array_int_list(mx.argmax(expected, keepdims=True))
    assert mx.allclose(logprobs, expected, atol=1e-5).item()


def _make_fast_tokenizer(tmp_path: Path) -> PreTrainedTokenizerFast:
    tok_json = {
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<unk>": 0,
                "{": 1,
                "}": 2,
                '"a"': 3,
                ":": 4,
                "1": 5,
                "2": 6,
                ",": 7,
                " ": 8,
            },
            "unk_token": "<unk>",
        },
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        },
    }
    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text(json.dumps(tok_json))
    return PreTrainedTokenizerFast(
        tokenizer_file=str(tok_file), unk_token="<unk>", eos_token="}"
    )


def test_llguidance_mask_steps_do_not_alias_and_reject_nonfinite(
    tmp_path: Path,
) -> None:
    """Stepping LLGuidanceLogitsProcessor preserves prior mask arrays and rejects NaN schemas."""
    fast = _make_fast_tokenizer(tmp_path)

    with pytest.raises(ValueError, match="Out of range float"):
        build_json_schema_logits_processor(
            fast, {"type": "object", "default": float("nan")}
        )

    proc = build_json_schema_logits_processor(
        fast,
        {
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
            "additionalProperties": False,
        },
    )
    logits = mx.zeros((1, 9), dtype=mx.float32)
    mask0 = proc(mx.array([0]), logits)
    evaluate(mask0)
    mask0_snapshot = mask0.tolist()

    # After emitting '{' (token 1), another '{' must be masked out without mutating mask0.
    mask1 = proc(mx.array([0, 1]), logits)
    evaluate(mask0, mask1)
    assert mask0.tolist() == mask0_snapshot
    assert float(cast(float, mask1[0, 1].item())) == float("-inf")

    def reject_nonfinite(token: str) -> NoReturn:
        raise ValueError(token)

    parsed_call = parse_tool_call("<|tool_call>call:fn{x:NaN,y:Infinity}<tool_call|>")
    loaded_args = json.loads(parsed_call["arguments"], parse_constant=reject_nonfinite)
    assert loaded_args == {"x": "NaN", "y": "Infinity"}


def test_http_server_rejects_model_dir_and_invalid_settings_json() -> None:
    """HTTP endpoints reject client model_dir queries and malformed JSON settings patches."""
    with TestClient(app, base_url="http://localhost") as client:
        for path in ("/models?model_dir=/tmp", "/v1/models?model_dir=/tmp"):
            resp = client.get(path)
            assert resp.status_code == 400
            assert "disabled" in resp.json()["detail"]

        bad_patch = client.patch(
            "/v1/settings",
            content="{malformed",
            headers={"content-type": "application/json"},
        )
        assert bad_patch.status_code == 400


class _FakeHttpConfig:
    def __init__(self, model_type: str = "gemma4") -> None:
        self.model_type = model_type
        self.eos_token_id: list[int] | None = [2]


class _FakeHttpModel:
    def __init__(self, model_type: str = "gemma4") -> None:
        self.config = cast(GenerationConfigLike, _FakeHttpConfig(model_type=model_type))


class _FakeHttpTokenizer:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {
            "<think>": 10,
            "</think>": 11,
            "hi": 12,
            "ok": 13,
            "<eos>": 2,
        }
        self.eos_token_ids: list[int] = [2]
        self.stopping_criteria = StoppingCriteria([2], self)
        self.thinking_budget_criteria: ThinkingBudgetCriteria | None = None
        self.chat_template = "test"
        self.detokenizer = NaiveStreamingDetokenizer(self)

    def apply_chat_template(self, messages: Sequence[JSONObject], **kwargs: object) -> str:
        return str(messages[-1]["content"])

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        return [self.vocab.get(tok, 1) for tok in text.split() or [text]]

    def decode(self, token_ids: list[int]) -> str:
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv.get(tid, str(tid)) for tid in token_ids)


class _FakeHttpProcessor:
    def __init__(self) -> None:
        self.chat_template = "test"
        self.tokenizer = _FakeHttpTokenizer()
        self.detokenizer = self.tokenizer.detokenizer

    def apply_chat_template(
        self,
        messages: Sequence[JSONObject],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: object,
    ) -> str:
        del tokenize, add_generation_prompt, kwargs
        return f"User: {messages[-1].get('content', '')}\nAssistant:"


def test_switch_releases_the_previous_model_before_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    refs: list[weakref.ReferenceType[_FakeHttpModel]] = []

    class Worker:
        def __init__(self, path: str, vision_cache: VisionFeatureCache) -> None:
            self.model = _FakeHttpModel()

        def wait_until_ready(self) -> tuple[_FakeHttpModel, _FakeHttpProcessor, object]:
            assert all(ref() is None for ref in refs)
            refs.append(weakref.ref(self.model))
            return self.model, _FakeHttpProcessor(), self.model.config

        def stop_and_join(self, timeout: float | None = None) -> bool:
            return True

    monkeypatch.setattr(_SERVER_APP_MOD, "_create_response_generator", Worker)
    try:
        get_cached_model("first")
        get_cached_model("second")
        assert len(refs) == 2
    finally:
        unload_model_sync()


def test_get_cached_model_serializes_concurrent_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent get_cached_model calls for one key load once under _MODEL_CACHE_LOCK."""
    load_calls = 0
    fake_model = cast(GenerationModelLike, _FakeHttpModel())
    fake_proc = cast(ProcessorLike, _FakeHttpProcessor())
    fake_cfg = fake_model.config
    entered_first = Event()
    release_first = Event()

    class _StubWorker:
        def __init__(self, model_path: str, vision_cache: VisionFeatureCache) -> None:
            del model_path, vision_cache
            self.model = fake_model
            self.processor = fake_proc
            self.config = fake_cfg

        def wait_until_ready(
            self, timeout: float | None = None
        ) -> tuple[GenerationModelLike, ProcessorLike, GenerationConfigLike]:
            del timeout
            nonlocal load_calls
            load_calls += 1
            entered_first.set()
            release_first.wait(timeout=2.0)
            return self.model, self.processor, self.config

        def stop_and_join(self, timeout: float = 10.0) -> bool:
            del timeout
            return True

    def create_stub_worker(
        model_path: str, vision_cache: VisionFeatureCache
    ) -> _StubWorker:
        return _StubWorker(model_path, vision_cache)

    monkeypatch.setattr(_SERVER_APP_MOD, "_create_response_generator", create_stub_worker)

    try:
        unload_model_sync()
        results: list[tuple[object, object, object]] = []
        errors: list[BaseException] = []

        def worker_call() -> None:
            try:
                results.append(get_cached_model("local-test-model"))
            except BaseException as exc:  # pragma: no cover - captured for assertion
                errors.append(exc)

        t1 = threading.Thread(target=worker_call)
        t2 = threading.Thread(target=worker_call)
        t1.start()
        assert entered_first.wait(timeout=2.0)
        t2.start()
        time.sleep(0.05)
        release_first.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)

        assert not errors
        assert load_calls == 1
        assert len(results) == 2
        assert results[0] == results[1]
    finally:
        unload_model_sync()


def test_chat_completions_thinking_tag_usage_stream_cleanup_and_unload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Usage subtracts thinking tags, clamps at 0, cleans up generators, and balances in_flight."""
    fake_model = cast(GenerationModelLike, _FakeHttpModel("gemma4"))
    fake_proc = cast(ProcessorLike, _FakeHttpProcessor())
    fake_loaded = (fake_model, fake_proc, fake_model.config)

    def get_fake_cached_model(
        _path: str, *, model_kind: str = "auto"
    ) -> tuple[GenerationModelLike, ProcessorLike, GenerationConfigLike]:
        del model_kind
        return fake_loaded

    monkeypatch.setattr(server_openai, "get_cached_model", get_fake_cached_model)

    saved_rg = runtime.response_generator
    emitted_sets: list[list[StreamingToken]] = [
        [
            StreamingToken(text="<think>", token=10, logprobs=None, finish_reason=None),
            StreamingToken(text="hi", token=12, logprobs=None, finish_reason=None),
            StreamingToken(text="</think>", token=11, logprobs=None, finish_reason=None),
            StreamingToken(
                text="ok",
                token=13,
                logprobs=None,
                finish_reason="stop",
                generation_tps=10.0,
            ),
        ],
        [
            StreamingToken(text="<think>", token=10, logprobs=None, finish_reason=None),
            StreamingToken(text="hi", token=12, logprobs=None, finish_reason=None),
            StreamingToken(text="</think>", token=11, logprobs=None, finish_reason=None),
            StreamingToken(
                text="ok",
                token=13,
                logprobs=None,
                finish_reason="stop",
                generation_tps=10.0,
            ),
        ],
        [
            StreamingToken(
                text="<think></think>",
                token=10,
                logprobs=None,
                finish_reason="stop",
                token_count=1,
            ),
        ],
    ]
    acknowledged = Event()

    class _CloseableTokens:
        def __init__(self, items: list[StreamingToken]) -> None:
            self._items = iter(items)

        def __iter__(self) -> Iterator[StreamingToken]:
            return self

        def __next__(self) -> StreamingToken:
            return next(self._items)

        def close(self) -> None:
            return None

    class _StubResponseGen:
        def __init__(self, model: GenerationModelLike) -> None:
            self.model = model

        def generate(
            self,
            prompt: str,
            images: object = None,
            args: GenerationArguments | None = None,
            cancelled: Event | None = None,
        ) -> tuple[GenerationContext, _CloseableTokens]:
            del prompt, images, args
            if emitted_sets:
                batch = emitted_sets.pop(0)
            else:
                assert cancelled is not None and cancelled.wait(timeout=2)
                acknowledged.set()
                batch = []
            return GenerationContext(uid=1, prompt_tokens=5), _CloseableTokens(batch)

    runtime.response_generator = cast(ResponseGenerator, _StubResponseGen(fake_model))
    try:
        with TestClient(
            app, base_url="http://localhost", raise_server_exceptions=False
        ) as client:
            payload = {
                "model": "medgemma-2",
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": True,
            }
            resp = client.post("/chat/completions", json=payload)
            assert resp.status_code == 200
            assert resp.json()["usage"]["completion_tokens"] == 2
            latest_non_stream = metrics_store().snapshot()["latest"]
            assert latest_non_stream is not None

            stream_resp = client.post(
                "/chat/completions",
                json={
                    **payload,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            assert stream_resp.status_code == 200
            data_lines = [
                json.loads(line.removeprefix("data: "))
                for line in stream_resp.text.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            usage_chunks = [chunk for chunk in data_lines if chunk.get("usage")]
            assert usage_chunks[-1]["usage"]["completion_tokens"] == 2
            latest_stream = metrics_store().snapshot()["latest"]
            assert latest_stream is not None

            clamp_resp = client.post("/chat/completions", json=payload)
            assert clamp_resp.status_code == 200
            assert clamp_resp.json()["usage"]["completion_tokens"] == 0

            async def disconnected(_request: Request) -> bool:
                return True

            with monkeypatch.context() as patch:
                patch.setattr(Request, "is_disconnected", disconnected)
                dropped = client.post("/chat/completions", json=payload)
                assert dropped.status_code == 499
                assert acknowledged.wait(timeout=2)

            # A worker unloaded or replaced after the model lookup is reported.
            replacement = _StubResponseGen(
                cast(GenerationModelLike, _FakeHttpModel("gemma4"))
            )
            for current, stream in product((None, replacement), (False, True)):
                runtime.response_generator = cast(ResponseGenerator | None, current)
                unloaded = client.post(
                    "/chat/completions", json={**payload, "stream": stream}
                )
                assert unloaded.status_code == 503
                assert "unloaded" in unloaded.text
            assert metrics_store().snapshot()["summary"]["in_flight"] == 0
    finally:
        runtime.response_generator = saved_rg


class _MutableTokenizerHooks(Protocol):
    detokenizer: object
    stopping_criteria: object
    thinking_budget_criteria: ThinkingBudgetCriteria | None


def test_response_generator_gemma4_cancellation_stop_and_none_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker isolates cancellations, emits token_count=0 for token=None, and drains on stop."""
    fake_model = cast(GenerationModelLike, _FakeHttpModel("gemma4"))
    fast_tok = _make_fast_tokenizer(tmp_path)
    hooked = cast(_MutableTokenizerHooks, fast_tok)
    hooked.detokenizer = NaiveStreamingDetokenizer(fast_tok)
    hooked.stopping_criteria = StoppingCriteria([2], cast(TokenEncoder, fast_tok))
    hooked.thinking_budget_criteria = None
    fake_proc = cast(TokenizerLike, fast_tok)

    def load_fake_resources(
        _path: str,
    ) -> tuple[GenerationModelLike, TokenizerLike, GenerationConfigLike]:
        return fake_model, fake_proc, fake_model.config

    monkeypatch.setattr(server_generation, "load_model_resources", load_fake_resources)

    first_started = Event()
    second_done = Event()
    third_started = Event()
    release_third = Event()
    call_count = 0

    def fake_stream_generate(
        *_args: object, **_kwargs: object
    ) -> Generator[GenerationResult]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            first_started.set()
            yield GenerationResult(
                text="a", token=1, prompt_tokens=2, generation_tokens=1
            )
            time.sleep(0.05)
            yield GenerationResult(
                text="b", token=5, prompt_tokens=2, generation_tokens=2
            )
            return
        if call_count == 2:
            second_done.set()
            yield GenerationResult(
                text="final",
                token=None,
                prompt_tokens=2,
                generation_tokens=1,
                finish_reason="stop",
            )
            return
        third_started.set()
        release_third.wait(timeout=2.0)
        yield GenerationResult(
            text="late", token=1, prompt_tokens=2, generation_tokens=1, finish_reason="stop"
        )

    monkeypatch.setattr(server_generation, "stream_generate", fake_stream_generate)

    worker = ResponseGenerator("dummy")
    try:
        worker.wait_until_ready(timeout=2.0)
        cancelled = Event()
        cancelled.set()
        _, skipped = worker.generate("{", cancelled=cancelled)
        assert list(skipped) == []
        assert not first_started.is_set()
        _ctx1, iter1 = worker.generate("{", args=GenerationArguments(max_tokens=4))
        assert first_started.wait(timeout=2.0)
        # Cancel request 1 while enqueuing request 2 so request 2 must remain uncancelled.
        _ctx2, iter2 = worker.generate(
            "{", args=GenerationArguments(max_tokens=4, logprobs=True)
        )
        iter1.close()

        assert second_done.wait(timeout=2.0)
        tokens2 = list(iter2)
        assert len(tokens2) == 1
        assert tokens2[0].token_count == 0
        assert tokens2[0].logprobs is None

        # Shutdown finishes the running request and the one queued behind it.
        _ctx3, iter3 = worker.generate("{", args=GenerationArguments(max_tokens=4))
        assert third_started.wait(timeout=2.0)
        queued: list[StreamingToken] = []
        client = threading.Thread(
            target=lambda: queued.extend(
                worker.generate("{", args=GenerationArguments(max_tokens=4))[1]
            )
        )
        client.start()
        deadline = time.monotonic() + 2.0
        while worker.requests.empty() and time.monotonic() < deadline:
            time.sleep(0.005)
        releaser = threading.Timer(0.05, release_third.set)
        releaser.start()
        try:
            worker.stop_and_join(timeout=2.0)
        finally:
            releaser.cancel()
        client.join(timeout=2.0)
        assert [token.text for token in iter3] == ["late"]
        assert [token.text for token in queued] == ["late"]
        with pytest.raises(RuntimeError, match="shutting down"):
            worker.generate("{", args=GenerationArguments(max_tokens=4))
    finally:
        release_third.set()
        worker.stop_and_join(timeout=2.0)


class _StubGeneration:
    """Serve scripted tokens, or wait for cancellation when none are scripted."""

    def __init__(self, tokens: Sequence[StreamingToken] = ()) -> None:
        self.model = cast(GenerationModelLike, _FakeHttpModel("gemma4"))
        self.processor = _FakeHttpProcessor()
        self.tokens = tokens
        self.was_cancelled: bool | None = None
        self.tools: object = None

    def load(
        self, _path: str
    ) -> tuple[GenerationModelLike, ProcessorLike, GenerationConfigLike]:
        return self.model, cast(ProcessorLike, self.processor), self.model.config

    def render(self, messages: Sequence[JSONObject], **options: object) -> str:
        self.tools = options.get("tools")
        return str(messages[-1]["content"])

    def generate(
        self, prompt: str, images: object = None, *, args: object, cancelled: Event
    ) -> tuple[GenerationContext, Generator[StreamingToken]]:
        def stream() -> Generator[StreamingToken]:
            if not self.tokens:
                self.was_cancelled = cancelled.wait(timeout=2)
            yield from self.tokens

        return GenerationContext(uid=1, prompt_tokens=5), stream()


@pytest.fixture
def stub_generation(monkeypatch: pytest.MonkeyPatch) -> _StubGeneration:
    stub = _StubGeneration()
    monkeypatch.setattr(stub.processor.tokenizer, "apply_chat_template", stub.render)
    monkeypatch.setattr(server_openai, "get_cached_model", stub.load)
    monkeypatch.setattr(runtime, "response_generator", stub)
    return stub


def _in_flight() -> int:
    return metrics_store().snapshot()["summary"]["in_flight"]


@pytest.mark.parametrize("stream", [False, True])
def test_a_client_that_leaves_ends_its_request(
    stub_generation: _StubGeneration, stream: bool
) -> None:
    """Drive the whole application, since middleware can hide the disconnect."""
    body = json.dumps(
        {
            "model": "medgemma-2",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
        }
    ).encode()
    events: list[Message] = [{"type": "http.request", "body": body, "more_body": False}]
    sent: list[Message] = []

    async def receive() -> Message:
        return events.pop(0) if events else {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"host", b"localhost"), (b"content-type", b"application/json")],
    }
    before = _in_flight()
    asyncio.run(app(scope, receive, send))
    assert _in_flight() == before
    if stream:
        assert stub_generation.was_cancelled is not False
    else:
        assert sent[0]["status"] == 499
        assert stub_generation.was_cancelled is True


_LOOKUP: JSONObject = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {"type": "object", "properties": {"term": {"type": "string"}}},
    },
}


@pytest.mark.parametrize(
    ("choice", "text", "content"),
    [
        ("auto", "Checking.<|tool_call>call:lookup{term:<|", "Checking."),
        ("auto", "<|channel>thought\nThe user asks", None),
        ("required", '{"name": "lookup", "argum', None),
    ],
)
def test_a_tool_turn_cut_by_the_token_limit_reports_length(
    stub_generation: _StubGeneration, choice: str, text: str, content: str | None
) -> None:
    stub_generation.tokens = [
        StreamingToken(text=text, token=1, logprobs=None, finish_reason="length")
    ]
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "medgemma-2",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [_LOOKUP],
                "tool_choice": choice,
            },
        )
    assert response.status_code == 200
    answer = response.json()["choices"][0]
    assert answer["finish_reason"] == "length"
    assert answer["message"]["content"] == content
    assert "tool_calls" not in answer["message"]


@pytest.mark.parametrize(("choice", "declared"), [("auto", [_LOOKUP]), ("none", None)])
def test_tool_choice_none_keeps_the_functions_out_of_the_prompt(
    stub_generation: _StubGeneration, choice: str, declared: object
) -> None:
    stub_generation.tokens = [
        StreamingToken(text="ok", token=13, logprobs=None, finish_reason="stop")
    ]
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "medgemma-2",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [_LOOKUP],
                "tool_choice": choice,
            },
        )
    assert response.json()["choices"][0]["message"]["content"] == "ok"
    assert stub_generation.tools == declared


@pytest.mark.parametrize("tools", [None, [_LOOKUP]])
def test_tool_choice_none_can_stream(
    stub_generation: _StubGeneration, tools: list[object] | None
) -> None:
    stub_generation.tokens = [
        StreamingToken(text="ok", token=13, logprobs=None, finish_reason="stop")
    ]
    request: dict[str, object] = {
        "model": "medgemma-2",
        "messages": [{"role": "user", "content": "hi"}],
        "tool_choice": "none",
        "stream": True,
    }
    if tools is not None:
        request["tools"] = tools
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post("/v1/chat/completions", json=request)
    assert response.status_code == 200, response.text
    assert '"content":"ok"' in response.text.replace(" ", "")
    assert response.text.rstrip().endswith("data: [DONE]")
    assert stub_generation.tools is None


def test_half_a_surrogate_pair_in_a_message_is_a_client_error(
    stub_generation: _StubGeneration,
) -> None:
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post(
            "/v1/chat/completions",
            # json.dumps escapes the surrogate, as a JavaScript client does.
            content=json.dumps(
                {
                    "model": "medgemma-2",
                    "messages": [{"role": "user", "content": "\ud800 hi"}],
                }
            ),
            headers={"content-type": "application/json"},
        )
    assert response.status_code == 400
    assert "Unicode" in response.json()["detail"]
    assert stub_generation.was_cancelled is None


def test_logprobs_have_one_entry_per_generated_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MedGemma 2 ends with a chunk that repeats the last token, which is not a new one."""
    model = cast(GenerationModelLike, _FakeHttpModel("gemma4"))
    processor = _make_fast_tokenizer(tmp_path)
    hooked = cast(_MutableTokenizerHooks, processor)
    hooked.detokenizer = NaiveStreamingDetokenizer(processor)
    hooked.stopping_criteria = StoppingCriteria([2], cast(TokenEncoder, processor))
    hooked.thinking_budget_criteria = None

    def load(_path: str) -> tuple[object, object, object]:
        return model, processor, model.config

    def stream(*_args: object, **_kwargs: object) -> Generator[GenerationResult]:
        scores = mx.array([-3.0, -1.0, -2.0])
        for text, reason in (("a", None), ("", "length")):
            yield GenerationResult(
                text=text,
                token=1,
                logprobs=scores,
                prompt_tokens=2,
                generation_tokens=1,
                finish_reason=reason,
            )

    monkeypatch.setattr(server_generation, "load_model_resources", load)
    monkeypatch.setattr(server_generation, "stream_generate", stream)
    worker = ResponseGenerator("dummy")
    try:
        worker.wait_until_ready(timeout=2.0)
        _, tokens = worker.generate(
            "{", args=GenerationArguments(max_tokens=1, logprobs=True)
        )
        assert [token.logprobs for token in tokens] == [-1.0, None]
    finally:
        worker.stop_and_join(timeout=2.0)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("token_queue_timeout", "NaN"),
        ("token_queue_timeout", "Infinity"),
        ("token_queue_timeout", "1e400"),
        ("token_queue_timeout", "1e300"),
        ("token_queue_timeout", "true"),
        ("vision_cache_size", "-1"),
        ("vision_cache_size", "2.5"),
        ("vision_cache_size", "true"),
    ],
)
def test_settings_reject_values_the_server_cannot_use(name: str, value: str) -> None:
    with TestClient(app, base_url="http://localhost") as client:
        before = client.get("/v1/settings").json()["current"]
        response = client.patch(
            "/v1/settings",
            content=f'{{"{name}": {value}}}',
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 200
        assert [entry["name"] for entry in response.json()["rejected"]] == [name]
        assert client.get("/v1/settings").json()["current"] == before
