"""Contract tests for med_vlm_mlx generation fixes, Session/chat, and MedMLX plugin."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import mlx.core as mx
import pytest
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.testing import assert_provider_outputs
from PIL import Image

from med_vlm_mlx import (
    GenerationResult,
    Session,
    chat,
    generate,
    stream_generate,
)
from med_vlm_mlx.contracts import JSONObject, ProcessedInputs, evaluate
from med_vlm_mlx.generate import dispatch
from med_vlm_mlx.generate.types import StopCriteria
from med_vlm_mlx.medmlx import (
    MEDGEMMA,
    MEDGEMMA_2,
    estimate_peak_bytes,
    load_model,
    run,
)
from med_vlm_mlx.models.gemma3 import Model as Gemma3Model
from med_vlm_mlx.models.gemma3 import ModelConfig as Gemma3Config
from med_vlm_mlx.models.gemma3 import TextConfig as Gemma3TextConfig
from med_vlm_mlx.models.gemma3 import VisionConfig as Gemma3VisionConfig
from med_vlm_mlx.models.protocols import (
    GenerationConfigLike,
    GenerationModelLike,
    require_generation_model,
)
from med_vlm_mlx.server import generation as server_generation
from med_vlm_mlx.server.generation import GenerationArguments, ResponseGenerator
from med_vlm_mlx.tokenizer_utils import NaiveStreamingDetokenizer
from med_vlm_mlx.tool_calls import ToolTurn
from med_vlm_mlx.utils import StoppingCriteria, ThinkingBudgetCriteria


@pytest.fixture(autouse=True)
def metal_backend() -> None:
    if not mx.metal.is_available():
        pytest.skip("Requires Apple Silicon Metal")
    mx.set_default_device(mx.gpu)


def _tiny_gemma3() -> Gemma3Model:
    mx.random.seed(7)
    model = Gemma3Model(
        Gemma3Config(
            text_config=Gemma3TextConfig(
                model_type="gemma3",
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                vocab_size=64,
                sliding_window=32,
                sliding_window_pattern=2,
                query_pre_attn_scalar=8,
                max_position_embeddings=128,
                mm_tokens_per_image=4,
            ),
            vision_config=Gemma3VisionConfig(
                model_type="gemma3",
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                image_size=4,
                patch_size=2,
            ),
            model_type="gemma3",
            image_token_index=63,
        )
    )
    model.eval()
    return model


class _FakeTokenizer:
    def __init__(self, eos_ids: list[int] | None = None) -> None:
        self.vocab = {str(i): i for i in range(64)}
        self.stopping_criteria: StopCriteria = StoppingCriteria(eos_ids or [])
        self.thinking_budget_criteria: ThinkingBudgetCriteria | None = None
        self.chat_template: str | None = None

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        return [1 + (ord(ch) % 60) for ch in text] or [1]

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(str(t) for t in token_ids)

    @property
    def detokenizer(self) -> NaiveStreamingDetokenizer:
        return NaiveStreamingDetokenizer(self)


class _FakeProcessor:
    def __init__(self, eos_ids: list[int] | None = None) -> None:
        self._tokenizer = _FakeTokenizer(eos_ids)
        self.chat_template = "test"

    def apply_chat_template(self, messages: list[JSONObject], **kwargs: object) -> str:
        return " ".join(str(message["content"]) for message in messages)

    @property
    def tokenizer(self) -> _FakeTokenizer:
        return self._tokenizer

    @property
    def detokenizer(self) -> NaiveStreamingDetokenizer:
        return NaiveStreamingDetokenizer(self._tokenizer)


def test_generate_verbose_accepts_single_path_and_string_image(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = require_generation_model(_tiny_gemma3())
    processor = _FakeProcessor()
    ids = mx.array([[2, 7, 9]])
    mask = mx.ones(ids.shape, dtype=mx.bool_)
    image = tmp_path / "scan.png"
    Image.new("RGB", (8, 8)).save(image)

    for source in (image, str(image)):
        result = generate(
            model,
            processor,
            "Describe.",
            image=source,
            input_ids=ids,
            mask=mask,
            max_tokens=2,
            temperature=0.0,
            verbose=True,
        )
        assert result.generation_tokens == 2
        captured = capsys.readouterr().out
        assert f"Files: [{source!r}]" in captured


def test_stopping_criteria_and_eos_tokens_are_call_scoped_across_generate_and_stream() -> None:
    model = require_generation_model(_tiny_gemma3())
    processor = _FakeProcessor(eos_ids=[])
    ids = mx.array([[2, 7, 9]])
    mask = mx.ones(ids.shape, dtype=mx.bool_)

    baseline = generate(
        model,
        processor,
        "",
        input_ids=ids,
        mask=mask,
        max_tokens=3,
        temperature=0.0,
    )
    assert baseline.token_ids is not None and len(baseline.token_ids) == 3
    first_token = baseline.token_ids[0]

    # Plain callable stopping_criteria stops on the first token without mutating processor state.
    stopped = generate(
        model,
        processor,
        "",
        input_ids=ids,
        mask=mask,
        max_tokens=3,
        temperature=0.0,
        stopping_criteria=lambda token: int(token) == first_token,
    )
    assert stopped.finish_reason == "stop"
    assert stopped.token_ids == [first_token]
    assert isinstance(processor.tokenizer.stopping_criteria, StoppingCriteria)
    assert processor.tokenizer.stopping_criteria.eos_token_ids == []

    # stream_generate respects eos_tokens directly and does not leak them to later calls.
    streamed = list(
        stream_generate(
            model,
            processor,
            "",
            input_ids=ids,
            mask=mask,
            max_tokens=3,
            temperature=0.0,
            eos_tokens=[first_token],
        )
    )
    assert streamed[-1].finish_reason == "stop"
    assert streamed[-1].token_ids == [first_token]
    assert processor.tokenizer.stopping_criteria.eos_token_ids == []

    # A subsequent generate call still runs full budget with untouched stopping_criteria.
    after = generate(
        model,
        processor,
        "",
        input_ids=ids,
        mask=mask,
        max_tokens=3,
        temperature=0.0,
    )
    assert after.finish_reason == "length"
    assert after.token_ids == baseline.token_ids


def test_session_and_chat_support_gemma3_and_reuse_prompt_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = require_generation_model(_tiny_gemma3())
    processor = _FakeProcessor()

    def fake_prepare_inputs(
        _processor: object,
        *,
        prompts: str | list[str] | None = None,
        **_kwargs: object,
    ) -> ProcessedInputs:
        assert isinstance(prompts, str)
        tokens = [2, *processor.tokenizer.encode(prompts)]
        ids = mx.array([tokens], dtype=mx.int32)
        return {"input_ids": ids, "attention_mask": mx.ones(ids.shape, dtype=mx.bool_)}

    monkeypatch.setattr(dispatch, "prepare_inputs", fake_prepare_inputs)

    # Plain chat() works on Gemma 3 without tools.
    plain = chat(
        model,
        processor,
        [{"role": "user", "content": "Hi"}],
        max_tokens=2,
    )
    assert plain["role"] == "assistant"
    assert isinstance(plain["content"], str) and plain["content"]

    # Session.chat reuses KV prefix cache on the second turn of the conversation.
    with Session.from_loaded(model, processor) as session:
        messages: list[JSONObject] = [{"role": "user", "content": "Turn one"}]
        first = session.chat(messages, max_tokens=2)
        assert first.cached_tokens == 0
        assert first.tool_calls == ()
        messages.extend([first.message, {"role": "user", "content": "Turn two"}])
        second = session.chat(messages, max_tokens=2)
        assert second.cached_tokens > 0
        assert second.prompt_tokens > first.prompt_tokens
    with pytest.raises(RuntimeError, match="closed"):
        _ = session.model


def test_tool_choice_none_rejects_emitted_calls_and_accepts_text() -> None:
    tools: list[JSONObject] = [
        {
            "type": "function",
            "function": {
                "name": "read_header",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    turn = ToolTurn(tools, choice="none")
    assert turn.schema is None
    assert turn.assistant("Direct answer") == {
        "role": "assistant",
        "content": "Direct answer",
    }
    with pytest.raises(ValueError, match="tool_choice='none'"):
        turn.assistant("<|tool_call>call:read_header{}<tool_call|>")


def test_medmlx_plugin_validates_writes_artifacts_and_supports_cohort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert MEDGEMMA["id"] == "medgemma"
    assert MEDGEMMA_2["id"] == "medgemma-2"
    assert MEDGEMMA.get("setup_supported") is False
    assert MEDGEMMA_2.get("setup_supported") is False
    assert MEDGEMMA.get("cohort") == "med_vlm_mlx.medmlx:load_model"
    assert MEDGEMMA_2.get("cohort") == "med_vlm_mlx.medmlx:load_model"
    assert MEDGEMMA.get("estimate_peak_bytes") == "med_vlm_mlx.medmlx:estimate_peak_bytes"
    assert MEDGEMMA_2.get("estimate_peak_bytes") == "med_vlm_mlx.medmlx:estimate_peak_bytes"

    weights = tmp_path / "weights"
    weights.mkdir()
    image = tmp_path / "xray.png"
    Image.new("RGB", (16, 16)).save(image)

    with pytest.raises(AssetNotReadyError):
        run(
            model="medgemma",
            image_path=image,
            prompt="Describe.",
            output_dir=tmp_path / "out",
            weights_path=weights,
        )

    for name, body in (
        ("config.json", json.dumps({"model_type": "gemma4"})),
        ("tokenizer.json", "{}"),
        ("tokenizer_config.json", "{}"),
        ("model.safetensors", "stub"),
    ):
        (weights / name).write_text(body)

    # Architecture mismatch fails before loading MLX.
    with pytest.raises(InvalidInputError, match="gemma3"):
        run(
            model="medgemma",
            image_path=image,
            prompt="Describe.",
            output_dir=tmp_path / "out",
            weights_path=weights,
        )

    class _FakeSession:
        def __init__(self) -> None:
            self.closed = False
            self.calls = 0

        def generate(self, prompt: str, **_kwargs: object) -> GenerationResult:
            self.calls += 1
            return GenerationResult(
                text=f"Report {self.calls}: {prompt}",
                prompt_tokens=12,
                generation_tokens=5,
                peak_memory=4.2,
                finish_reason="length" if self.calls == 2 else "stop",
            )

        def close(self) -> None:
            self.closed = True

    fake = _FakeSession()
    import med_vlm_mlx.medmlx as plugin

    def open_fake(_checkpoint: Path) -> _FakeSession:
        return fake

    monkeypatch.setattr(plugin, "_open_session", open_fake)

    with load_model(model="medgemma-2", weights_path=weights) as loaded:
        first = loaded.run(
            image_path=image,
            prompt="Case 1",
            output_dir=tmp_path / "case1",
        )
        second = loaded.run(
            image_path=image,
            prompt="Case 2",
            output_dir=tmp_path / "case2",
        )
    assert fake.closed is True
    assert fake.calls == 2
    paths, artifacts = assert_provider_outputs(first, roles={"report"})
    assert artifacts["report"]["kind"] == "report"
    assert json.loads(Path(paths["report"]).read_text())["text"] == "Report 1: Case 1"
    assert json.loads(Path(second["outputs"]["report"]).read_text())["text"] == "Report 2: Case 2"
    assert second["details"]["finish_reason"] == "length"
    assert json.loads(Path(second["outputs"]["report"]).read_text())["finish_reason"] == "length"

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    run(
        model="medgemma-2",
        weights_path=weights,
        image_path=image,
        prompt="Case 3",
        output_dir=tmp_path / "case3",
    )
    assert "HF_HUB_OFFLINE" not in os.environ

    # MedMLX model discovery must not eagerly import MLX or heavy runtime deps.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, med_vlm_mlx.medmlx; "
            "heavy = {'mlx', 'mlx.core', 'transformers', 'requests', 'PIL', "
            "'fastapi', 'starlette', 'uvicorn'} & set(sys.modules); "
            "assert not heavy, f'Eager imports on discovery: {sorted(heavy)}'",
        ],
        check=True,
    )


def test_core_works_without_server_extra_and_server_entrypoint_guides_install() -> None:
    """Core imports/CLI work without server extras; server names the extra it needs."""
    script = """
import importlib, importlib.abc, sys
from medmlx_core.errors import MissingDependencyError

class _BlockServerDeps(importlib.abc.MetaPathFinder):
    blocked = frozenset({"fastapi", "starlette", "uvicorn"})
    def find_spec(self, fullname, path, target=None):
        if fullname.partition(".")[0] in self.blocked:
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None

sys.meta_path.insert(0, _BlockServerDeps())

import med_vlm_mlx
import med_vlm_mlx.__main__ as cli_main
import med_vlm_mlx.generate.cli
import med_vlm_mlx.medmlx
import med_vlm_mlx.session

sys.argv = ["med-vlm-mlx", "--help"]
cli_main.main()

try:
    importlib.import_module("med_vlm_mlx.server")
except MissingDependencyError as err:
    assert isinstance(err, ImportError)
    assert "med-vlm-mlx[server]" in str(err)
    assert err.extra == "server"
else:
    raise AssertionError("Expected MissingDependencyError when server extra is absent")

sys.argv = ["med-vlm-mlx", "server"]
cli_main.main()
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    # Other libraries may log import warnings first; the error itself is one line.
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    line = result.stderr.splitlines()[-1]
    assert line.startswith("med-vlm-mlx: MissingDependencyError: ")
    assert "med-vlm-mlx[server]" in line


def test_medmlx_reuse_cache_reuses_same_image_and_isolates_different_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MedGemmaModel reuses prompt cache on the same image and resets it on a different image."""
    model = require_generation_model(_tiny_gemma3())
    processor = _FakeProcessor()

    def fake_prepare_inputs(
        _processor: object,
        *,
        images: object = None,
        prompts: str | list[str] | None = None,
        **_kwargs: object,
    ) -> ProcessedInputs:
        assert isinstance(prompts, str)
        assert prompts.startswith("<start_of_image>")
        text = prompts.removeprefix("<start_of_image>")
        tokens = [2, 63, 63, 63, 63, *processor.tokenizer.encode(text)]
        ids = mx.array([tokens], dtype=mx.int32)
        pixels: mx.array | None = None
        if isinstance(images, list) and images:
            import numpy as np

            with Image.open(cast(Path, images[0])) as img:
                resized = img.convert("RGB").resize((4, 4))
                arr = np.asarray(resized, dtype=np.float32) / 255.0
            pixels = mx.array(np.transpose(arr, (2, 0, 1))[None, ...])
        result: ProcessedInputs = {
            "input_ids": ids,
            "attention_mask": mx.ones(ids.shape, dtype=mx.bool_),
        }
        if pixels is not None:
            result["pixel_values"] = pixels
        return result

    monkeypatch.setattr(dispatch, "prepare_inputs", fake_prepare_inputs)

    weights = tmp_path / "weights"
    weights.mkdir()
    for name, body in (
        ("config.json", json.dumps({"model_type": "gemma3"})),
        ("tokenizer.json", "{}"),
        ("tokenizer_config.json", "{}"),
        ("model.safetensors", "stub"),
    ):
        (weights / name).write_text(body)

    image_a = tmp_path / "case_a.png"
    image_b = tmp_path / "case_b.png"
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(image_a)
    Image.new("RGB", (8, 8), color=(90, 80, 70)).save(image_b)

    import med_vlm_mlx.medmlx as plugin

    real_session = Session.from_loaded(model, processor)

    def open_real(_checkpoint: Path) -> Session:
        return real_session

    monkeypatch.setattr(plugin, "_open_session", open_real)

    with pytest.raises(InvalidInputError, match="reuse_cache"):
        load_model(model="medgemma", weights_path=weights, reuse_cache=cast(bool, "yes"))

    with load_model(model="medgemma", weights_path=weights, reuse_cache=True) as loaded:
        first = loaded.run(
            image_path=image_a,
            prompt="CXR:",
            output_dir=tmp_path / "r1",
            max_new_tokens=2,
        )
        second = loaded.run(
            image_path=image_a,
            prompt="CXR: lung?",
            output_dir=tmp_path / "r2",
            max_new_tokens=2,
        )
        # Switching to another patient image must clear cached KV state before running.
        third = loaded.run(
            image_path=image_b,
            prompt="CXR: lung? ok",
            output_dir=tmp_path / "r3",
            max_new_tokens=2,
        )
        assert first["details"]["cached_tokens"] == 0
        assert cast(int, second["details"]["cached_tokens"]) >= 9
        assert third["details"]["cached_tokens"] == 0

        loaded.clear_cache()
        fourth = loaded.run(
            image_path=image_b,
            prompt="CXR: lung? ok!",
            output_dir=tmp_path / "r4",
            max_new_tokens=2,
        )
        assert fourth["details"]["cached_tokens"] == 0


@pytest.mark.parametrize(
    ("config", "expected_bytes"),
    [
        ({"model_type": "gemma3", "text_config": {"hidden_size": 2560}}, 4_500_000_000),
        ({"model_type": "gemma3", "text_config": {"hidden_size": 5376}}, 18_000_000_000),
        ({"model_type": "gemma4", "text_config": {}}, 6_600_000_000),
        ({"model_type": "gemma4", "text_config": {"num_experts": 128}}, 16_900_000_000),
    ],
)
def test_estimate_peak_bytes_classifies_variants(
    tmp_path: Path, config: dict[str, object], expected_bytes: int
) -> None:
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert (
        estimate_peak_bytes(arguments={"weights_path": tmp_path}, images=(), device={})
        == expected_bytes
    )
    assert (
        estimate_peak_bytes(arguments={"weights_path": str(tmp_path)}, images=(), device={})
        == expected_bytes
    )


def test_estimate_peak_bytes_returns_none_for_missing_folder(tmp_path: Path) -> None:
    missing = tmp_path / "missing_weights"
    assert (
        estimate_peak_bytes(arguments={"weights_path": missing}, images=(), device={}) is None
    )
    assert estimate_peak_bytes(arguments={}, images=(), device={}) is None


def test_server_worker_matches_generate_and_survives_a_failing_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemma 3 streams one token per chunk; a bad request leaves the queue running."""
    tiny = _tiny_gemma3()
    model = require_generation_model(tiny)
    processor = _FakeProcessor()
    ids = mx.array([[2, 7, 9]])
    inputs: ProcessedInputs = {
        "input_ids": ids,
        "attention_mask": mx.ones(ids.shape, dtype=mx.bool_),
    }
    def load_resources(
        _path: str,
    ) -> tuple[GenerationModelLike, _FakeProcessor, GenerationConfigLike]:
        return model, processor, model.config

    def prepared(*_: object, **__: object) -> ProcessedInputs:
        return inputs

    monkeypatch.setattr(server_generation, "load_model_resources", load_resources)
    monkeypatch.setattr(server_generation, "prepare_inputs", prepared)
    expected = generate(model, processor, "", input_ids=ids, max_tokens=4, temperature=0)
    # Lazy arrays are tied to this thread's stream; the worker needs their values.
    evaluate(tiny.parameters(), ids, inputs["attention_mask"])

    worker = ResponseGenerator("tiny")
    try:
        args = GenerationArguments(max_tokens=4, temperature=0)
        with pytest.raises(ValueError, match="fast tokenizers"):
            worker.generate(
                "", args=GenerationArguments(max_tokens=4, tool_schema={"type": "object"})
            )
        _, good = worker.generate("", args=args)
        tokens = list(good)
    finally:
        worker.stop_and_join()

    assert [token.token for token in tokens] == expected.token_ids
    assert [token.token_count for token in tokens] == [1] * 4
    assert [token.finish_reason for token in tokens] == [None, None, None, "length"]
