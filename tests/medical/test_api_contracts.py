"""Contract tests for med_vlm_mlx generation fixes, Session/chat, and MedMLX plugin."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import mlx.core as mx
import pytest
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.outputs import validate_outputs
from PIL import Image

from med_vlm_mlx import (
    GenerationResult,
    Session,
    batch_generate,
    chat,
    generate,
    stream_generate,
)
from med_vlm_mlx.contracts import JSONObject, ProcessedInputs
from med_vlm_mlx.generate import dispatch
from med_vlm_mlx.generate.types import ProcessorLike, StopCriteria
from med_vlm_mlx.medmlx import MEDGEMMA, MEDGEMMA_2, load_model, run
from med_vlm_mlx.models.gemma3 import Model as Gemma3Model
from med_vlm_mlx.models.gemma3 import ModelConfig as Gemma3Config
from med_vlm_mlx.models.gemma3 import TextConfig as Gemma3TextConfig
from med_vlm_mlx.models.gemma3 import VisionConfig as Gemma3VisionConfig
from med_vlm_mlx.models.protocols import require_generation_model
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
        self.chat_template: str | None = None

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


def test_batch_generate_rejects_gemma4_and_empty_prompts() -> None:
    gemma3 = require_generation_model(_tiny_gemma3())
    processor = _FakeProcessor()

    with pytest.raises(ValueError, match="non-empty list"):
        batch_generate(gemma3, processor, prompts=[])

    class _FakeGemma4Config:
        model_type = "gemma4"
        eos_token_id = None

    class _FakeGemma4Model:
        config = _FakeGemma4Config()
        language_model = gemma3.language_model

        def __call__(self, *args: object, **kwargs: object) -> object:
            raise AssertionError("Should reject gemma4 before running")

        def get_input_embeddings(self, *args: object, **kwargs: object) -> object:
            raise AssertionError("Should reject gemma4 before running")

    with pytest.raises(ValueError, match="Gemma 3"):
        batch_generate(
            require_generation_model(_FakeGemma4Model()),
            cast(ProcessorLike, processor),
            prompts=["Describe."],
        )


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
                finish_reason="stop",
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
    paths, artifacts = validate_outputs(first)
    assert Path(paths["report"]).is_file()
    assert artifacts["report"]["kind"] == "report"
    assert json.loads(Path(paths["report"]).read_text())["text"] == "Report 1: Case 1"
    assert json.loads(Path(second["outputs"]["report"]).read_text())["text"] == "Report 2: Case 2"

    # MedMLX model discovery must not eagerly import MLX or heavy runtime deps.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, med_vlm_mlx.medmlx; "
            "heavy = {'mlx', 'mlx.core', 'transformers', 'requests', 'PIL'} & set(sys.modules); "
            "assert not heavy, f'Eager imports on discovery: {sorted(heavy)}'",
        ],
        check=True,
    )
