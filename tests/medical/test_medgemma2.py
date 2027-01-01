"""Gemma 4 tool validation and check of the loaded model across two turns."""

import base64
import json
import os
import subprocess
import sys
from collections.abc import Callable
from contextlib import ExitStack
from io import StringIO
from pathlib import Path
from secrets import token_hex
from types import SimpleNamespace
from typing import cast

import mlx.core as mx
import pytest
from _medgemma_gemma4.language import LanguageModel
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import TypeAdapter

from med_vlm_mlx import Session, chat, load
from med_vlm_mlx.__main__ import main
from med_vlm_mlx.contracts import JSONObject
from med_vlm_mlx.generate.cli import parse_arguments, run_chat_jsonl
from med_vlm_mlx.models.gemma4 import TextConfig
from med_vlm_mlx.prompt_utils import apply_chat_template, get_message_json
from med_vlm_mlx.server.app import app
from med_vlm_mlx.server.schemas import ChatResponse
from med_vlm_mlx.tool_calls import ToolTurn

TOOLS: list[JSONObject] = [
    {
        "type": "function",
        "function": {
            "name": "read_header",
            "description": "Read image dimensions and a receipt.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    }
]


def test_uncached_prefill_matches_cached_prefill_past_sliding_window() -> None:
    model = LanguageModel(
        TextConfig.from_dict(
            {
                "hidden_size": 16,
                "head_dim": 8,
                "global_head_dim": 8,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "intermediate_size": 32,
                "hidden_size_per_layer_input": 0,
                "num_kv_shared_layers": 0,
                "num_hidden_layers": 2,
                "vocab_size": 32,
                "sliding_window": 3,
                "layer_types": ["sliding_attention", "full_attention"],
            }
        )
    )
    ids = mx.array([[1, 2, 3, 4, 5, 6, 7]])
    cached = model(ids, cache=model.make_cache()).logits
    assert mx.allclose(model(ids).logits, cached, atol=1e-5).item()


def test_ordered_image_parts_reach_the_gemma4_template() -> None:
    parts: list[JSONObject] = [
        {"type": "input_text", "text": "first"},
        {"type": "image_url", "image_url": {"url": "sample.png"}},
        {"type": "text", "text": "last"},
    ]
    expected = get_message_json("gemma4", parts, num_images=1)
    assert expected["content"] == [
        {"type": "text", "text": "first"},
        {"type": "image"},
        {"type": "text", "text": "last"},
    ]
    message: JSONObject = {"role": "user", "content": [*parts]}
    assert apply_chat_template(
        object(), {"model_type": "gemma4"}, message, num_images=1, return_messages=True
    ) == [expected]


@pytest.mark.parametrize("model_type", ["gemma3", "gemma4"])
def test_unmarked_image_stays_before_the_first_question(model_type: str) -> None:
    messages: list[JSONObject] = [
        {"role": "system", "content": "Answer."},
        {"role": "user", "content": "First?"},
        {"role": "assistant", "content": "Yes."},
        {"role": "user", "content": "Second?"},
    ]
    formatted = apply_chat_template(
        object(), {"model_type": model_type}, messages, num_images=1, return_messages=True
    )
    expected = (
        "<start_of_image>First?" if model_type == "gemma3"
        else [{"type": "image"}, {"type": "text", "text": "First?"}]
    )
    assert formatted == [messages[0], {"role": "user", "content": expected}, *messages[2:]]


def test_missing_template_is_an_input_error() -> None:
    with pytest.raises(ValueError, match="chat template"):
        apply_chat_template(object(), {"model_type": "gemma3"}, "Describe.")


def test_unknown_cli_command_prints_usage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["med-vlm-mlx", "unknown"])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 2
    assert "generate, convert, server" in capsys.readouterr().err


def test_jsonl_continues_after_invalid_and_truncated_turns(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    message = {"role": "assistant", "content": "Complete"}
    replies = iter(["length", "stop"])

    def respond(_messages: list[JSONObject], **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(finish_reason=next(replies), message=message)

    session = cast(Session, SimpleNamespace(chat=respond))
    packet = json.dumps({"messages": [{"role": "user", "content": "Hello"}]})
    monkeypatch.setattr(sys, "stdin", StringIO(f"bad json\n{packet}\n{packet}\n"))
    run_chat_jsonl(session, parse_arguments(["--chat-jsonl"]))
    bad, short, good = map(json.loads, capsys.readouterr().out.splitlines())
    assert bad["error"]
    assert "truncated" in short["error"]
    assert good == message


def test_only_complete_declared_calls_can_be_replayed() -> None:
    turn = ToolTurn(TOOLS)
    hidden = "<|channel>thought\n<|tool_call>call:read_header{}<tool_call|><channel|>"
    assert "tool_calls" not in turn.assistant(hidden + "An answer")
    for output in (
        "<|tool_call>call:read_header{}",
        "<|tool_call>call:other{}<tool_call|>",
        "<|tool_call>call:read_header{unexpected:1}<tool_call|>",
    ):
        with pytest.raises(ValueError):
            turn.assistant(output)
    call = turn.assistant("<|tool_call>call:read_header{}<tool_call|>")
    with pytest.raises(ValueError, match="pending call ID"):
        turn.history([call, {"role": "tool", "tool_call_id": "wrong", "content": "ok"}])


def _check_tool_loop(
    send: Callable[[list[JSONObject], str], JSONObject],
    user_message: JSONObject,
    image: Path,
) -> None:
    messages = [user_message]
    first = send(messages, "required")
    calls = TypeAdapter(list[JSONObject]).validate_python(first["tool_calls"])
    assert len(calls) == 1
    assert calls[0]["function"] == {"name": "read_header", "arguments": "{}"}
    with Image.open(image) as source:
        width, height = source.size
    receipt = token_hex(4)
    messages.extend(
        [
            first,
            {
                "role": "tool",
                "tool_call_id": calls[0]["id"],
                "content": json.dumps(
                    {"width": width, "height": height, "receipt": receipt}
                ),
            },
        ]
    )
    final = send(messages, "auto")
    assert "tool_calls" not in final
    text = final["content"]
    assert isinstance(text, str) and all(
        key in text.lower() for key in (str(width), str(height), receipt)
    )


@pytest.mark.parametrize("surface", ["python", "cli", "http"])
@pytest.mark.parametrize(
    "weights_variable", ["MEDGEMMA2_E4B_WEIGHTS", "MEDGEMMA2_26B_WEIGHTS"]
)
def test_resident_tool_result(
    surface: str, weights_variable: str, tmp_path: Path
) -> None:
    weights = os.getenv(weights_variable)
    if not weights:
        pytest.skip(f"Set {weights_variable} to run the checkpoint test")
    image = tmp_path / "image.png"
    Image.new("RGB", (137, 109)).save(image)
    prompt = "Use read_header. Give the exact width and height and copy the receipt."
    user: JSONObject = {"role": "user", "content": prompt}
    with ExitStack() as stack:
        if surface == "python":
            model, processor = load(weights, local_files_only=True)

            def send(messages: list[JSONObject], choice: str) -> JSONObject:
                return chat(
                    model,
                    processor,
                    messages,
                    tools=TOOLS,
                    image=[image],
                    tool_choice=choice,
                )
        elif surface == "cli":
            process = stack.enter_context(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "med_vlm_mlx.generate",
                        "--model",
                        weights,
                        "--image",
                        str(image),
                        "--chat-jsonl",
                        "--max-tokens",
                        "1024",
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            assert process.stdin is not None and process.stdout is not None
            writer, reader = process.stdin, process.stdout
            stack.callback(writer.close)

            def send(messages: list[JSONObject], choice: str) -> JSONObject:
                writer.write(
                    json.dumps(
                        {"messages": messages, "tools": TOOLS, "tool_choice": choice}
                    )
                    + "\n"
                )
                writer.flush()
                return TypeAdapter(JSONObject).validate_json(reader.readline())
        else:
            client = stack.enter_context(TestClient(app, base_url="http://localhost"))
            url = (
                "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
            )
            user["content"] = [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": prompt},
            ]

            def send(messages: list[JSONObject], choice: str) -> JSONObject:
                response = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": weights,
                        "messages": messages,
                        "tools": TOOLS,
                        "tool_choice": choice,
                        "temperature": 0,
                        "max_tokens": 1024,
                    },
                )
                response.raise_for_status()
                message = (
                    ChatResponse.model_validate_json(response.content)
                    .choices[0]
                    .message
                )
                return TypeAdapter(JSONObject).validate_python(
                    message.model_dump(exclude_none=True)
                )

        _check_tool_loop(send, user, image)
