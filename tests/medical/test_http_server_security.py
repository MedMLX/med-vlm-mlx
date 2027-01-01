"""The HTTP API keeps request images and network exposure at trusted boundaries."""

import traceback
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from med_vlm_mlx.server.app import app
from med_vlm_mlx.server.cli import parse_arguments
from med_vlm_mlx.server.request_normalization import build_gen_args
from med_vlm_mlx.server.schemas import ChatRequest
from med_vlm_mlx.utils import load_image


@pytest.mark.parametrize(
    "source",
    [
        "https://example.com/image.png",
        "http://127.0.0.1:8081/private.png",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "/tmp/private.png",
    ],
)
def test_http_image_rejects_server_side_sources(source: str) -> None:
    payload = {
        "model": "medgemma",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": source}}],
            }
        ],
    }
    with pytest.raises(ValidationError, match="base64 data:image URI"):
        ChatRequest.model_validate(payload)


def test_http_image_accepts_inline_data() -> None:
    payload = {
        "model": "medgemma",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,iVBORw0KGgo=",
                    }
                ],
            }
        ],
    }
    assert ChatRequest.model_validate(payload).messages[0].role == "user"


def test_completion_limit_and_greedy_default_override_sampling_checkpoint() -> None:
    request = ChatRequest.model_validate({
        "model": "medgemma-2",
        "messages": [{"role": "user", "content": "Describe."}],
        "max_completion_tokens": 5,
        "n": 1,
    })
    config = SimpleNamespace(temperature=1.0, top_p=0.95, top_k=64, do_sample=True)
    args = build_gen_args(request, SimpleNamespace(config=config))
    assert (args.max_tokens, args.temperature, args.top_p, args.top_k) == (5, 0.0, 1.0, 0)


@pytest.mark.parametrize("options", [
    {"n": 3}, {"stop": ["end"]}, {"max_tokens": 3, "max_completion_tokens": 4},
    {"max_completion_tokens": 0},
])
def test_chat_rejects_unsupported_completion_controls(options: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ChatRequest.model_validate({
            "model": "medgemma",
            "messages": [{"role": "user", "content": "Describe."}],
            **options,
        })


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("role", ["user", "assistant", "system", "tool"])
def test_invalid_images_fail_before_model_loading(role: str, stream: bool) -> None:
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post("/v1/chat/completions", json={
            "model": "medgemma",
            "messages": [{"role": role, "content": [part]}],
            "stream": stream,
        })
    assert response.status_code == 400
    assert ("Only user" if role != "user" else "Failed to load image") in response.text


@pytest.mark.parametrize("field,value", [("top_p", 7), ("top_k", -3), ("temperature", -1)])
def test_invalid_sampling_is_refused(field: str, value: int) -> None:
    with pytest.raises(ValidationError, match=field):
        ChatRequest.model_validate({
            "model": "medgemma",
            "messages": [{"role": "user", "content": "Describe."}],
            field: value,
        })


def test_unload_requires_json_content_type() -> None:
    with TestClient(app, base_url="http://localhost") as client:
        assert client.post("/unload", headers={"Origin": "https://example.org"}).status_code == 415
        assert client.post("/unload", json={}).status_code == 200


@pytest.mark.parametrize("max_tokens", [0, -1])
def test_http_generation_requires_a_positive_token_limit(max_tokens: int) -> None:
    with pytest.raises(ValidationError):
        ChatRequest.model_validate(
            {
                "model": "medgemma",
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": "Describe the image."}],
            }
        )


@pytest.mark.parametrize("max_tokens", [0, -1])
def test_http_generation_validates_default_token_limit(
    monkeypatch: pytest.MonkeyPatch, max_tokens: int
) -> None:
    monkeypatch.setenv("MLX_VLM_MAX_TOKENS", str(max_tokens))
    with pytest.raises(ValidationError, match="max_tokens"):
        ChatRequest.model_validate(
            {
                "model": "medgemma",
                "messages": [{"role": "user", "content": "Describe the image."}],
            }
        )


def test_invalid_inline_image_error_redacts_source() -> None:
    source = "data:image/png;base64,cHJpdmF0ZS1pbWFnZS1ieXRlcw=="
    with pytest.raises(ValueError, match="Failed to load image") as error:
        load_image(source)
    assert source not in "".join(traceback.format_exception(error.value))


def test_browser_origin_cannot_access_loopback_api() -> None:
    with TestClient(app) as client:
        response = client.options(
            "/v1/chat/completions",
            headers={
                "Host": "127.0.0.1:8080",
                "Origin": "https://attacker.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
    assert "access-control-allow-origin" not in response.headers


def test_unauthenticated_server_rejects_host_rebinding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MLX_VLM_SERVER_API_KEY", raising=False)
    with TestClient(app) as client:
        hostile = client.get("/health", headers={"Host": "attacker.example"})
        loopback = client.get("/health", headers={"Host": "127.0.0.1"})
        monkeypatch.setenv("MLX_VLM_SERVER_API_KEY", "secret")
        authenticated = client.get(
            "/health",
            headers={"Host": "api.example", "Authorization": "Bearer secret"},
        )
    assert hostile.status_code == 400
    assert loopback.status_code == 200
    assert authenticated.status_code == 200


def test_non_loopback_bind_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLX_VLM_SERVER_API_KEY", raising=False)
    assert parse_arguments([]).host == "127.0.0.1"
    with pytest.raises(SystemExit) as blocked:
        parse_arguments(["--host", "0.0.0.0"])
    assert blocked.value.code == 2
    assert (
        parse_arguments(["--host", "0.0.0.0", "--api-key", "secret"]).api_key
        == "secret"
    )
    monkeypatch.setenv("MLX_VLM_SERVER_API_KEY", "secret")
    assert parse_arguments(["--host", "::"]).host == "::"


@pytest.mark.parametrize("kind", [[], {}])
def test_malformed_content_type_returns_validation_error(kind: object) -> None:
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "medgemma",
                "messages": [
                    {"role": "user", "content": [{"type": kind, "text": "hello"}]}
                ],
            },
        )
    assert response.status_code == 422


def test_removed_sampling_options_fail_unless_they_change_nothing() -> None:
    """Extra request fields are kept, so ignored sampling options must be refused."""
    payload = {
        "model": "medgemma",
        "messages": [{"role": "user", "content": "Describe the image."}],
    }
    ChatRequest.model_validate(
        {
            **payload,
            "min_p": 0,
            "top_n_sigma": 0,
            "p_less": False,
            "typical_p": 1.0,
            "repetition_penalty": 1,
            "repetition_context_size": 20,
            "presence_penalty": 0.0,
            "frequency_penalty": None,
            "logit_bias": {},
            "user": "client-field",
        }
    )
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post(
            "/v1/chat/completions", json={**payload, "repetition_penalty": 1.3}
        )
    assert response.status_code == 422
    assert "repetition_penalty is unsupported" in response.text


def test_non_ascii_authorization_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLX_VLM_SERVER_API_KEY", "secret")
    with TestClient(app, base_url="http://localhost") as client:
        response = client.get("/v1/models", headers={b"Authorization": b"Bearer \xff"})
    assert response.status_code == 401


@pytest.mark.parametrize(
    "field",
    [
        '"temperature": NaN',
        '"top_p": Infinity',
        '"presence_penalty": NaN',
        '"tool_choice": "\\ud800"',
        '"messages": ' + "[" * 3000 + "]" * 3000,
        '"messages": ' + '[{"content": ' * 900 + "[]" + "}]" * 900,
    ],
    ids=["nan", "infinity", "nan-removed", "surrogate", "lists", "contents"],
)
def test_malformed_values_return_a_validation_error(field: str) -> None:
    body = '{"model": "medgemma", "messages": [{"role": "user", "content": "hi"}], ' + field + "}"
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post(
            "/v1/chat/completions",
            content=body,
            headers={"content-type": "application/json"},
        )
    assert response.status_code == 422
    assert response.json()["detail"]


def test_validation_errors_do_not_repeat_the_image() -> None:
    image = "data:image/png;base64,cHJpdmF0ZS1pbWFnZS1ieXRlcw=="
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": [{"type": "input_image", "image_url": image}]}
                ]
            },
        )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "model"]
    assert image not in response.text


def test_null_options_mean_omitted() -> None:
    names = ("stream", "temperature", "top_p", "top_k", "seed", "max_tokens", "stop")
    payload = {
        "model": "medgemma",
        "messages": [{"role": "user", "content": "Describe the image."}],
    }
    assert ChatRequest.model_validate(
        {**payload, **dict.fromkeys(names)}
    ) == ChatRequest.model_validate(payload)
