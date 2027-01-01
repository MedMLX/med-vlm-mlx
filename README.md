<div align="center">

# MedGemma

Ask questions about medical images through Python, the command line or HTTP.

[![PyPI](https://img.shields.io/pypi/v/med-vlm-mlx)](https://pypi.org/project/med-vlm-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/med-vlm-mlx)](https://pypi.org/project/med-vlm-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/med-vlm-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-MIT-blue)](https://github.com/MedMLX/med-vlm-mlx/blob/v0.6.2/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-MedGemma-yellow)](https://huggingface.co/mlx-community/medgemma-1.5-4b-it-4bit)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/med-vlm-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/med-vlm-mlx/main/docs/example.png" alt="Chest radiograph beside the description MedGemma 1.5 4B generated for it" width="100%"></a>

<sub>MedGemma 1.5 4B output for Mikael Häggström's [chest radiograph](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_%28PA%29_chest_radiograph_%28X-ray%29.jpg), CC0 1.0.</sub>

[Model guide](https://medmlx.org/models/med-vlm-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/mlx-community/medgemma-1.5-4b-it-4bit) · [Original model](https://huggingface.co/google/medgemma-1.5-4b-it)

</div>

| Input | Output |
| :--- | :--- |
| Image + text prompt | Generated text or a MedGemma 2 function call |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| MedGemma 2 E4B | 5.1 GB | 6.6 GB | M5 Max, 671×768 chest radiograph, up to 32 new tokens |
| MedGemma 2 26B-A4B | 15.3 GB | 16.9 GB | M5 Max, same input and token limit |
| MedGemma 1.5 4B | 3.4 GB | 4.5 GB | 1929×2207 chest radiograph, 256 new tokens |
| MedGemma 4B | 3.0 GB | 4.1 GB | 1929×2207 chest radiograph, 256 new tokens |
| MedGemma 27B | 16.9 GB | 18.0 GB | 1929×2207 chest radiograph, 256 new tokens |

Weights and memory use decimal GB. All five checkpoints use MLX quantization.

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "med-vlm-mlx>=0.6.2"
```

Install `"med-vlm-mlx[server]>=0.6.2"` instead to add the HTTP server.

The package imports as `med_vlm_mlx` and registers `medgemma` and `medgemma-2`
directly with MedMLX, so it installs alongside upstream `mlx-vlm` and other
MedMLX runtimes without namespace collisions.

## Run

Download the pinned [MedGemma 1.5 4B](https://huggingface.co/mlx-community/medgemma-1.5-4b-it-4bit) weights, then run:

```bash
uvx --from huggingface_hub hf download mlx-community/medgemma-1.5-4b-it-4bit \
  --revision 762746b7a72b0b68dd8fa3f9aea5dc3980674d23 --local-dir medgemma

med-vlm-mlx generate \
  --model medgemma --image image.png \
  --prompt 'Describe the image.' --max-tokens 128
```

### Weights

| Model | MLX weights | Revision |
| :--- | :--- | :--- |
| MedGemma 2 E4B | [`Xylolabs/medgemma-2-E4B-it-MLX-4bit`](https://huggingface.co/Xylolabs/medgemma-2-E4B-it-MLX-4bit) | `52e7d23baa1176be6a8510e6745a0ab614ff0181` |
| MedGemma 2 26B-A4B | [`Xylolabs/medgemma-2-26B-A4B-it-MLX-4bit`](https://huggingface.co/Xylolabs/medgemma-2-26B-A4B-it-MLX-4bit) | `f2d75e42a340c20e18e514df6bf127be19fd5a46` |
| MedGemma 1.5 4B | [`mlx-community/medgemma-1.5-4b-it-4bit`](https://huggingface.co/mlx-community/medgemma-1.5-4b-it-4bit) | `762746b7a72b0b68dd8fa3f9aea5dc3980674d23` |
| MedGemma 4B (v1) | [`mlx-community/medgemma-4b-it-4bit`](https://huggingface.co/mlx-community/medgemma-4b-it-4bit) | `db10be5ae6bd569e2063c3c74b9b9dfbcbedcad3` |
| MedGemma 27B multimodal | [`mlx-community/medgemma-27b-it-4bit`](https://huggingface.co/mlx-community/medgemma-27b-it-4bit) | `f57d2d648d28950b1bc7abd6e1b7b06aff0e183a` |

These image-text checkpoints are subject to the
[Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms).

### Command line

| Command | Purpose |
| :--- | :--- |
| `med-vlm-mlx generate` | Generate text from a prompt and optional images |
| `med-vlm-mlx convert` | Convert or quantize a Gemma 3 checkpoint to MLX |
| `med-vlm-mlx server` | Serve an OpenAI-compatible HTTP API (`server` extra) |

`python -m med_vlm_mlx {generate,convert,server}` calls the same entry points; add
`--help` for every option. `generate` takes:

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--model` | `mlx-community/medgemma-1.5-4b-it-4bit` | Model folder or Hub ID; `--revision` pins a commit |
| `--image` | | Image paths or URLs; prompts without images also work |
| `--prompt` | | User prompt for one generation |
| `--chat-jsonl` | Off | Read one JSON request per line and write one assistant message per line, reusing weights and caches until EOF |
| `--system` | | System prompt |
| `--max-tokens` | 2048 | Generation limit |
| `--temperature` | 0 (greedy) | Sampling temperature |
| `--top-p`, `--top-k` | | Sampling cutoffs |
| `--seed` | 0 | Random seed |
| `--prefill-step-size` | | Prefill chunk size |
| `--verbose` | | Streams the text with token timings |

### Python API

```python
from med_vlm_mlx import Session

with Session("medgemma", local_files_only=True) as session:
    reply = session.generate("Describe this image.", image="image.png", max_tokens=128)
    print(reply.text)
```

- `Session.generate` returns a `GenerationResult`. Read the answer from
  `reply.text`. Prefix reuse defaults to `False` for `generate` and `True`
  for `chat`. Set `reuse_cache` on the call to change it.
- `Session` selects Metal automatically, reuses the KV prefix cache and vision
  feature cache across `session.chat(...)` turns (returning `ChatResult` with
  `.message`, `.text`, `.tool_calls`, and token/memory metrics), and releases MLX
  memory on exit.
- The [Python API reference](https://github.com/MedMLX/med-vlm-mlx/blob/main/docs/api.md) lists every
  argument of `Session` and of `load`, `apply_chat_template`, `generate`,
  `stream_generate` and `chat`, which import directly from `med_vlm_mlx`.
- `load` takes a local folder, or a Hub ID with `revision`. With `local_files_only=True`
  (and an optional `cache_dir`) it uses only the Hugging Face cache and raises instead of
  downloading.
- `stream_generate` takes the same arguments and yields `GenerationResult` text segments;
  the prompt cache is saved before the final result, which has `finish_reason` and
  `token_ids`, including the stop token.

### MedGemma 2 tool calls

Download a checkpoint into the `medgemma2` folder used in the examples. For
26B-A4B, substitute its Hub ID and revision from the weights table.

```bash
uvx --from huggingface_hub hf download Xylolabs/medgemma-2-E4B-it-MLX-4bit \
  --revision 52e7d23baa1176be6a8510e6745a0ab614ff0181 --local-dir medgemma2
```

Load the checkpoint once with `Session` (or `load` + `chat`). The application
receives a function name and JSON arguments, executes the declared function,
and sends its result with the call ID.

```python
import json
from PIL import Image
from med_vlm_mlx import Session

images = ["image.png"]
tools = [{"type": "function", "function": {
    "name": "read_header", "description": "Read the image dimensions in pixels.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}}]
messages = [{"role": "user", "content": "Use the header to give the exact width and height."}]

with Session("medgemma2", local_files_only=True) as session:
    first = session.chat(messages, tools=tools, tool_choice="required", image=images)
    call, = first.tool_calls
    with Image.open(images[0]) as source:
        result = {"width": source.width, "height": source.height}
    messages.extend([first.message, {"role": "tool", "tool_call_id": call["id"],
                                     "content": json.dumps(result)}])
    print(session.chat(messages, tools=tools, image=images).text)
```

`tool_choice="auto"` lets the model answer or request tools, `"required"`
constrains generation to one declared call, and `"none"` answers directly without
calling tools. Tool parameters use inline JSON schemas. Each call must receive a
result before the conversation continues.

Images passed through `image=` appear before the first user prompt in the unreleased
development version; 0.6.2 attaches them to the last one. To place an
image on a later turn or after text, include a `{"type": "image"}` part for each
image in the message content and supply the images in that order.

For a resident CLI session, run
`med-vlm-mlx generate --model medgemma2 --image image.png --chat-jsonl`.
Send a JSON object containing `messages` (and optional `tools`, `tool_choice`,
`image`, and `max_tokens`) on each line. In the unreleased development version, an
invalid request or truncated answer produces a JSON object with an `error` field and
the session continues; in 0.6.2 an invalid request ends the session. The HTTP endpoint accepts the same fields
plus `model`. Use the same model ID on both requests and include the image as a
base64 content part on its original user turn. Tool requests use non-streaming
chat completions.

To test all three interfaces, set `MEDGEMMA2_E4B_WEIGHTS` and
`MEDGEMMA2_26B_WEIGHTS` to their local checkpoint directories and run
`uv run pytest -q tests/medical/test_medgemma2.py` on Apple silicon.

### HTTP server

The server needs the `server` extra (FastAPI and Uvicorn).

```bash
uv pip install "med-vlm-mlx[server]>=0.6.2"
med-vlm-mlx server --host 127.0.0.1 --port 8080 --model medgemma

curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"medgemma","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":16}'
```

The server binds 127.0.0.1:8080 by default; schemas are at `/docs` while it runs.
Chat uses greedy decoding by default. Limit the answer with `max_tokens`, and send
images only in user messages. The unreleased development version also accepts
`max_completion_tokens` in its place and rejects `n` above 1 and custom `stop`
sequences; 0.6.2 ignores all three fields.
To unload a model, send `POST /unload` with `Content-Type: application/json`.

| Endpoint | Purpose |
| :--- | :--- |
| `/v1/chat/completions` | Chat completions |
| `/v1/models` | Available models |
| `/health` | Health check |
| `/metrics` | Metrics |
| `/v1/settings` | Runtime settings |

- `--api-key` requires a bearer token for inference and management requests, and is
  required when binding outside loopback.
- `--model-dir` adds folders to search for models.
- A request's `model` field names any local folder or Hub ID for the server to load,
  so share the key only with trusted clients.
- Images use a base64 `data:image/...` URI in an `image_url` content part next to the
  text.
- A resident Metal worker takes requests from a queue. The unreleased development
  version serves them one at a time; 0.6.2 batches Gemma 3 requests whose settings match.

### Inputs and limitations

- Inputs are text and images. Function calling is available on MedGemma 2.
- The loader supports Gemma 3 and Gemma 4 checkpoints. Checkpoint Python code (`model_file`)
  and external speculative drafters are refused.
- Inference only, on Metal: no training or adapters.
- In the unreleased development version, a prefill chunk that would end inside an
  image extends to the end of that image, because an image's tokens attend to each other in both directions, so
  chunks with images can exceed `--prefill-step-size`.
- Clinical accuracy has not been evaluated.

## Use with MedMLX

The `vlm` extra registers `medgemma` (versions 1 and
1.5) and `medgemma-2` (E4B and 26B-A4B) natively through Python, CLI, and the
[MedMLX MCP server](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md). Both
require a local checkpoint folder as `weights_path` and support `medmlx` cohort
runs. Check `model_type` in the folder's `config.json`. Use `medgemma` for
`gemma3` and `medgemma-2` for `gemma4`.

For the CLI and MCP server, install the `vlm` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[vlm,mcp]>=0.17.0"
medmlx doctor medgemma-2
medmlx describe medgemma-2
```

Use the local Gemma 4 checkpoint from the tool call example. Read the generated text in `outputs/cli-report/report.json`.

```sh
medmlx run medgemma-2 image_path=image.png weights_path=medgemma2 \
  'prompt=Describe the image.' output_dir=outputs/cli-report
```

## License

MIT, with Apache-2.0 adaptations. See [LICENSE](https://github.com/MedMLX/med-vlm-mlx/blob/v0.6.2/LICENSE) and [third-party notices](https://github.com/MedMLX/med-vlm-mlx/blob/v0.6.2/THIRD_PARTY_NOTICES.md). MedGemma weights are subject to the [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms).
