# MedGemma Python API (`med_vlm_mlx`)

`Session` loads a checkpoint once and is the simplest way to generate or chat. `load`,
`generate`, `stream_generate` and `chat` are the functions it uses.

## Session

Load the model once and describe several images:

```python
from med_vlm_mlx import Session

with Session("medgemma", local_files_only=True) as session:
    for path in ["image1.png", "image2.png"]:
        reply = session.generate("Describe this image.", image=path, max_tokens=128)
        print(path, reply.text)
```

`"medgemma"` is a local checkpoint folder. To download one instead, pass its Hugging Face
ID and leave out `local_files_only`.

### `Session`

```python
Session(
    path_or_hf_repo: str | Path,
    *,
    revision: str | None = None,
    strict: bool = True,
    local_files_only: bool = False,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
    vision_cache_size: int = 16,
)
```

Keep a loaded MedGemma 1/1.5/2 checkpoint resident across turns or cases.

Ensures Metal is selected on construction, reuses vision features and the decoder KV prefix cache across multi-turn conversations, and releases model references and MLX buffers on `close` or context exit.

### `Session.generate`

```python
Session.generate(
    prompt: str,
    *,
    image: ImageSource | Sequence[ImageSource] | None = None,
    system: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    prefill_step_size: int | None = None,
    reuse_cache: bool = False,
) -> GenerationResult
```

Answer one prompt, with or without images.

**Arguments**

- `prompt`: User prompt; the chat template is applied for you.
- `image`: One image or several, each a path, URL or PIL image.
- `system`: Optional system prompt.
- `max_tokens`: Longest reply in tokens.
- `temperature`: Sampling temperature; 0 picks the most likely token.
- `top_p`: Keep the smallest token set whose probability reaches this value; 1 keeps all.
- `top_k`: Sample from this many top tokens; 0 turns the limit off.
- `prefill_step_size`: Prompt tokens to process per step; smaller uses less memory.
- `reuse_cache`: Keep the prompt's KV cache for the next call that shares its start.

**Returns:** The result, with the reply in `text`.

### `Session.chat`

```python
Session.chat(
    messages: list[JSONObject],
    *,
    tools: list[JSONObject] | None = None,
    tool_choice: str = 'auto',
    image: ImageSource | Sequence[ImageSource] | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    prefill_step_size: int | None = None,
    reuse_cache: bool = True,
) -> ChatResult
```

Run one chat or tool-calling turn, reusing prefix KV and image caches.

For reproducible comparisons, set `reuse_cache=False` and keep `prefill_step_size` fixed.
Reusing a prefix changes how tokens are grouped during prefill. With quantized weights,
small rounding differences can change which token wins a close decision even at
`temperature=0`.

**Arguments**

- `messages`: The conversation so far as `{"role", "content"}` objects.
- `tools`: Function schemas the model may call (MedGemma 2 only).
- `tool_choice`: `"auto"`, `"required"` (exactly one call) or `"none"`.
- `image`: Images in marker order, or before the first user prompt if unmarked.
- `max_tokens`: Longest reply in tokens.
- `temperature`: Sampling temperature; 0 picks the most likely token.
- `top_p`: Keep the smallest token set whose probability reaches this value; 1 keeps all.
- `top_k`: Sample from this many top tokens; 0 turns the limit off.
- `prefill_step_size`: Prompt tokens to process per step; smaller uses less memory.
- `reuse_cache`: Reuse the KV cache of the previous turn.

**Returns:** The turn, with the assistant message in `message`, its text in `text` and any calls in `tool_calls`.

## Load and generate

Print the reply as it is generated:

```python
from med_vlm_mlx import apply_chat_template, load, stream_generate

model, processor = load("medgemma", local_files_only=True)
prompt = apply_chat_template(processor, model.config, "Describe this image.", num_images=1)
for part in stream_generate(model, processor, prompt, image="image1.png", max_tokens=128):
    print(part.text, end="", flush=True)
```

### `load`

```python
load(
    path_or_hf_repo: str,
    lazy: bool = False,
    revision: str | None = None,
    strict: bool = True,
    **kwargs: object,
) -> tuple[nn.Module, ProcessorMixin]
```

Load the model and tokenizer from a given path or a huggingface repository.

**Arguments**

- `path_or_hf_repo`: The path or the huggingface repository to load the model from.
- `lazy`: If False eval the model parameters to make sure they are loaded in memory before returning, otherwise they will be loaded when needed. Default: `False`
- `revision`: A revision id which can be a branch name, a tag, or a commit hash. Default: `None`.
- `strict`: Whether or not to raise an exception if weights don't match. Default: `True`.
- `**kwargs`: Checkpoint options: `cache_dir`, `force_download`, `local_files_only`, `token`, and `quantize_activations` (convert QuantizedLinear layers to QQLinear layers for activation quantization; only supported for models quantized with 'nvfp4' or 'mxfp8' modes). `trust_remote_code` must be absent or false.

**Returns:** Tuple[nn.Module, ProcessorMixin]: The loaded model and its native image/text processor.

**Raises**

- `FileNotFoundError`: If config file or safetensors are not found.
- `ValueError`: If the architecture is unsupported, a weight file is damaged, the checkpoint requests Python code (`model_file` or `trust_remote_code`), or an option is malformed.

### `generate`

```python
generate(
    model: GenerationModelLike,
    processor: ProcessorLike | TokenizerLike | PreTrainedTokenizer,
    prompt: str,
    image: ImageSource | list[ImageSource] | list[str] | None = None,
    verbose: bool = False,
    **kwargs: Unpack[GenerateTextKwargs],
) -> GenerationResult
```

Generate text and return the accumulated response and generation metadata.

**Arguments**

- `model`: The model used by the selected generation path.
- `processor`: The media processor or tokenizer for the model.
- `prompt`: The text prompt.
- `image`: Optional image input or inputs.
- `verbose`: Print the prompt, generated text and timing information.
- `**kwargs`: Options declared by `GenerateTextKwargs`. The autoregressive path defaults to 2048 output tokens when `max_tokens` is omitted; generation uses the autoregressive medical path.

### `stream_generate`

```python
stream_generate(
    model: GenerationModelLike,
    processor: ProcessorLike | TokenizerLike | PreTrainedTokenizer,
    prompt: str,
    image: ImageSource | list[ImageSource] | list[str] | None = None,
    **kwargs: Unpack[StreamGenerateKwargs],
) -> Generator[GenerationResult]
```

A generator producing text based on the given prompt from the model.

**Arguments**

- `model`: The model to use for generation.
- `processor`: The tokenizer/processor.
- `prompt`: The input prompt text.
- `image`: Optional image input or inputs accepted by the processor.
- `prefill_step_size`: Number of tokens to process per prefill step when the model permits chunked prefill. Gemma extends cuts to keep each bidirectional image block complete.
- `kwargs`: Generation, media, and cache options declared by `StreamGenerateKwargs`; remaining step options go to `generate_step`.

**Yields:** GenerationResult: Incremental text segments and generation statistics. Concatenate `text` from all yielded results for the complete output. The final result carries `finish_reason` and the generated `token_ids`; the latter includes the stop token when generation stops on one.

When `prompt_cache_state` is given, it is updated with the full token ids and KV cache before the final result is yielded, so a consumer may stop at `finish_reason` without exhausting the generator. A generation that is closed or fails before its final result publishes nothing, and a state whose cache that generation had taken for reuse is emptied rather than left holding a cache that no longer matches its token ids. The MLX buffer cache is cleared however the generator ends.

### `chat`

```python
chat(
    model: object,
    processor: object,
    messages: list[JSONObject],
    *,
    tools: list[JSONObject] | None = None,
    tool_choice: str = 'auto',
    image: ImageSource | Sequence[ImageSource] | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    prefill_step_size: int | None = None,
    prompt_cache_state: PromptCacheState | None = None,
    vision_cache: VisionFeatureCache | None = None,
) -> JSONObject
```

Return one assistant message for MedGemma 1/1.5 or MedGemma 2.

Supports plain multi-turn chat on both Gemma 3 and Gemma 4 checkpoints, and schema-validated function calling on MedGemma 2 (Gemma 4) when `tools` are supplied. Pass `prompt_cache_state` and `vision_cache` (or use `Session`) to reuse KV and image features across turns.

### `apply_chat_template`

```python
apply_chat_template(
    processor: object,
    config: BaseModelConfig | JSONObject | GenerationConfigLike,
    prompt: str | JSONObject | list[JSONValue] | list[JSONObject],
    add_generation_prompt: bool = True,
    return_messages: bool = False,
    num_images: int = 0,
    **kwargs: JSONValue,
) -> list[JSONObject] | ChatTemplateOutput
```

Render medical messages with native Gemma image tokens.

When no message contains an image marker, images precede the first user prompt. To choose another order or attach an image to a later turn, include a `{"type": "image"}` part for each image and supply the images in that order. Gemma 4 also accepts tool turns. Rendering requires a chat template.

## Convert and run

### `convert`

```python
convert(
    hf_path: str,
    mlx_path: str = 'mlx_model',
    quantize: bool = False,
    q_group_size: int | None = 64,
    q_bits: int | None = 4,
    q_mode: str = 'affine',
    dtype: str | None = None,
    revision: str | None = None,
    dequantize: bool = False,
    quant_predicate: str | None = None,
)
```

Convert a supported checkpoint to an MLX directory, optionally quantizing.

Loads `hf_path` lazily without running checkpoint code, optionally casts floating parameters, quantizes or dequantizes, and writes the weights, config, processor files and the source `*.py`/`*.json` files and subfolders to `mlx_path`. Vision, projector and similar multimodal modules are never quantized.

**Arguments**

- `hf_path`: Local model directory or Hugging Face model ID.
- `mlx_path`: Output directory separate from the source tree.
- `quantize`: Quantize the weights; mutually exclusive with `dequantize`.
- `q_group_size`: Quantization group size; `None` selects the default for `q_mode`.
- `q_bits`: Bits per weight; `None` selects the default for `q_mode`.
- `q_mode`: MLX quantization mode (`affine`, `mxfp4`, `nvfp4` or `mxfp8` on the command line).
- `dtype`: Cast floating parameters to this dtype; defaults to the checkpoint's declared dtype.
- `revision`: Hub revision when `hf_path` is a Hub ID.
- `dequantize`: Restore floating-point weights and remove quantization metadata from the saved configuration.
- `quant_predicate`: Name of a mixed-bit recipe such as `mixed_4_6`.

**Raises**

- `ValueError`: If the source and output trees overlap, both `quantize` and `dequantize` are set, the model type is unsupported, or the recipe is invalid.

### `run`

```python
run(
    *,
    model: ModelId,
    image_path: PathLike,
    prompt: str,
    output_dir: PathLike,
    weights_path: PathLike,
    max_new_tokens: int = 2000,
    overwrite: bool = False,
    reuse_cache: bool = False,
) -> RunResult
```

Generate a JSON report from one local PNG or JPEG using a local MedGemma checkpoint.

Decoding is greedy (temperature 0) with a 64-token prefill chunk on Metal. Download the weights ahead of time and pass their folder as `weights_path`. Check `finish_reason` in the result details or `report.json` before using the text. A value of `"length"` means the report reached the token limit and may be incomplete.

**Arguments**

- `model`: `"medgemma"` (Gemma 3) or `"medgemma-2"` (Gemma 4); filled by MedMLX.
- `image_path`: Existing local PNG or JPEG file.
- `prompt`: Question or instruction for the image, up to 16384 characters.
- `output_dir`: Directory for `report.json`, outside `weights_path`.
- `weights_path`: Local MLX safetensors checkpoint directory matching the model family.
- `max_new_tokens`: Maximum generated tokens, from 1 to 2048 (default 2000).
- `overwrite`: Replace an existing `report.json` atomically when true.
- `reuse_cache`: Reuse vision and prompt KV caches across repeated prompts on the same image when running through a persistent `MedGemmaModel` (default `False`).

**Returns:** `{"outputs": {"report"}, "artifacts": {"report"}, "details": ...}` pointing to the written `report.json`.

### `load_model`

```python
load_model(
    *,
    model: ModelId,
    weights_path: PathLike,
    reuse_cache: bool = False,
) -> MedGemmaModel
```

Load MedGemma once for a MedMLX cohort or sequential local runs.
