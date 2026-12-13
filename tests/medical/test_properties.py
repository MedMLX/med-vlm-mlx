"""Property-based tests covering recent regressions and live cache/sampler/attention invariants."""

from __future__ import annotations

import base64
import json
import tempfile
import traceback
from collections.abc import Generator
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st
from mlx.utils import tree_flatten
from pydantic import ValidationError

from med_vlm_mlx.contracts import (
    JSONObject,
    NumericArray,
    array_int_list,
    evaluate,
    parse_int,
    save_safetensors,
)
from med_vlm_mlx.generate.ar import generate_step, normalize_resize_shape
from med_vlm_mlx.generate.common import GenerationResult, PromptCacheState
from med_vlm_mlx.generate.dispatch import stream_generate
from med_vlm_mlx.generate.types import StopCriteria
from med_vlm_mlx.models.cache import BatchRotatingKVCache, RotatingKVCache
from med_vlm_mlx.models.gemma3 import Model as GemmaModel
from med_vlm_mlx.models.gemma3 import ModelConfig as GemmaConfig
from med_vlm_mlx.models.gemma3 import TextConfig, VisionConfig
from med_vlm_mlx.models.gemma3.attention import (
    cached_attention_mask,
    image_attention_mask,
    image_attention_metadata,
)
from med_vlm_mlx.models.gemma3.language import Attention
from med_vlm_mlx.models.gemma3.vision import SigLipVisionModel
from med_vlm_mlx.models.protocols import require_generation_model
from med_vlm_mlx.sample_utils import apply_min_p, apply_top_p
from med_vlm_mlx.server.app import app
from med_vlm_mlx.server.cli import parse_arguments
from med_vlm_mlx.server.request_normalization import build_gen_args
from med_vlm_mlx.server.schemas import ChatRequest
from med_vlm_mlx.tokenizer_utils import NaiveStreamingDetokenizer
from med_vlm_mlx.utils import (
    StoppingCriteria,
    ThinkingBudgetCriteria,
    load_image,
    load_model,
    save_weights,
)


def _host(array: object) -> NumericArray:
    return cast(NumericArray, np.array(array))


def _tiny_checkpoint_config() -> JSONObject:
    shared: JSONObject = {
        "model_type": "gemma3",
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
    }
    text: JSONObject = {
        **shared,
        "vocab_size": 64,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "rms_norm_eps": 1e-6,
        "query_pre_attn_scalar": 8,
        "mm_tokens_per_image": 4,
    }
    vision: JSONObject = {**shared, "image_size": 4, "patch_size": 2}
    return {
        "model_type": "gemma3",
        "text_config": text,
        "vision_config": vision,
        "image_token_index": 63,
    }


def _tiny_gemma_model(*, sliding_window: int = 32) -> GemmaModel:
    cfg = GemmaConfig(
        text_config=TextConfig(
            model_type="gemma3",
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=64,
            sliding_window=sliding_window,
            sliding_window_pattern=2,
            query_pre_attn_scalar=8,
            max_position_embeddings=128,
            mm_tokens_per_image=4,
        ),
        vision_config=VisionConfig(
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
    model = GemmaModel(cfg)
    model.eval()
    evaluate(model.parameters())
    return model


# ---------------------------------------------------------------------------
# Git-log fixes 1 & 2 (0420dfa / 7a9b1e7): stale shard index & loose weights
# ---------------------------------------------------------------------------


@settings(max_examples=12, deadline=None)
@given(
    num_loose=st.integers(min_value=1, max_value=3),
    drop_index=st.integers(min_value=0, max_value=100),
    dup_index=st.integers(min_value=0, max_value=100),
)
def test_prop_stale_shard_index_loose_incomplete_and_duplicate(
    num_loose: int, drop_index: int, dup_index: int
) -> None:
    config = _tiny_checkpoint_config()
    model = GemmaModel(GemmaConfig.from_dict(config))
    weights = dict(tree_flatten(model.parameters()))
    names = list(weights)
    stale = {
        key: f"model-{idx % 2 + 1:05d}-of-00002.safetensors"
        for idx, key in enumerate(names)
    }

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # Complete disjoint partition across loose files + stale index loads cleanly.
        complete_dir = root / "complete"
        complete_dir.mkdir()
        (complete_dir / "config.json").write_text(json.dumps(config))
        (complete_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": stale})
        )
        buckets: list[dict[str, mx.array]] = [{} for _ in range(num_loose)]
        for idx, name in enumerate(names):
            buckets[idx % num_loose][name] = weights[name]
        for idx, bucket in enumerate(buckets):
            save_safetensors(str(complete_dir / f"loose-{idx}.safetensors"), bucket)
        restored = dict(tree_flatten(load_model(complete_dir).parameters()))
        assert restored.keys() == weights.keys()

        # Omitting any non-tied declared tensor must be rejected.
        droppable = [n for n in names if n != "language_model.lm_head.weight"]
        incomplete_dir = root / "incomplete"
        incomplete_dir.mkdir()
        (incomplete_dir / "config.json").write_text(json.dumps(config))
        (incomplete_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": stale})
        )
        omitted = droppable[drop_index % len(droppable)]
        save_safetensors(
            str(incomplete_dir / "loose.safetensors"),
            {k: v for k, v in weights.items() if k != omitted},
        )
        with pytest.raises(ValueError):
            load_model(incomplete_dir)

        # Duplicating any tensor across loose files must be rejected.
        dup_dir = root / "duplicate"
        dup_dir.mkdir()
        (dup_dir / "config.json").write_text(json.dumps(config))
        (dup_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": stale})
        )
        dup_key = names[dup_index % len(names)]
        save_safetensors(str(dup_dir / "a.safetensors"), weights)
        save_safetensors(str(dup_dir / "b.safetensors"), {dup_key: weights[dup_key]})
        with pytest.raises(ValueError):
            load_model(dup_dir)


# ---------------------------------------------------------------------------
# Git-log fix 3 (df45d1f): resize_shape validation & chat request forwarding
# ---------------------------------------------------------------------------


@settings(max_examples=30, deadline=None)
@given(
    w=st.integers(min_value=1, max_value=4096),
    h=st.integers(min_value=1, max_value=4096),
    single=st.booleans(),
)
def test_prop_resize_shape_preserved_as_width_height(
    w: int, h: int, single: bool
) -> None:
    raw = [w] if single else [w, h]
    expected = (w, w) if single else (w, h)
    assert normalize_resize_shape(raw) == expected
    req = ChatRequest.model_validate(
        {
            "model": "medgemma",
            "resize_shape": raw,
            "messages": [{"role": "user", "content": "Inspect."}],
        }
    )
    assert req.resize_shape == expected
    args = build_gen_args(req, "Inspect.")
    assert args.resize_shape == expected


@settings(max_examples=20, deadline=None)
@given(
    bad=st.one_of(
        st.booleans(),
        st.text(min_size=1, max_size=8),
        st.lists(st.booleans(), min_size=1, max_size=2),
        st.lists(st.integers(min_value=1, max_value=100), min_size=3, max_size=5),
    )
)
def test_prop_resize_shape_rejects_invalid_inputs(bad: object) -> None:
    with pytest.raises(ValueError):
        normalize_resize_shape(bad)


# ---------------------------------------------------------------------------
# Git-log fix 4 (f688684): stream_generate saves prompt cache before final yield
# ---------------------------------------------------------------------------


@settings(max_examples=8, deadline=None)
@given(max_tokens=st.integers(min_value=1, max_value=5))
def test_prop_stream_generate_publishes_cache_before_final_yield(
    max_tokens: int,
) -> None:
    model = require_generation_model(_tiny_gemma_model())

    class _Tokenizer:
        vocab = {str(index): index for index in range(64)}
        stopping_criteria: StopCriteria = StoppingCriteria([])
        thinking_budget_criteria: ThinkingBudgetCriteria | None = None

        def decode(self, token_ids: list[int]) -> str:
            return " ".join(str(token) for token in token_ids)

        @property
        def detokenizer(self) -> NaiveStreamingDetokenizer:
            return NaiveStreamingDetokenizer(self)

    prompt_ids = mx.array([[2, 4, 6, 8]])
    state = PromptCacheState()

    def run(ids: mx.array) -> Generator[GenerationResult]:
        return stream_generate(
            model,
            _Tokenizer(),
            "",
            input_ids=ids,
            prompt_cache_state=state,
            max_tokens=max_tokens,
            temperature=0,
        )

    generated: list[int] = []
    for part in run(prompt_ids):
        if part.finish_reason is not None:
            generated = part.token_ids or []
            break

    assert len(generated) >= 1
    assert state.cache is not None
    assert state.token_ids == array_int_list(prompt_ids.flatten()) + generated

    longer = mx.concatenate([prompt_ids, mx.array([[5]])], axis=1)
    interrupted = run(longer)
    assert next(interrupted).cached_tokens > 0
    interrupted.close()
    assert state.cache is None and state.token_ids is None


# ---------------------------------------------------------------------------
# Git-log fix 5 (08d8fed): max_tokens validation
# ---------------------------------------------------------------------------


@settings(max_examples=25, deadline=None)
@given(
    bad_step=st.one_of(
        st.integers(max_value=-1),
        st.booleans(),
        st.floats(
            min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
        ),
    )
)
def test_prop_generate_step_rejects_invalid_max_tokens(
    bad_step: int | bool | float,
) -> None:
    model = require_generation_model(_tiny_gemma_model())
    with pytest.raises(ValueError, match="max_tokens"):
        next(
            generate_step(
                mx.array([[2, 4, 6]]),
                model,
                None,
                None,
                max_tokens=cast(int, bad_step),
            )
        )


@settings(max_examples=20, deadline=None)
@given(bad_http=st.integers(max_value=0))
def test_prop_http_rejects_nonpositive_max_tokens(bad_http: int) -> None:
    with pytest.raises(ValidationError):
        ChatRequest.model_validate(
            {
                "model": "medgemma",
                "max_tokens": bad_http,
                "messages": [{"role": "user", "content": "Describe."}],
            }
        )


# ---------------------------------------------------------------------------
# Git-log fix 6 (e893f74): invalid shard indexes & malformed HTTP inputs
# ---------------------------------------------------------------------------


@settings(max_examples=12, deadline=None)
@given(
    rel_escape=st.text(
        alphabet=st.characters(min_codepoint=97, max_codepoint=122),
        min_size=1,
        max_size=8,
    )
)
def test_prop_invalid_shard_index_rejected(rel_escape: str) -> None:
    config = _tiny_checkpoint_config()
    model = GemmaModel(GemmaConfig.from_dict(config))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "model"
        folder.mkdir()
        save_weights(folder, model)
        (folder / "config.json").write_text(json.dumps(config))
        bad_payloads: list[object] = [
            {"weight_map": {}},
            {"weight_map": {"w": 123}},
            {"weight_map": {"w": f"../{rel_escape}.safetensors"}},
            {"weight_map": {"w": f"/{rel_escape}.safetensors"}},
        ]
        for payload in bad_payloads:
            (folder / "model.safetensors.index.json").write_text(json.dumps(payload))
            with pytest.raises(ValueError):
                load_model(folder)


@settings(max_examples=15, deadline=None)
@given(
    bad_type=st.one_of(
        st.integers(),
        st.lists(st.text(max_size=4), max_size=2),
        st.dictionaries(st.text(max_size=4), st.integers(), max_size=2),
    )
)
def test_prop_malformed_http_content_type_rejected(bad_type: object) -> None:
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "medgemma",
                "messages": [
                    {"role": "user", "content": [{"type": bad_type, "text": "hi"}]}
                ],
            },
        )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Git-log fix 7 (25a7558): SigLIP post_layernorm honors configured layer_norm_eps
# ---------------------------------------------------------------------------


@settings(max_examples=15, deadline=None)
@given(
    eps=st.floats(
        min_value=1e-8, max_value=1e-2, allow_nan=False, allow_infinity=False
    ),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_prop_siglip_post_norm_uses_configured_eps(eps: float, seed: int) -> None:
    cfg = VisionConfig(
        model_type="siglip_vision_model",
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=4,
        patch_size=2,
        layer_norm_eps=eps,
    )
    vision = SigLipVisionModel(cfg)
    assert vision.post_layernorm.eps == pytest.approx(eps)
    mx.random.seed(seed)
    x = mx.random.normal((1, 4, 4, 3))
    out, _, _ = vision(x)
    # Recompute post_layernorm directly from last encoder hidden state.
    emb = vision.embeddings(x)
    enc, _ = vision.encoder(emb)
    ref = nn.LayerNorm(16, eps=eps)(enc)
    ref_weight = vision.post_layernorm.weight
    ref_bias = vision.post_layernorm.bias
    assert ref_weight is not None and ref_bias is not None
    expected = mx.fast.layer_norm(enc, ref_weight, ref_bias, eps)
    evaluate(out, expected, ref)
    np.testing.assert_allclose(_host(out), _host(expected), atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# Git-log fixes 8 & 9 (9f56d92 / 4cc98f5): HTTP SSRF & load_image redaction
# ---------------------------------------------------------------------------


@settings(max_examples=25, deadline=None)
@given(
    host=st.text(
        alphabet=st.characters(min_codepoint=97, max_codepoint=122),
        min_size=1,
        max_size=12,
    ),
    scheme=st.sampled_from(["http://", "https://", "file:///"]),
)
def test_prop_http_image_rejects_remote_and_file_uris(host: str, scheme: str) -> None:
    source = f"{scheme}{host}/secret.png"
    with pytest.raises(ValidationError, match="base64 data:image URI"):
        ChatRequest.model_validate(
            {
                "model": "medgemma",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": source}}
                        ],
                    }
                ],
            }
        )


@settings(max_examples=20, deadline=None)
@given(raw=st.binary(min_size=4, max_size=32))
def test_prop_load_image_redacts_source_from_errors(raw: bytes) -> None:
    # Avoid valid PNG/JPEG magic headers by prefixing invalid bytes.
    payload = b"INVALID_HDR_" + raw
    b64 = base64.b64encode(payload).decode("ascii")
    source = f"data:image/png;base64,{b64}"
    with pytest.raises(ValueError, match="Failed to load image") as exc:
        load_image(source)
    formatted = "".join(traceback.format_exception(exc.value))
    assert b64 not in formatted
    assert source not in formatted


@pytest.mark.parametrize("mode", ["I;16", "I", "F"])
def test_load_image_rejects_pixels_wider_than_8_bits(mode: str) -> None:
    # convert("RGB") would clip these to 0-255 and give the model a white image.
    from PIL import Image

    ramp = np.linspace(0, 4095, 64 * 64, dtype=np.float64).reshape(64, 64)
    image = Image.fromarray(ramp.astype(np.uint16)).convert(mode)
    with pytest.raises(ValueError, match="8-bit"):
        load_image(image)


@pytest.mark.parametrize("orientation", [1, 6])
def test_load_rgb_image_preserves_orientation_and_ownership(orientation: int) -> None:
    from PIL import Image

    pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    image = Image.fromarray(pixels)
    image.getexif()[274] = orientation
    result = load_image(image)
    expected = np.rot90(pixels, k=-1) if orientation == 6 else pixels
    np.testing.assert_array_equal(np.asarray(result, dtype=np.uint8), expected)
    result.putpixel((0, 0), (255, 255, 255))
    np.testing.assert_array_equal(np.asarray(image, dtype=np.uint8), pixels)


def test_non_loopback_bind_requires_api_key_property_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MLX_VLM_SERVER_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        parse_arguments(["--host", "0.0.0.0"])


# ---------------------------------------------------------------------------
# Live Bug 1: BatchRotatingKVCache & RotatingKVCache extend / trim invariants
# ---------------------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(
    max_size=st.integers(min_value=2, max_value=8),
    pad1=st.integers(min_value=0, max_value=3),
    pad2=st.integers(min_value=0, max_value=3),
    steps1=st.integers(min_value=5, max_value=12),
    steps2_concat=st.integers(min_value=1, max_value=10),
)
def test_prop_batch_rotating_cache_rotate_and_extend_masks_padding(
    max_size: int, pad1: int, pad2: int, steps1: int, steps2_concat: int
) -> None:
    # Ensure c1 rotates at least twice when steps1 >= max_size + 2.
    total_steps1 = max(steps1, max_size + 2)
    c1 = BatchRotatingKVCache(max_size=max_size, left_padding=[pad1])
    for i in range(total_steps1):
        k = mx.full((1, 1, 1, 4), float(i + 1))
        v = mx.full((1, 1, 1, 4), float(i + 1))
        c1.update_and_fetch(k, v)
    assert parse_int(mx.min(c1.left_padding).item()) >= 0

    c2 = BatchRotatingKVCache(max_size=max_size, left_padding=[pad2])
    c2.update_and_fetch(
        mx.ones((1, 1, steps2_concat, 4)), mx.ones((1, 1, steps2_concat, 4))
    )

    c1.extend(c2)
    assert parse_int(mx.min(c1.left_padding).item()) >= 0

    # Any zero-padding prepended on extend must remain masked in make_mask.
    mask = c1.make_mask(1, window_size=max_size, return_array=True)
    assert isinstance(mask, mx.array)
    if c1.keys is not None and not c1.rotated:
        # Check every column strictly before left_padding[row] is False (masked).
        lp = array_int_list(c1.left_padding)
        mask_np = _host(mask)
        for row_idx, pad_count in enumerate(lp):
            visible_limit = min(pad_count, mask_np.shape[-1])
            if visible_limit > 0 and c1.position <= max_size:
                # Before the next rotation trims excess columns, leading pad slots
                # that survive trimming must be masked False.
                trim_amount = max(0, c1.position - max_size)
                surviving_pad = max(0, pad_count - trim_amount)
                if surviving_pad > 0:
                    # Slot 0 of the rotated buffer will be overwritten; indices [1..surviving_pad)
                    # in rolled mask correspond to surviving leading padding.
                    for j in range(1, min(surviving_pad, mask_np.shape[-1])):
                        assert not bool(mask_np[row_idx, 0, 0, j])


@settings(max_examples=40, deadline=None)
@given(
    max_size=st.integers(min_value=2, max_value=8),
    steps=st.integers(min_value=0, max_value=16),
    trim_n=st.integers(min_value=-5, max_value=20),
)
def test_prop_rotating_caches_trim_never_negative(
    max_size: int, steps: int, trim_n: int
) -> None:
    rc = RotatingKVCache(max_size=max_size, keep=0)
    brc = BatchRotatingKVCache(max_size=max_size, left_padding=[0])
    for _ in range(steps):
        k = mx.ones((1, 1, 1, 4))
        rc.update_and_fetch(k, k)
        brc.update_and_fetch(k, k)

    rc_before = (rc.offset, rc.position)
    brc_before = (brc.buffer_offset, brc.position)
    rc_trimmable = rc.is_trimmable()
    brc_trimmable = brc.is_trimmable()

    rc_removed = rc.trim(trim_n)
    brc_removed = brc.trim(trim_n)

    assert rc.offset >= 0 and rc.position >= 0
    assert brc.buffer_offset >= 0 and brc.position >= 0
    if not rc_trimmable or trim_n <= 0:
        assert rc_removed == 0
        assert (rc.offset, rc.position) == rc_before
    if not brc_trimmable or trim_n <= 0:
        assert brc_removed == 0
        assert (brc.buffer_offset, brc.position) == brc_before


# ---------------------------------------------------------------------------
# Live Bug 2: sample_utils min_p==0, min_tokens_to_keep>vocab, top_p==0/mass==0
# ---------------------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=3),
    vocab=st.integers(min_value=1, max_value=24),
    min_tokens=st.integers(min_value=1, max_value=40),
    min_p=st.one_of(
        st.just(0.0),
        st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False),
    ),
    top_p=st.one_of(
        st.just(0.0),
        st.just(1.0),
        st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False),
    ),
    extreme_neg=st.booleans(),
)
def test_prop_sampling_bounds_never_crash_and_keep_tokens(
    batch: int,
    vocab: int,
    min_tokens: int,
    min_p: float,
    top_p: float,
    extreme_neg: bool,
) -> None:
    if extreme_neg:
        raw = np.full((batch, vocab), -1000.0, dtype=np.float32)
        raw[:, 0] = -999.0
    else:
        rng = np.random.default_rng(batch * 31 + vocab)
        raw = rng.standard_normal((batch, vocab)).astype(np.float32)
    logprobs = mx.array(raw)

    out_min = apply_min_p(logprobs, min_p=min_p, min_tokens_to_keep=min_tokens)
    evaluate(out_min)
    out_min_np = _host(out_min)
    if min_p == 0.0:
        np.testing.assert_array_equal(out_min_np, raw)
    expected_min_keep = min(min_tokens, vocab)
    assert np.all(np.isfinite(out_min_np).sum(axis=-1) >= expected_min_keep)

    out_top = apply_top_p(logprobs, top_p=top_p)
    evaluate(out_top)
    out_top_np = _host(out_top)
    assert np.all(np.isfinite(out_top_np).sum(axis=-1) >= 1)


# ---------------------------------------------------------------------------
# Live Bug 3: cached_attention_mask negative keys & BatchRotatingKVCache guard
# ---------------------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(
    prompt_len=st.integers(min_value=1, max_value=12),
    query_offset=st.integers(min_value=0, max_value=8),
    query_len=st.integers(min_value=1, max_value=6),
    extra_keys=st.integers(min_value=1, max_value=10),
    window=st.one_of(st.none(), st.integers(min_value=1, max_value=8)),
)
def test_prop_cached_attention_mask_never_indexes_tail_for_negative_keys(
    prompt_len: int,
    query_offset: int,
    query_len: int,
    extra_keys: int,
    window: int | None,
) -> None:
    end = query_offset + query_len
    key_length = end + extra_keys  # Forces keys < 0 at the leading positions.
    validity = mx.ones((1, prompt_len), dtype=mx.bool_)
    blocks = mx.zeros((1, prompt_len), dtype=mx.int32)
    # Place an image block at the tail of the prompt; negative keys must not alias it.
    blocks[:, -1] = 1
    dense = image_attention_mask(mx.where(blocks > 0, 63, 2), validity, 63)

    compact_mask = cached_attention_mask(
        validity,
        query_offset,
        query_len,
        key_length,
        window_size=window,
        image_blocks=blocks,
    )
    dense_mask = cached_attention_mask(
        dense,
        query_offset,
        query_len,
        key_length,
        window_size=window,
    )
    evaluate(compact_mask, dense_mask)
    compact_np = _host(compact_mask)
    dense_np = _host(dense_mask)
    np.testing.assert_array_equal(compact_np, dense_np)
    # Every key column corresponding to keys < 0 must be False.
    assert not np.any(compact_np[..., :extra_keys])


def test_attention_rejects_rotating_cache_with_nonzero_keep() -> None:
    cfg = TextConfig(
        model_type="gemma3_text",
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=64,
        sliding_window=4,
        sliding_window_pattern=2,
        query_pre_attn_scalar=8,
    )
    attn = Attention(cfg, layer_idx=0)
    brc = BatchRotatingKVCache(max_size=4, left_padding=[0])
    setattr(brc, "keep", 2)
    validity, blocks = image_attention_metadata(mx.array([[2, 3, 4]]), None, 63)
    with pytest.raises(ValueError, match="keep=0"):
        attn(
            mx.zeros((1, 1, 16)),
            cache=brc,
            prompt_mask=validity,
            image_blocks=blocks,
        )


def test_batch_rotating_kv_cache_extend_and_window_mask() -> None:
    """Empty BatchRotatingKVCache.extend updates left-padding flag and make_mask respects window."""
    c0 = BatchRotatingKVCache(8, [0])
    c1 = BatchRotatingKVCache(8, [3])
    assert not c0.has_left_padding()
    assert c1.has_left_padding()
    c0.extend(c1)
    assert c0.has_left_padding()

    # Window smaller than max_size: once _offset + N > window_size, do not shortcut to causal/None.
    w = BatchRotatingKVCache(8, [0])
    k = mx.zeros((1, 1, 5, 4))
    w.update_and_fetch(k, k)
    assert w.make_mask(2, window_size=4) != "causal"
    assert isinstance(w.make_mask(1, window_size=4), mx.array)


def test_gemma3_get_input_embeddings_validates_2d_shape_and_decode_skips_host_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty/non-2D input_ids fail fast and Gemma3 decode reuses prompt metadata without evaluate()."""
    from med_vlm_mlx.models.gemma3 import language as gemma3_language

    model = _tiny_gemma_model()
    with pytest.raises(ValueError, match="nonempty"):
        model.get_input_embeddings(mx.array([1, 2, 3]), pixel_values=None, mask=None)

    prompt = mx.array([[2, 4, 6]])
    emb = model.get_input_embeddings(prompt, pixel_values=None, mask=None)
    cache = model.language_model.make_cache()
    _ = model.language_model(
        prompt,
        cache=cache,
        inputs_embeds=emb.inputs_embeds,
        prompt_key_validity=emb.prompt_key_validity,
        prompt_image_blocks=emb.prompt_image_blocks,
    )

    eval_calls = 0
    orig_eval = gemma3_language.evaluate

    def counting_eval(*args: object) -> None:
        nonlocal eval_calls
        eval_calls += 1
        orig_eval(*args)

    monkeypatch.setattr(gemma3_language, "evaluate", counting_eval)
    for step_id in (5, 7, 9):
        out = model.language_model(
            mx.array([[step_id]]),
            cache=cache,
            prompt_key_validity=emb.prompt_key_validity,
            prompt_image_blocks=emb.prompt_image_blocks,
        )
        evaluate(out.logits)
    assert eval_calls == 0
