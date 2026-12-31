"""Property-based and boundary regression tests for vision, cache and attention invariants."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import mlx.core as mx
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from med_vlm_mlx.contracts import (
    NumericArray,
    array_int_list,
    evaluate,
    parse_int,
)
from med_vlm_mlx.generate.ar import normalize_resize_shape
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
from med_vlm_mlx.sample_utils import apply_min_p, apply_top_p
from med_vlm_mlx.server.request_normalization import build_gen_args
from med_vlm_mlx.server.schemas import ChatRequest
from med_vlm_mlx.utils import load_image


def _host(array: object) -> NumericArray:
    return cast(NumericArray, np.array(array))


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


@settings(max_examples=30, deadline=None)
@given(
    w=st.integers(min_value=1, max_value=4096),
    h=st.integers(min_value=1, max_value=4096),
    single=st.booleans(),
)
def test_prop_resize_shape_preserved_as_width_height(
    w: int, h: int, single: bool
) -> None:
    """resize_shape normalizes to (width, height) and forwards unchanged into server args."""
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
    args = build_gen_args(req)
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
    """normalize_resize_shape rejects non-numeric, boolean, and overlong inputs."""
    with pytest.raises(ValueError):
        normalize_resize_shape(bad)


@settings(max_examples=15, deadline=None)
@given(
    eps=st.floats(
        min_value=1e-8, max_value=1e-2, allow_nan=False, allow_infinity=False
    ),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_prop_siglip_post_norm_uses_configured_eps(eps: float, seed: int) -> None:
    """SigLIP post_layernorm honors configured layer_norm_eps numerically."""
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
    emb = vision.embeddings(x)
    enc, _ = vision.encoder(emb)
    ref_weight = vision.post_layernorm.weight
    ref_bias = vision.post_layernorm.bias
    assert ref_weight is not None and ref_bias is not None
    expected = mx.fast.layer_norm(enc, ref_weight, ref_bias, eps)
    evaluate(out, expected)
    np.testing.assert_allclose(_host(out), _host(expected), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("mode", ["I;16", "I", "F"])
def test_load_image_rejects_pixels_wider_than_8_bits(mode: str) -> None:
    """High-bit-depth or float images are rejected rather than clipped to 8-bit RGB."""
    from PIL import Image

    ramp = np.linspace(0, 4095, 64 * 64, dtype=np.float64).reshape(64, 64)
    image = Image.fromarray(ramp.astype(np.uint16)).convert(mode)
    with pytest.raises(ValueError, match="8-bit"):
        load_image(image)


def test_load_image_rejects_16_bit_color(tmp_path: Path) -> None:
    """Pillow opens 16-bit color as RGB and keeps only the high byte."""
    path = tmp_path / "color16.png"
    path.write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000011002000000c0e78f9d"
        "0000000f49444154789c63103209ab98b507000627026b0eded57a0000000049454e44ae426082"
    ))
    with pytest.raises(ValueError, match="8-bit"):
        load_image(path)


@pytest.mark.parametrize("orientation", [1, 6])
def test_load_rgb_image_preserves_orientation_and_ownership(orientation: int) -> None:
    """load_image applies EXIF orientation and returns an owned copy."""
    from PIL import Image

    pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    image = Image.fromarray(pixels)
    image.getexif()[274] = orientation
    result = load_image(image)
    expected = np.rot90(pixels, k=-1) if orientation == 6 else pixels
    np.testing.assert_array_equal(np.asarray(result, dtype=np.uint8), expected)
    result.putpixel((0, 0), (255, 255, 255))
    np.testing.assert_array_equal(np.asarray(image, dtype=np.uint8), pixels)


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
    """BatchRotatingKVCache keeps left_padding non-negative and masked across rotate/extend."""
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

    mask = c1.make_mask(1, window_size=max_size, return_array=True)
    assert isinstance(mask, mx.array)
    if c1.keys is not None and not c1.rotated:
        lp = array_int_list(c1.left_padding)
        mask_np = _host(mask)
        for row_idx, pad_count in enumerate(lp):
            visible_limit = min(pad_count, mask_np.shape[-1])
            if visible_limit > 0 and c1.position <= max_size:
                trim_amount = max(0, c1.position - max_size)
                surviving_pad = max(0, pad_count - trim_amount)
                if surviving_pad > 0:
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
    """Rotating cache trims keep offsets non-negative and are no-ops when untrimmable."""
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
    """min_p and top_p filtering preserve finite candidate floors across extreme logits."""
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
    """Negative key indices in cached_attention_mask never alias tail image blocks."""
    end = query_offset + query_len
    key_length = end + extra_keys
    validity = mx.ones((1, prompt_len), dtype=mx.bool_)
    blocks = mx.zeros((1, prompt_len), dtype=mx.int32)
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
    assert not np.any(compact_np[..., :extra_keys])


def test_attention_rejects_rotating_cache_with_nonzero_keep() -> None:
    """Attention rejects rotating KV caches configured with keep != 0."""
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
    from typing import Protocol

    class _KeepableCache(Protocol):
        keep: int

    brc = BatchRotatingKVCache(max_size=4, left_padding=[0])
    cast(_KeepableCache, brc).keep = 2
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

    w = BatchRotatingKVCache(8, [0])
    k = mx.zeros((1, 1, 5, 4))
    w.update_and_fetch(k, k)
    assert w.make_mask(2, window_size=4) != "causal"
    assert isinstance(w.make_mask(1, window_size=4), mx.array)


def test_gemma3_get_input_embeddings_validates_2d_shape_and_decode_skips_host_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty/non-2D input_ids fail fast and Gemma3 decode reuses prompt metadata directly."""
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
