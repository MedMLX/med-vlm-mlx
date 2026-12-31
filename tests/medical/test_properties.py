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
    evaluate,
)
from med_vlm_mlx.generate.ar import normalize_resize_shape
from med_vlm_mlx.models.cache import RotatingKVCache
from med_vlm_mlx.models.gemma3 import Model as GemmaModel
from med_vlm_mlx.models.gemma3 import ModelConfig as GemmaConfig
from med_vlm_mlx.models.gemma3 import TextConfig, VisionConfig
from med_vlm_mlx.models.gemma3.attention import (
    cached_attention_mask,
    image_attention_mask,
)
from med_vlm_mlx.models.gemma3.vision import SigLipVisionModel
from med_vlm_mlx.sample_utils import apply_top_p, make_sampler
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
    out = vision(x)
    emb = vision.embeddings(x)
    enc = vision.encoder(emb)
    ref_weight = vision.post_layernorm.weight
    ref_bias = vision.post_layernorm.bias
    assert ref_weight is not None and ref_bias is not None
    expected = mx.fast.layer_norm(enc, ref_weight, ref_bias, eps)
    evaluate(out, expected)
    np.testing.assert_allclose(_host(out), _host(expected), atol=1e-6, rtol=1e-6)


def test_unseeded_nucleus_uses_temperature_adjusted_probabilities() -> None:
    # Squaring and renormalizing these probabilities puts the first token
    # above the cutoff. Filtering first would keep the second token too.
    logprobs = mx.log(mx.array([[0.6, 0.4]]))
    sample = make_sampler(temp=0.5, top_p=0.65)
    tokens = sample(mx.broadcast_to(logprobs, (128, 2)))
    assert mx.all(tokens == 0).item()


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


def test_load_image_reports_corrupt_or_oversized_pixels_as_input_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from medmlx_core.errors import InvalidInputError
    from PIL import Image

    path = tmp_path / "image.png"
    Image.new("RGB", (64, 64)).save(path, compress_level=0)
    with monkeypatch.context() as patch:
        patch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
        with pytest.raises(InvalidInputError, match="DecompressionBombError"):
            load_image(path)
    path.write_bytes(path.read_bytes()[:512])
    with pytest.raises(InvalidInputError, match="OSError"):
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
    steps=st.integers(min_value=0, max_value=16),
    trim_n=st.integers(min_value=-5, max_value=20),
)
def test_prop_rotating_cache_trim_never_negative(
    max_size: int, steps: int, trim_n: int
) -> None:
    """Rotating cache trims keep offsets non-negative and are no-ops when untrimmable."""
    rc = RotatingKVCache(max_size=max_size)
    for _ in range(steps):
        k = mx.ones((1, 1, 1, 4))
        rc.update_and_fetch(k, k)

    rc_before = (rc.offset, rc.position)
    rc_trimmable = rc.is_trimmable()

    rc_removed = rc.trim(trim_n)

    assert rc.offset >= 0 and rc.position >= 0
    if not rc_trimmable or trim_n <= 0:
        assert rc_removed == 0
        assert (rc.offset, rc.position) == rc_before


@settings(max_examples=40, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=3),
    vocab=st.integers(min_value=1, max_value=24),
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
    top_p: float,
    extreme_neg: bool,
) -> None:
    """top_p filtering keeps at least one candidate across extreme logits."""
    if extreme_neg:
        raw = np.full((batch, vocab), -1000.0, dtype=np.float32)
        raw[:, 0] = -999.0
    else:
        rng = np.random.default_rng(batch * 31 + vocab)
        raw = rng.standard_normal((batch, vocab)).astype(np.float32)
    logprobs = mx.array(raw)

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
