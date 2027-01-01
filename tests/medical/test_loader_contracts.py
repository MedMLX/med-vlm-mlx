"""Saved native checkpoints load exactly and strict loading rejects missing weights."""

import importlib
import json
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest
from _medgemma_gemma4.experts import SwitchLinear
from mlx.utils import tree_flatten

from med_vlm_mlx.contracts import JSONObject, evaluate, save_safetensors
from med_vlm_mlx.convert import convert
from med_vlm_mlx.medmlx import estimate_peak_bytes
from med_vlm_mlx.models.gemma3 import Model as GemmaModel
from med_vlm_mlx.models.gemma3 import ModelConfig as GemmaConfig
from med_vlm_mlx.quant_utils import dequantize_model
from med_vlm_mlx.utils import load_config, load_model, save_weights


def _checkpoint_config() -> JSONObject:
    shared: JSONObject = {"model_type": "gemma3", "hidden_size": 16}
    shared |= {
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
    }
    text: JSONObject = {**shared, "vocab_size": 64, "num_key_value_heads": 1}
    text |= {"head_dim": 8, "rms_norm_eps": 1e-6, "query_pre_attn_scalar": 8}
    text["mm_tokens_per_image"] = 4
    vision: JSONObject = {**shared, "image_size": 4, "patch_size": 2}
    config: JSONObject = {"model_type": "gemma3", "text_config": text}
    config |= {"vision_config": vision, "image_token_index": 63}
    return config


def test_conversion_rejects_source_alias_before_writing(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="separate from the source"):
        convert(str(source), str(alias))


def test_mixed_precision_dequantization_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Processor:
        def save_pretrained(self, save_directory: Path) -> list[str]:
            return []

    def fetch(path: Path, **kwargs: object) -> tuple[object, JSONObject, Processor]:
        return load_model(path), load_config(path), Processor()

    def skip_card(*_args: object) -> None:
        pass

    module = importlib.import_module("med_vlm_mlx.convert")
    monkeypatch.setattr(module, "fetch_from_hub", fetch)
    monkeypatch.setattr(module, "create_model_card", skip_card)
    config = _checkpoint_config()
    text = config["text_config"]
    assert isinstance(text, dict)
    text.update(hidden_size=64, intermediate_size=128, num_hidden_layers=2, head_dim=32)
    source, mixed, plain = (tmp_path / name for name in ("source", "mixed", "plain"))
    save_weights(source, GemmaModel(GemmaConfig.from_dict(config)))
    (source / "config.json").write_text(json.dumps(config))
    convert(str(source), str(mixed), quantize=True, quant_predicate="mixed_4_8")
    convert(str(mixed), str(plain), dequantize=True)
    restored = load_model(plain)
    logits = restored.language_model(mx.array([[1, 2]])).logits
    assert mx.all(mx.isfinite(logits)).item()


def test_dequantization_restores_every_expert_matrix() -> None:
    quantized = SwitchLinear(64, 8, 3, bias=False).to_quantized()
    expected = mx.dequantize(quantized.weight, quantized.scales, quantized.biases)
    container = nn.Module()
    container["experts"] = quantized
    restored = dequantize_model(container)["experts"]
    assert isinstance(restored, SwitchLinear)
    assert mx.array_equal(restored.weight, expected).item()


def test_estimate_reserves_space_beyond_all_weight_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import med_vlm_mlx.medmlx as adapter

    monkeypatch.setattr(adapter, "_VARIANT_PEAK_GB", {"gemma3-4b": 0.0000045})
    (tmp_path / "config.json").write_text('{"model_type": "gemma3"}')
    for shard in ("a", "b"):
        (tmp_path / f"{shard}.safetensors").write_bytes(bytes(3000))
    estimate = estimate_peak_bytes(arguments={"weights_path": tmp_path}, images=(), device={})
    assert estimate is not None and estimate > 6000


def test_saved_native_checkpoint_preserves_parameters_and_logits(
    tmp_path: Path,
) -> None:
    """Exercise native dispatch, nested configs and sanitizer order on saved weights."""
    config = _checkpoint_config()
    model = GemmaModel(GemmaConfig.from_dict(config))
    model.eval()
    weights = dict(tree_flatten(model.parameters()))
    ids = mx.array([[2, 7, 9]])
    expected = model.language_model(ids).logits
    evaluate(expected)
    save_weights(tmp_path, model)
    (tmp_path / "config.json").write_text(json.dumps(config))
    # Hub snapshot files are symlinks to extensionless blobs outside the snapshot.
    blob = tmp_path / "cached-blob"
    (tmp_path / "model.safetensors").rename(blob)
    (tmp_path / "model.safetensors").symlink_to(blob)
    restored = load_model(tmp_path)
    assert type(restored) is type(model)
    assert asdict(restored.config) == asdict(model.config)
    recovered = dict(tree_flatten(restored.parameters()))
    assert recovered.keys() == weights.keys()
    assert all(mx.array_equal(recovered[key], weights[key]).item() for key in weights)
    actual = restored.language_model(ids).logits
    evaluate(expected, actual)
    assert bool(mx.array_equal(expected, actual).item())


def test_strict_load_rejects_missing_medical_weights(tmp_path: Path) -> None:
    config = _checkpoint_config()
    model = GemmaModel(GemmaConfig.from_dict(config))
    save_weights(tmp_path, model)
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = dict(tree_flatten(model.parameters()))
    weights.pop(next(iter(weights)))
    save_safetensors(str(tmp_path / "model.safetensors"), weights)
    with pytest.raises(ValueError):
        load_model(tmp_path)


@pytest.mark.parametrize("kept", [0, 4, 100, -1])
def test_damaged_weight_file_is_named_as_such(tmp_path: Path, kept: int) -> None:
    """The runtime asks for a new download on ValueError but not on RuntimeError."""
    config = _checkpoint_config()
    save_weights(tmp_path, GemmaModel(GemmaConfig.from_dict(config)))
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:kept])
    with pytest.raises(ValueError, match=r"model\.safetensors is not a complete"):
        load_model(tmp_path)


def test_stale_shard_index_loads_present_weights(tmp_path: Path) -> None:
    """Published MedGemma folders keep a source index that names absent shards."""
    config = _checkpoint_config()
    model = GemmaModel(GemmaConfig.from_dict(config))
    weights = dict(tree_flatten(model.parameters()))
    save_weights(tmp_path, model)
    (tmp_path / "config.json").write_text(json.dumps(config))
    stale = {
        key: f"model-0000{index % 2 + 1}-of-00002.safetensors"
        for index, key in enumerate(weights)
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": stale})
    )
    restored = dict(tree_flatten(load_model(tmp_path).parameters()))
    assert restored.keys() == weights.keys()
    assert all(mx.array_equal(restored[key], weights[key]).item() for key in weights)


def test_stale_shard_index_rejects_incomplete_download(tmp_path: Path) -> None:
    """Loose files lacking a module the stale index declares must not run text-only."""
    config = _checkpoint_config()
    model = GemmaModel(GemmaConfig.from_dict(config))
    weights = dict(tree_flatten(model.parameters()))
    language = {k: v for k, v in weights.items() if k.startswith("language_model.")}
    assert len(language) < len(weights)
    save_safetensors(str(tmp_path / "model.safetensors"), language)
    (tmp_path / "config.json").write_text(json.dumps(config))
    stale = {key: "model-00001-of-00002.safetensors" for key in weights}
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": stale})
    )
    with pytest.raises(ValueError):
        load_model(tmp_path)


@pytest.mark.parametrize("indexed", [False, True])
def test_duplicate_tensor_across_loose_files_is_rejected(
    tmp_path: Path, indexed: bool
) -> None:
    config = _checkpoint_config()
    model = GemmaModel(GemmaConfig.from_dict(config))
    weights = dict(tree_flatten(model.parameters()))
    names = list(weights)
    save_safetensors(str(tmp_path / "a.safetensors"), weights)
    save_safetensors(
        str(tmp_path / "b.safetensors"), {names[0]: weights[names[0]]}
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    if indexed:
        stale = {key: "absent.safetensors" for key in weights}
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": stale})
        )
    with pytest.raises(
        ValueError,
        match=r"a\.safetensors.*b\.safetensors|b\.safetensors.*a\.safetensors",
    ):
        load_model(tmp_path)


@pytest.mark.parametrize(
    "case", ["invalid-json", "non-object", "empty", "non-string", "partial", "parent", "absolute"],
)
def test_invalid_shard_index_never_loads_loose_or_external_weights(
    tmp_path: Path, case: str,
) -> None:
    config = _checkpoint_config()
    model = GemmaModel(GemmaConfig.from_dict(config))
    folder = tmp_path / "model"
    folder.mkdir()
    save_weights(folder, model)
    (folder / "config.json").write_text(json.dumps(config))
    external = tmp_path / "external.safetensors"
    save_safetensors(str(external), dict(tree_flatten(model.parameters())))
    payloads: dict[str, object] = {
        "non-object": [], "empty": {"weight_map": {}},
        "non-string": {"weight_map": {"weight": 1}},
        "partial": {
            "weight_map": {"weight": "model.safetensors", "bias": "missing.safetensors"}
        },
        "parent": {"weight_map": {"weight": "../external.safetensors"}},
        "absolute": {"weight_map": {"weight": str(external)}},
    }
    (folder / "model.safetensors.index.json").write_text(
        "{" if case == "invalid-json" else json.dumps(payloads[case])
    )
    if case == "partial":
        with pytest.raises(FileNotFoundError):
            load_model(folder)
    else:
        with pytest.raises(ValueError):
            load_model(folder)
