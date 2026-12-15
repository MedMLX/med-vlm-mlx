from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Self, cast

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

if TYPE_CHECKING:
    from mlx.utils import Tree

from _medgemma_gemma4.config import ModelConfig
from _medgemma_gemma4.experts import (
    move_expert_projection,
    split_expert_projection,
    stack_expert_projection,
)
from _medgemma_gemma4.language import LanguageModel, RMSNormNoScale
from _medgemma_gemma4.vision import VisionModel
from med_vlm_mlx.contracts import evaluate
from med_vlm_mlx.models.base import InputEmbeddingsFeatures, LanguageModelOutput
from med_vlm_mlx.models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    KVCache,
    RotatingKVCache,
)
from med_vlm_mlx.vision_cache import VisionFeatureCache, VisionFeatures


def _masked_scatter_tokens(
    input_tensor: mx.array, token_mask: mx.array, source: mx.array
) -> mx.array:
    """Replace masked token rows in ``[B, L, H]`` without broadcasting cumsum over H."""
    hidden = input_tensor.shape[-1]
    src_tokens = mx.reshape(source, (-1, hidden))
    if src_tokens.shape[0] == 0:
        return input_tensor
    flat_mask = mx.reshape(token_mask, (-1,))
    indices = mx.cumsum(flat_mask.astype(mx.int32)) - 1
    aligned = src_tokens[indices % src_tokens.shape[0]]
    merged = mx.where(
        mx.expand_dims(flat_mask, -1),
        aligned,
        mx.reshape(input_tensor, (-1, hidden)),
    )
    return mx.reshape(merged, input_tensor.shape)


def _materialize_cached_features(
    cached: VisionFeatures, dtype: mx.Dtype
) -> mx.array:
    if isinstance(cached, mx.array):
        return cached.astype(dtype)
    if not cached:
        raise ValueError("Cached Gemma 4 image features cannot be empty")
    return mx.concatenate([item.astype(dtype) for item in cached], axis=1)


class MultimodalEmbedder(nn.Module):
    """Projects soft tokens from vision into language model space."""

    def __init__(self, embedding_dim: int, text_hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.embedding_projection = nn.Linear(
            embedding_dim, text_hidden_size, bias=False
        )
        self.embedding_pre_projection_norm = RMSNormNoScale(embedding_dim, eps=eps)

    def __call__(self, inputs_embeds: mx.array) -> mx.array:
        normed = self.embedding_pre_projection_norm(inputs_embeds)
        return self.embedding_projection(normed)


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.model_type = config.model_type
        self.config = config

        # Text
        self.language_model = LanguageModel(config.text_config)
        self.vocab_size = config.text_config.vocab_size

        # Vision
        self.vision_tower = VisionModel(config.vision_config)
        self.embed_vision = MultimodalEmbedder(
            embedding_dim=config.vision_config.hidden_size,
            text_hidden_size=config.text_config.hidden_size,
            eps=config.vision_config.rms_norm_eps,
        )
        self._vision_cache_identity = object()
        self._vision_cache_parameters: tuple[tuple[str, mx.array], ...] = ()

    def invalidate_vision_cache(self) -> None:
        """Invalidate cached vision features after in-place parameter mutations."""
        self._vision_cache_identity = object()
        self._vision_cache_parameters = ()

    def update(self, parameters: dict[str, Tree[mx.array]], strict: bool = True) -> Self:
        """Replace parameters and invalidate cached vision features."""
        self.invalidate_vision_cache()
        return super().update(parameters, strict=strict)

    def _vision_namespace(self, dtype: mx.Dtype) -> tuple[object, ...]:
        """Identify current vision and projection parameter objects for caching."""
        parameters = tuple(
            tree_flatten(
                {
                    "vision": self.vision_tower.parameters(),
                    "embed_vision": self.embed_vision.parameters(),
                }
            )
        )
        previous = self._vision_cache_parameters
        if len(previous) != len(parameters) or any(
            old_name != name or old_weight is not weight
            for (old_name, old_weight), (name, weight) in zip(
                previous, parameters, strict=True
            )
        ):
            self.invalidate_vision_cache()
            self._vision_cache_parameters = parameters
        return (self._vision_cache_identity, repr(self.config), str(dtype))

    def get_input_embeddings(
        self,
        input_ids: mx.array | None = None,
        pixel_values: mx.array | list[mx.array] | None = None,
        image_position_ids: mx.array | list[mx.array] | None = None,
        **kwargs: object,
    ) -> InputEmbeddingsFeatures:
        if input_ids is None:
            raise ValueError("Gemma 4 input_ids are required")
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        inputs_embeds = inputs_embeds * self.language_model.model.embed_scale

        per_layer_inputs = None
        if self.language_model.model.hidden_size_per_layer_input:
            text_mask = input_ids != self.config.image_token_id
            per_layer_inputs_tokens = mx.where(
                text_mask, input_ids, mx.zeros_like(input_ids)
            )
            per_layer_inputs = self.language_model.model.get_per_layer_inputs(
                per_layer_inputs_tokens
            )

        if pixel_values is not None:
            raw_cache = kwargs.get("vision_cache")
            vision_cache = (
                raw_cache if isinstance(raw_cache, VisionFeatureCache) else None
            )
            raw_cached = kwargs.get("cached_image_features")
            cached: VisionFeatures | None = (
                cast(VisionFeatures, raw_cached)
                if isinstance(raw_cached, (mx.array, Sequence))
                else None
            )
            cache_key: tuple[object, ...] | None = None
            if cached is None and vision_cache is not None:
                cache_source = (
                    (pixel_values, image_position_ids)
                    if image_position_ids is not None
                    else pixel_values
                )
                cache_key = vision_cache.cache_key(
                    cache_source,
                    namespace=self._vision_namespace(inputs_embeds.dtype),
                )
                cached = vision_cache.get_key(cache_key)
            if cached is not None:
                features = _materialize_cached_features(cached, inputs_embeds.dtype)
            else:
                features = self.embed_vision(
                    self.vision_tower(pixel_values, image_position_ids)
                ).astype(inputs_embeds.dtype)
                if vision_cache is not None and cache_key is not None:
                    evaluate(features)
                    vision_cache.put_key(cache_key, features)

            inputs_embeds = _masked_scatter_tokens(
                inputs_embeds, input_ids == self.config.image_token_id, features
            )

        return InputEmbeddingsFeatures(
            inputs_embeds=inputs_embeds, per_layer_inputs=per_layer_inputs
        )

    def encode_image(
        self,
        pixel_values: mx.array | list[mx.array],
        image_position_ids: mx.array | list[mx.array] | None = None,
    ) -> mx.array:
        """Encode pixel_values through vision_tower + embed_vision."""
        image_features = self.vision_tower(pixel_values, image_position_ids)
        return self.embed_vision(image_features)

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: mx.array | list[mx.array] | None = None,
        mask: mx.array | None = None,
        cache: (
            Sequence[
                KVCache | RotatingKVCache | BatchKVCache | BatchRotatingKVCache | None
            ]
            | None
        ) = None,
        *,
        image_position_ids: mx.array | list[mx.array] | None = None,
        mm_token_type_ids: mx.array | None = None,
        token_type_ids: mx.array | None = None,
        logits_to_keep: int | None = None,
        **kwargs: object,
    ) -> LanguageModelOutput:
        input_embeddings_features = self.get_input_embeddings(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_position_ids=image_position_ids,
            **kwargs,
        )

        return self.language_model(
            inputs=None,
            mask=mask,
            cache=cache,
            inputs_embeds=input_embeddings_features.inputs_embeds,
            per_layer_inputs=input_embeddings_features.per_layer_inputs,
            mm_token_type_ids=mm_token_type_ids,
            token_type_ids=token_type_ids,
            logits_to_keep=logits_to_keep,
        )

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        weights = dict(weights)
        prefixes = {
            k.split(".experts.")[0] + ".experts"
            for k in weights
            if ".experts.gate_up_proj" in k
            or ".experts.down_proj" in k
            or ".experts.0." in k
        }
        num_experts = self.config.text_config.num_experts or 0
        for prefix in prefixes:
            for name in ("gate_proj", "up_proj", "down_proj"):
                stack_expert_projection(
                    weights,
                    prefix,
                    name,
                    f"{prefix}.switch_glu.{name}",
                    num_experts,
                )
            split_expert_projection(
                weights,
                f"{prefix}.gate_up_proj",
                [f"{prefix}.switch_glu.gate_proj", f"{prefix}.switch_glu.up_proj"],
            )
            move_expert_projection(
                weights, f"{prefix}.down_proj", f"{prefix}.switch_glu.down_proj"
            )
        use_clipped = getattr(self.config.vision_config, "use_clipped_linears", False)
        sanitized: dict[str, mx.array] = {}
        for k, v in weights.items():
            # Skip clipping parameters when not used
            if any(
                s in k for s in ["input_max", "input_min", "output_max", "output_min"]
            ):
                if "vision_tower" in k and not use_clipped:
                    continue
                if "vision_tower" not in k:
                    continue
            if "rotary_emb.inv_freq" in k or "rotary_emb" in k:
                continue
            if "audio_tower" in k or "embed_audio" in k:
                continue

            new_key = k.removeprefix("model.")

            if new_key.startswith("language_model.") and not new_key.startswith(
                "language_model.model."
            ):
                rest = new_key[len("language_model.") :]
                new_key = "language_model.model." + rest

            sanitized[new_key] = v
        return sanitized

    @property
    def quant_predicate(self) -> Callable[[str, nn.Module], bool | dict[str, int]]:
        return self.language_model.quant_predicate

    @property
    def layers(self) -> list[object]:
        return list(self.language_model.model.layers)

    def make_cache(self) -> list[KVCache | RotatingKVCache]:
        return self.language_model.make_cache()
