from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from med_vlm_mlx.models.base import InputEmbeddingsFeatures
from _medgemma_gemma4.experts import (
    move_expert_projection,
    split_expert_projection,
    stack_expert_projection,
)
from _medgemma_gemma4.config import ModelConfig
from _medgemma_gemma4.language import LanguageModel, RMSNormNoScale
from _medgemma_gemma4.vision import VisionModel


def masked_scatter(input_tensor, mask, source):
    mask_flat = mask.flatten().astype(mx.int32)
    indices = mx.cumsum(mask_flat) - 1
    aligned = source.flatten()[indices % source.size]
    return mx.where(mask_flat, aligned, input_tensor.flatten()).reshape(
        input_tensor.shape
    )


def _masked_scatter_tokens(
    input_tensor: mx.array, token_mask: mx.array, source: mx.array
) -> mx.array:
    """Replace masked token rows in ``[B, L, H]`` without broadcasting cumsum over H."""
    hidden = input_tensor.shape[-1]
    src_tokens = source.reshape(-1, hidden)
    if src_tokens.shape[0] == 0:
        return input_tensor
    flat_mask = token_mask.reshape(-1)
    indices = mx.cumsum(flat_mask.astype(mx.int32)) - 1
    aligned = src_tokens[indices % src_tokens.shape[0]]
    return mx.where(
        mx.expand_dims(flat_mask, -1),
        aligned,
        input_tensor.reshape(-1, hidden),
    ).reshape(input_tensor.shape)


class MultimodalEmbedder(nn.Module):
    """Projects soft tokens from vision/audio into language model space."""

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

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        image_position_ids: Optional[mx.array] = None,
        pixel_values_videos: Optional[mx.array] = None,
        video_position_ids: Optional[mx.array] = None,
        **kwargs,
    ):
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        inputs_embeds = inputs_embeds * self.language_model.model.embed_scale

        video_token_id = getattr(self.config, "video_token_id", None)

        per_layer_inputs = None
        if self.language_model.model.hidden_size_per_layer_input:
            image_mask_ids = input_ids == self.config.image_token_id
            audio_mask_ids = input_ids == self.config.audio_token_id
            mm_mask = image_mask_ids | audio_mask_ids
            if video_token_id is not None:
                mm_mask = mm_mask | (input_ids == video_token_id)
            text_mask = ~mm_mask
            per_layer_inputs_tokens = mx.where(
                text_mask, input_ids, mx.zeros_like(input_ids)
            )
            per_layer_inputs = self.language_model.model.get_per_layer_inputs(
                per_layer_inputs_tokens
            )

        def _scatter(source, token_id, encode, cached_kw=None, key_kw=None):
            if source is None or token_id is None:
                return inputs_embeds
            vision_cache = kwargs.get("vision_cache", None) if key_kw else None
            cache_key = source if key_kw else None
            cached = kwargs.get(cached_kw, None) if cached_kw else None
            if cached is None and vision_cache is not None:
                cached = vision_cache.get(cache_key)
            if cached is not None:
                features = cached.astype(inputs_embeds.dtype)
            else:
                features = encode(source).astype(inputs_embeds.dtype)
                if vision_cache is not None and cache_key is not None:
                    mx.eval(features)
                    vision_cache.put(cache_key, features)

            return _masked_scatter_tokens(inputs_embeds, input_ids == token_id, features)

        def _encode_vision(pixels, position_ids=None):
            return self.embed_vision(self.vision_tower(pixels, position_ids))

        def _encode_image(pixels):
            return _encode_vision(pixels, image_position_ids)

        def _encode_video(pixels):
            return _encode_vision(pixels, video_position_ids)

        inputs_embeds = _scatter(
            pixel_values,
            self.config.image_token_id,
            _encode_image,
            "cached_image_features",
            "_image_key",
        )
        inputs_embeds = _scatter(
            pixel_values_videos,
            video_token_id,
            _encode_video,
            "cached_video_features",
            "_video_key",
        )

        return InputEmbeddingsFeatures(
            inputs_embeds=inputs_embeds, per_layer_inputs=per_layer_inputs
        )

    def encode_image(
        self, pixel_values: mx.array, image_position_ids: Optional[mx.array] = None
    ) -> mx.array:
        """Encode pixel_values through vision_tower + embed_vision.

        Returns projected image features suitable for passing as
        cached_image_features to get_input_embeddings.
        """
        image_features = self.vision_tower(pixel_values, image_position_ids)
        image_features = self.embed_vision(image_features)
        return image_features

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache: Optional[mx.array] = None,
        **kwargs,
    ):
        input_embeddings_features = self.get_input_embeddings(
            input_ids=input_ids,
            pixel_values=pixel_values,
            **kwargs,
        )

        # Forward speculative-decoding hooks straight through to the LM.
        lm_kwargs = {
            k: kwargs[k]
            for k in (
                "capture_layer_ids",
                "hidden_sink",
                "shared_kv_sink",
                "return_hidden",
                "return_shared_kv",
                "mm_token_type_ids",
                "token_type_ids",
                "logits_to_keep",
            )
            if k in kwargs
        }

        logits = self.language_model(
            input_ids=None,
            mask=mask,
            cache=cache,
            inputs_embeds=input_embeddings_features.inputs_embeds,
            per_layer_inputs=input_embeddings_features.per_layer_inputs,
            **lm_kwargs,
        )
        return logits

    def sanitize(self, weights):
        weights = dict(weights)
        prefixes = {
            k.split(".experts.")[0] + ".experts"
            for k in weights
            if ".experts.gate_up_proj" in k
            or ".experts.down_proj" in k
            or ".experts.0." in k
        }
        for prefix in prefixes:
            for name in ("gate_proj", "up_proj", "down_proj"):
                stack_expert_projection(
                    weights,
                    prefix,
                    name,
                    f"{prefix}.switch_glu.{name}",
                    self.config.text_config.num_experts,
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
        sanitized = {}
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

            if k.startswith("model."):
                new_key = k[len("model.") :]
            else:
                new_key = k

            if new_key.startswith("language_model.") and not new_key.startswith(
                "language_model.model."
            ):
                rest = new_key[len("language_model.") :]
                new_key = "language_model.model." + rest

            sanitized[new_key] = v
        return sanitized

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def layers(self):
        return self.language_model.model.layers

    def make_cache(self):
        return self.language_model.make_cache()
