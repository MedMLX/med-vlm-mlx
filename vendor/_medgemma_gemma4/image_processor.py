"""
Processor class for Gemma4.

Adapted from HuggingFace Transformers:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/processing_gemma4.py
"""

import math
from importlib import import_module
from typing import ClassVar, Protocol, cast

import numpy as np
from PIL import Image
from transformers.image_processing_base import ImageProcessingMixin
from transformers.image_utils import (
    ChannelDimension,
    ImageInput,
    PILImageResampling,
    infer_channel_dimension_format,
    make_flat_list_of_images,
)

from med_vlm_mlx.contracts import JSONValue, NumericArray


class _ImageUtils(Protocol):
    def to_numpy_array(self, img: object) -> NumericArray: ...
    def valid_images(self, imgs: object) -> bool: ...


_SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)
_image_utils = cast(_ImageUtils, import_module("transformers.image_utils"))


def _convert_to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    return image.convert("RGB")


def _to_numpy_with_format(image: object) -> tuple[NumericArray, ChannelDimension]:
    """Convert an image to numpy and return it with its channel layout.

    PIL images are always HWC, so their layout must not be inferred: a 3- or
    1-pixel-tall image would otherwise be mistaken for channels-first.
    """
    is_pil = isinstance(image, Image.Image)
    array = _image_utils.to_numpy_array(image)
    if is_pil and array.ndim == 3:
        return array, ChannelDimension.LAST
    return array, infer_channel_dimension_format(array)


def _to_channel_first(
    image: NumericArray, input_format: ChannelDimension
) -> NumericArray:
    if input_format == ChannelDimension.FIRST:
        return image
    if input_format == ChannelDimension.LAST:
        return np.transpose(image, (2, 0, 1))
    return image


def get_aspect_ratio_preserving_size(
    height: int,
    width: int,
    patch_size: int,
    max_patches: int,
    pooling_kernel_size: int,
) -> tuple[int, int]:
    """Compute patch-budget dimensions shared by Gemma 4 processors."""
    target_px = max_patches * (patch_size**2)
    factor = math.sqrt(target_px / (height * width))
    side_mult = pooling_kernel_size * patch_size

    target_height = math.floor(factor * height / side_mult) * side_mult
    target_width = math.floor(factor * width / side_mult) * side_mult

    if target_height == 0 and target_width == 0:
        raise ValueError("Attempting to resize to a 0 x 0 image.")

    max_side_length = (max_patches // pooling_kernel_size**2) * side_mult
    if target_height == 0:
        target_height = side_mult
        target_width = min(math.floor(width / height) * side_mult, max_side_length)
    elif target_width == 0:
        target_width = side_mult
        target_height = min(math.floor(height / width) * side_mult, max_side_length)

    return target_height, target_width


class Gemma4ImageProcessor(ImageProcessingMixin):
    """Image processor for Gemma 4.

    Aspect-ratio preserving resize, rescale to [0,1], output as channels-first.
    Patchification is handled by the model, not the image processor.
    """

    model_input_names: ClassVar[list[str]] = ["pixel_values"]

    def __init__(
        self,
        do_resize: bool = True,
        size: dict[str, int] | None = None,
        resample: PILImageResampling = PILImageResampling.BICUBIC,
        do_rescale: bool = True,
        rescale_factor: float = 1 / 255,
        do_normalize: bool = False,
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
        do_convert_rgb: bool = True,
        patch_size: int = 16,
        max_soft_tokens: int = 280,
        pooling_kernel_size: int = 3,
        **kwargs: JSONValue,
    ) -> None:
        del kwargs
        self.do_resize = do_resize
        self.size = size or {"height": 224, "width": 224}
        self.resample = resample
        self.do_rescale = do_rescale
        self.rescale_factor = rescale_factor
        self.do_normalize = do_normalize
        self.image_mean = image_mean or [0.5, 0.5, 0.5]
        self.image_std = image_std or [0.5, 0.5, 0.5]
        self.do_convert_rgb = do_convert_rgb
        self.patch_size = patch_size
        self.max_soft_tokens = max_soft_tokens
        self.pooling_kernel_size = pooling_kernel_size

    def aspect_ratio_preserving_resize(
        self,
        image: NumericArray,
        patch_size: int,
        max_patches: int,
        pooling_kernel_size: int,
        input_data_format: ChannelDimension,
    ) -> NumericArray:
        """Resize image preserving aspect ratio so it fits within the patch budget.

        Target dimensions are the largest that:
        1) Produce at most `max_patches` patches when patchified with `patch_size`
        2) Have height and width divisible by `pooling_kernel_size * patch_size`
        """
        if input_data_format == ChannelDimension.FIRST:
            height, width = image.shape[1], image.shape[2]
        else:
            height, width = image.shape[0], image.shape[1]

        target_height, target_width = get_aspect_ratio_preserving_size(
            height, width, patch_size, max_patches, pooling_kernel_size
        )

        if target_height == height and target_width == width:
            return image

        if input_data_format == ChannelDimension.FIRST:
            img_arr = np.transpose(image, (1, 2, 0))
        else:
            img_arr = image

        if img_arr.dtype in (np.dtype(np.float32), np.dtype(np.float64)):
            img_arr = (img_arr.astype(np.float32) * 255).clip(0, 255).astype(np.uint8)

        pil_img = Image.fromarray(img_arr)
        pil_img = pil_img.resize(
            (target_width, target_height), resample=Image.Resampling.BICUBIC
        )
        result = _image_utils.to_numpy_array(pil_img)

        if input_data_format == ChannelDimension.FIRST:
            result = np.transpose(result, (2, 0, 1))

        return result

    def preprocess(
        self,
        images: ImageInput,
        *,
        patch_size: int | None = None,
        max_soft_tokens: int | None = None,
        pooling_kernel_size: int | None = None,
    ) -> tuple[dict[str, NumericArray | list[NumericArray]], list[int]]:
        resolved_patch_size = (
            self.patch_size if patch_size is None else patch_size
        )
        resolved_max_soft = (
            self.max_soft_tokens if max_soft_tokens is None else max_soft_tokens
        )
        resolved_pooling = (
            self.pooling_kernel_size
            if pooling_kernel_size is None
            else pooling_kernel_size
        )
        max_patches = resolved_max_soft * resolved_pooling**2

        raw_list = make_flat_list_of_images(images)
        image_list: list[object] = (
            list(cast(list[object], raw_list))
            if isinstance(raw_list, list)
            else [raw_list]
        )

        if not _image_utils.valid_images(image_list):
            raise ValueError("Invalid image type.")

        if self.do_convert_rgb:
            image_list = [
                _convert_to_rgb(img) if isinstance(img, Image.Image) else img
                for img in image_list
            ]

        processed: list[NumericArray] = []
        num_soft_tokens_per_image: list[int] = []

        for raw_image in image_list:
            image, input_data_format = _to_numpy_with_format(raw_image)

            if self.do_resize:
                image = self.aspect_ratio_preserving_resize(
                    image,
                    resolved_patch_size,
                    max_patches,
                    resolved_pooling,
                    input_data_format,
                )

            if self.do_rescale:
                image = cast(
                    NumericArray,
                    image.astype(np.float32) * np.float32(self.rescale_factor),
                )

            if self.do_normalize:
                mean = np.array(self.image_mean, dtype=np.float32)
                std = np.array(self.image_std, dtype=np.float32)
                if input_data_format == ChannelDimension.LAST:
                    image = cast(
                        NumericArray, (image.astype(np.float32) - mean) / std
                    )
                else:
                    image = cast(
                        NumericArray,
                        (image.astype(np.float32) - mean[:, None, None])
                        / std[:, None, None],
                    )

            image = _to_channel_first(image, input_data_format)
            processed.append(image)

            h, w = image.shape[-2], image.shape[-1]
            num_patches = (h // resolved_patch_size) * (w // resolved_patch_size)
            num_soft_tokens_per_image.append(num_patches // (resolved_pooling**2))

        # Stack if all same shape, otherwise return as list for per-image processing
        shapes = {img.shape for img in processed}
        if len(shapes) == 1:
            data: dict[str, NumericArray | list[NumericArray]] = {
                "pixel_values": cast(NumericArray, np.stack(processed))
            }
        else:
            data = {"pixel_values": processed}

        return data, num_soft_tokens_per_image

    def __call__(
        self,
        images: ImageInput,
        *,
        patch_size: int | None = None,
        max_soft_tokens: int | None = None,
        pooling_kernel_size: int | None = None,
    ) -> tuple[dict[str, NumericArray | list[NumericArray]], list[int]]:
        return self.preprocess(
            images,
            patch_size=patch_size,
            max_soft_tokens=max_soft_tokens,
            pooling_kernel_size=pooling_kernel_size,
        )
