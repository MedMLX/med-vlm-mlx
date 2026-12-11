from transformers.image_processing_utils import BaseImageProcessor
from med_vlm_mlx.contracts import ProcessedInputs

class Gemma4ImageProcessor(BaseImageProcessor):
    def __init__(self, **kwargs: object) -> None: ...
    def preprocess(
        self, images: object, **kwargs: object
    ) -> tuple[ProcessedInputs, list[int]]: ...
