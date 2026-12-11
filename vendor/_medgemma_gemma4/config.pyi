from med_vlm_mlx.models.base import BaseModelConfig

class AudioConfig(BaseModelConfig): ...
class TextConfig(BaseModelConfig): ...
class VisionConfig(BaseModelConfig): ...

class ModelConfig(BaseModelConfig):
    model_type: str
    eos_token_id: int | list[int] | None
    text_config: TextConfig
    vision_config: VisionConfig
    audio_config: AudioConfig | None
