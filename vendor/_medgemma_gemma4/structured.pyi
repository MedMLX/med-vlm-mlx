from collections.abc import Callable
import mlx.core as mx
from med_vlm_mlx.contracts import JSONObject

def build_json_schema_logits_processor(
    tokenizer: object, schema: JSONObject
) -> Callable[[mx.array, mx.array], mx.array]: ...
