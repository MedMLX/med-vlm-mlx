"""MLX stream lifecycle helpers."""

import sys


def clear_mlx_streams() -> None:
    """Release streams owned by the current thread when MLX is loaded and supports it."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return
    clear_streams = getattr(mx, "clear_streams", None)
    if clear_streams is not None:
        clear_streams()
