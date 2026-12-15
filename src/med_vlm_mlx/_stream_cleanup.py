"""MLX stream lifecycle helpers."""

import sys


def clear_mlx_streams() -> None:
    """Release streams owned by the current thread once MLX has been imported."""
    # Exit hooks run for every import of the package; loading MLX only to
    # release streams that were never created would be wasted work.
    if "mlx.core" not in sys.modules:
        return
    import mlx.core as mx

    mx.clear_streams()
