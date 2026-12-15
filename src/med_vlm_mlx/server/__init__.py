"""Medical text-generation HTTP service."""

from __future__ import annotations

from medmlx_core.errors import MissingDependencyError

_SERVER_PACKAGES = frozenset({"fastapi", "starlette", "uvicorn"})

try:
    from med_vlm_mlx.server.app import app
    from med_vlm_mlx.server.cli import main
except ModuleNotFoundError as error:
    top_level = (error.name or "").partition(".")[0]
    if top_level in _SERVER_PACKAGES:
        raise MissingDependencyError(
            f"The med-vlm-mlx HTTP server requires optional dependency {top_level!r}; "
            "install med-vlm-mlx[server].",
            extra="server",
            hint="Install med-vlm-mlx[server]",
        ) from error
    raise

__all__ = ["app", "main"]
