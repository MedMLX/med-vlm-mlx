"""Medical text-generation HTTP service."""

from med_vlm_mlx.server.app import app
from med_vlm_mlx.server.cli import main

__all__ = ["app", "main"]
