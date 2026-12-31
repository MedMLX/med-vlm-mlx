"""Server runtime state: model resources and process-wide metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from med_vlm_mlx.server.runtime_config import RuntimeConfig
from med_vlm_mlx.server.state_types import ModelResources

if TYPE_CHECKING:
    from med_vlm_mlx.server.generation import ResponseGenerator, ServerMetricsStore


@dataclass
class ServerRuntime:
    """Process-wide server state shared by routes and the worker."""

    model_cache: ModelResources | None = None
    response_generator: ResponseGenerator | None = None
    metrics: ServerMetricsStore | None = None
    config: RuntimeConfig = field(default_factory=RuntimeConfig.from_env)


runtime = ServerRuntime()


def metrics_store() -> ServerMetricsStore:
    """Require the metrics store initialized by the application before serving requests."""
    if runtime.metrics is None:
        raise RuntimeError(
            "Server metrics are unavailable before application initialization"
        )
    return runtime.metrics
