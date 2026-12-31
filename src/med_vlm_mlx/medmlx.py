"""Native MedMLX declarations, runner, and cohort loader for MedGemma 1/1.5 and 2.

Imports stay light at module load so ``medmlx models`` discovers both models
without importing MLX or Transformers.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self, cast

from medmlx_core.declarations import EstimateImage, InputOption, ModelDeclaration
from medmlx_core.errors import (
    AssetNotReadyError,
    InvalidInputError,
    MissingDependencyError,
    ModelExecutionError,
)
from medmlx_core.files import PathLike, input_file, output_targets, publish
from medmlx_core.outputs import RunResult as _RunResult
from medmlx_core.outputs import artifact
from medmlx_core.timing import measure_stage
from medmlx_core.weights import weights_revision

if TYPE_CHECKING:
    from med_vlm_mlx.session import Session

type ModelId = Literal["medgemma", "medgemma-2"]
type RunResult = _RunResult[dict[str, object]]
type _ImageStamp = tuple[Path, int, int, int, int, int]

OUTPUT_NAME = "report.json"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
_ARCHITECTURES: dict[str, str] = {
    "medgemma": "gemma3",
    "medgemma-2": "gemma4",
}
# Measured peak MLX memory in decimal GB from the README memory table.
_VARIANT_PEAK_GB: dict[str, float] = {
    "gemma3-4b": 4.5,
    "gemma3-27b": 18.0,
    "gemma4-e4b": 6.6,
    "gemma4-26b-a4b": 16.9,
}
_INPUT_REQUIREMENTS: list[InputOption] = [
    {"images": {"image_path": {"modality": modality}}}
    for modality in (
        "X-ray",
        "CT",
        "MRI",
        "dermatology",
        "ophthalmology",
        "fundus",
        "histopathology",
    )
]

MEDGEMMA: ModelDeclaration = {
    "id": "medgemma",
    "label": "MedGemma",
    "task": "report-generation",
    "run": "med_vlm_mlx.medmlx:run",
    "validate_arguments": "med_vlm_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "med_vlm_mlx.medmlx:estimate_peak_bytes",
    "input_requirements": _INPUT_REQUIREMENTS,
    "cohort": "med_vlm_mlx.medmlx:load_model",
    "summary": "Generate text from a local PNG or JPEG with MedGemma 1 or 1.5 (Gemma 3).",
    "setup_supported": False,
    "peak_memory_gb": 4.5,
    "example_arguments": {
        "image_path": "chest_xray.png",
        "weights_path": "medgemma",
        "prompt": "Describe the image.",
        "output_dir": "report",
    },
}

MEDGEMMA_2: ModelDeclaration = {
    "id": "medgemma-2",
    "label": "MedGemma 2",
    "task": "report-generation",
    "run": "med_vlm_mlx.medmlx:run",
    "validate_arguments": "med_vlm_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "med_vlm_mlx.medmlx:estimate_peak_bytes",
    "input_requirements": _INPUT_REQUIREMENTS,
    "cohort": "med_vlm_mlx.medmlx:load_model",
    "summary": "Generate text from a local PNG or JPEG with MedGemma 2 E4B or 26B-A4B (Gemma 4).",
    "setup_supported": False,
    "peak_memory_gb": 6.6,
    "example_arguments": {
        "image_path": "chest_xray.png",
        "weights_path": "medgemma2",
        "prompt": "Describe the image.",
        "output_dir": "report",
    },
}


def estimate_peak_bytes(
    *,
    arguments: Mapping[str, object],
    images: Sequence[EstimateImage],
    device: Mapping[str, object],
) -> int | None:
    """Estimate peak MLX memory from the model variant and local weight sizes."""
    del images, device
    weights_path = arguments.get("weights_path")
    if not isinstance(weights_path, str | Path) or not str(weights_path).strip():
        return None
    try:
        config_path = Path(weights_path).expanduser() / "config.json"
        raw_config: object = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    match raw_config:
        case {
            "model_type": "gemma4",
            "text_config": {"num_experts": int() as num_experts},
        } if not isinstance(num_experts, bool) and num_experts > 0:
            variant = "gemma4-26b-a4b"
        case {"model_type": "gemma4"}:
            variant = "gemma4-e4b"
        case {
            "model_type": "gemma3",
            "text_config": {"hidden_size": int() as hidden_size},
        } if not isinstance(hidden_size, bool) and hidden_size >= 4096:
            variant = "gemma3-27b"
        case {"model_type": "gemma3"}:
            variant = "gemma3-4b"
        case _:
            return None
    # The measured peaks use 4-bit weights. Reserve additional working space
    # when the local checkpoint uses a larger representation.
    try:
        weights = sum(p.stat().st_size for p in config_path.parent.glob("*.safetensors"))
    except OSError:
        return None
    return max(round(_VARIANT_PEAK_GB[variant] * 1_000_000_000), weights + weights // 5)


def _expected_architecture(model: str) -> str:
    architecture = _ARCHITECTURES.get(model)
    if architecture is None:
        raise InvalidInputError(
            f"model must be one of {', '.join(_ARCHITECTURES)}: {model!r}"
        )
    return architecture


def _admit_checkpoint(weights_path: PathLike, expected_architecture: str) -> Path:
    """Validate local checkpoint directory and declared architecture before loading MLX."""
    folder = Path(weights_path).expanduser().absolute()
    if not folder.is_dir():
        raise AssetNotReadyError(f"weights_path must be an existing local folder: {folder}")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        file = folder / name
        if not file.is_file() or file.stat().st_size == 0:
            raise AssetNotReadyError(
                f"Local checkpoint at {folder} requires non-empty {name}"
            )
    try:
        raw_config: object = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AssetNotReadyError(
            f"Checkpoint config.json at {folder} is unreadable: {error}"
        ) from error
    if not isinstance(raw_config, dict):
        raise AssetNotReadyError(f"Checkpoint config.json at {folder} must be a JSON object")
    config = cast(dict[str, object], raw_config)
    if config.get("model_type") != expected_architecture:
        raise InvalidInputError(
            f"Expected model_type={expected_architecture!r}, found {config.get('model_type')!r}"
        )
    weights = list(folder.glob("*.safetensors"))
    if not weights or any(path.stat().st_size == 0 for path in weights):
        raise AssetNotReadyError(
            f"Local checkpoint at {folder} requires non-empty safetensors weights"
        )
    return folder


def _image_stamp(image: Path) -> _ImageStamp:
    """Return resolved path and POSIX file metadata so cache reuse never crosses images."""
    resolved = image.resolve()
    stat = resolved.stat()
    return (
        resolved,
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def _validate_options(
    prompt: object,
    max_new_tokens: object,
    overwrite: object,
    reuse_cache: object,
) -> None:
    """Check pure MedGemma text and generation options without reading files."""
    if not isinstance(overwrite, bool):
        raise InvalidInputError("overwrite must be a boolean")
    if not isinstance(reuse_cache, bool):
        raise InvalidInputError("reuse_cache must be a boolean")
    if (
        not isinstance(max_new_tokens, int)
        or isinstance(max_new_tokens, bool)
        or not 1 <= max_new_tokens <= 2048
    ):
        raise InvalidInputError("max_new_tokens must be an integer in [1, 2048]")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16384:
        raise InvalidInputError(
            "prompt must contain nonblank text of at most 16384 characters"
        )


def validate_arguments(
    *,
    prompt: object,
    max_new_tokens: object = 2000,
    overwrite: object = False,
    reuse_cache: object = False,
    model: object = None,
    image_path: object = None,
    **_: object,
) -> None:
    """Check MedGemma options and image suffix without touching the filesystem."""
    if model is not None:
        if not isinstance(model, str):
            raise InvalidInputError(
                f"model must be one of {', '.join(_ARCHITECTURES)}: {model!r}"
            )
        _expected_architecture(model)
    _validate_options(prompt, max_new_tokens, overwrite, reuse_cache)
    if image_path is not None:
        if not isinstance(image_path, str | Path):
            raise InvalidInputError("image_path must be a local PNG or JPEG file")
        if Path(image_path).suffix.lower() not in IMAGE_SUFFIXES:
            raise InvalidInputError("image_path must be a local PNG or JPEG file")


def _validate_run_inputs(
    image_path: PathLike,
    prompt: str,
    output_dir: PathLike,
    max_new_tokens: int,
    overwrite: bool,
    checkpoint: Path,
    *,
    reuse_cache: bool = False,
) -> tuple[Path, Path]:
    _validate_options(prompt, max_new_tokens, overwrite, reuse_cache)
    image = input_file("image_path", image_path)
    if image.suffix.lower() not in IMAGE_SUFFIXES:
        raise InvalidInputError("image_path must be an existing local PNG or JPEG file")
    targets = output_targets(
        output_dir,
        {"report": OUTPUT_NAME},
        overwrite=overwrite,
        inputs=[image, checkpoint],
    )
    target = targets["report"]
    if target.resolve().is_relative_to(checkpoint.resolve()):
        raise InvalidInputError("output_dir must stay outside weights_path")
    return image, target


@measure_stage("loading")
def _open_session(checkpoint: Path) -> Session:
    try:
        from med_vlm_mlx.session import Session
    except ImportError as error:
        raise MissingDependencyError(str(error)) from error
    try:
        return Session(checkpoint, strict=True, local_files_only=True)
    except InvalidInputError:
        raise
    except RuntimeError as error:
        if "Metal" in str(error):
            raise MissingDependencyError(str(error)) from error
        raise ModelExecutionError(str(error)) from error
    except (OSError, ValueError, KeyError) as error:
        raise AssetNotReadyError(
            f"Cannot load MedGemma weights from {checkpoint}: {error}"
        ) from error


def _execute_report(
    session: Session,
    *,
    model_id: str,
    checkpoint: Path,
    revision: str | None,
    image: Path,
    prompt: str,
    max_new_tokens: int,
    target: Path,
    reuse_cache: bool = False,
) -> RunResult:
    try:
        with measure_stage("inference"):
            result = session.generate(
                prompt,
                image=image,
                max_tokens=max_new_tokens,
                temperature=0.0,
                prefill_step_size=64,
                reuse_cache=reuse_cache,
            )
    except InvalidInputError:
        raise
    except (ValueError, RuntimeError, TypeError) as error:
        raise ModelExecutionError(f"MedGemma generation failed: {error}") from error
    if not result.text.strip():
        raise ModelExecutionError("MedGemma generated no text")
    report: dict[str, object] = {
        "model_id": model_id,
        "model_dir": str(checkpoint),
        "image_path": str(image),
        "text": result.text,
        "finish_reason": result.finish_reason,
        "prompt_tokens": result.prompt_tokens,
        "cached_tokens": result.cached_tokens,
        "generation_tokens": result.generation_tokens,
        "peak_memory_gb": round(result.peak_memory, 3),
        "weights_revision": revision,
    }
    with measure_stage("writing"):
        payload = json.dumps(report, allow_nan=False, indent=2) + "\n"
        publish({target: lambda partial: partial.write_text(payload, encoding="utf-8")})
    artifacts = {"report": artifact(kind="report", coordinate_space="not_applicable")}
    return {
        "outputs": {"report": str(target.resolve())},
        "artifacts": artifacts,
        "details": report,
    }


class MedGemmaModel:
    """One loaded MedGemma session reused across cohort cases until :meth:`close`."""

    def __init__(
        self,
        *,
        model: ModelId,
        weights_path: PathLike,
        reuse_cache: bool = False,
    ) -> None:
        if type(cast(object, reuse_cache)) is not bool:
            raise InvalidInputError("reuse_cache must be a boolean")
        architecture = _expected_architecture(model)
        checkpoint = _admit_checkpoint(weights_path, architecture)
        self._model_id = model
        self._checkpoint = checkpoint
        self._revision = weights_revision(checkpoint)
        self._reuse_cache = reuse_cache
        self._cached_image_stamp: _ImageStamp | None = None
        self._session: Session | None = _open_session(checkpoint)

    def clear_cache(self) -> None:
        """Reset prompt KV and vision caches while keeping model weights resident."""
        session = self._session
        if session is None:
            raise RuntimeError("MedGemma model is closed")
        self._cached_image_stamp = None
        session.clear_cache()

    def run(
        self,
        *,
        image_path: PathLike,
        prompt: str,
        output_dir: PathLike,
        max_new_tokens: int = 2000,
        overwrite: bool = False,
        reuse_cache: bool | None = None,
    ) -> RunResult:
        """Generate a report for one case with the loaded checkpoint.

        When ``reuse_cache`` is true (or defaults to true from :func:`load_model`),
        the session reuses vision features and shared prompt KV prefixes across
        repeated prompts on the same unchanged image file, and automatically clears
        cached state whenever ``image_path`` changes on disk or switches images.
        """
        session = self._session
        if session is None:
            raise RuntimeError("MedGemma model is closed")
        use_cache = self._reuse_cache if reuse_cache is None else reuse_cache
        image, target = _validate_run_inputs(
            image_path,
            prompt,
            output_dir,
            max_new_tokens,
            overwrite,
            self._checkpoint,
            reuse_cache=use_cache,
        )
        stamp: _ImageStamp | None = None
        if use_cache:
            stamp = _image_stamp(image)
            if self._cached_image_stamp is not None and self._cached_image_stamp != stamp:
                session.clear_cache()
                self._cached_image_stamp = None
        elif self._cached_image_stamp is not None:
            session.clear_cache()
            self._cached_image_stamp = None
        try:
            result = _execute_report(
                session,
                model_id=self._model_id,
                checkpoint=self._checkpoint,
                revision=self._revision,
                image=image,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                target=target,
                reuse_cache=use_cache,
            )
        except Exception:
            if use_cache:
                self._cached_image_stamp = None
            raise
        if use_cache:
            self._cached_image_stamp = stamp
        return result

    def close(self) -> None:
        """Release the loaded weights and MLX memory."""
        self._cached_image_stamp = None
        if self._session is not None:
            self._session.close()
            self._session = None

    def __enter__(self) -> Self:
        if self._session is None:
            raise RuntimeError("MedGemma model is closed")
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def load_model(
    *,
    model: ModelId,
    weights_path: PathLike,
    reuse_cache: bool = False,
) -> MedGemmaModel:
    """Load MedGemma once for a MedMLX cohort or sequential local runs."""
    return MedGemmaModel(model=model, weights_path=weights_path, reuse_cache=reuse_cache)


def run(
    *,
    model: ModelId,
    image_path: PathLike,
    prompt: str,
    output_dir: PathLike,
    weights_path: PathLike,
    max_new_tokens: int = 2000,
    overwrite: bool = False,
    reuse_cache: bool = False,
) -> RunResult:
    """Generate a JSON report from one local PNG or JPEG using a local MedGemma checkpoint.

    Decoding is greedy (temperature 0) with a 64-token prefill chunk on Metal.
    Weights stay local and offline; download them ahead of time and pass their
    folder as ``weights_path``.

    Args:
        model: ``"medgemma"`` (Gemma 3) or ``"medgemma-2"`` (Gemma 4); filled by MedMLX.
        image_path: Existing local PNG or JPEG file.
        prompt: Question or instruction for the image, up to 16384 characters.
        output_dir: Directory for ``report.json``, outside ``weights_path``.
        weights_path: Local MLX safetensors checkpoint directory matching the model family.
        max_new_tokens: Maximum generated tokens, from 1 to 2048 (default 2000).
        overwrite: Replace an existing ``report.json`` atomically when true.
        reuse_cache: Reuse vision and prompt KV caches across repeated prompts on the
            same image when running through a persistent :class:`MedGemmaModel`
            (default ``False``).

    Returns:
        ``{"outputs": {"report"}, "artifacts": {"report"}, "details": ...}``
        pointing to the written ``report.json``.
    """
    architecture = _expected_architecture(model)
    checkpoint = _admit_checkpoint(weights_path, architecture)
    image, target = _validate_run_inputs(
        image_path,
        prompt,
        output_dir,
        max_new_tokens,
        overwrite,
        checkpoint,
        reuse_cache=reuse_cache,
    )
    with load_model(model=model, weights_path=checkpoint, reuse_cache=reuse_cache) as loaded:
        return loaded.run(
            image_path=image,
            prompt=prompt,
            output_dir=target.parent,
            max_new_tokens=max_new_tokens,
            overwrite=overwrite,
            reuse_cache=reuse_cache,
        )


__all__ = [
    "MEDGEMMA",
    "MEDGEMMA_2",
    "MedGemmaModel",
    "estimate_peak_bytes",
    "load_model",
    "run",
    "validate_arguments",
]
