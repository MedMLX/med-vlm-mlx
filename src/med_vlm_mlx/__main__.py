"""Command entry points for medical inference and checkpoint conversion."""

import importlib
import sys

from medmlx_core.errors import MissingDependencyError


def main() -> None:
    """Dispatch only maintained medical runtime commands."""
    commands = ("generate", "convert", "server")
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print("Usage: med-vlm-mlx {generate,convert,server} [options]")
        return
    command = sys.argv.pop(1)
    if command not in commands:
        print(f"Unknown command {command!r}. Choose from {', '.join(commands)}.", file=sys.stderr)
        raise SystemExit(2)
    try:
        module = importlib.import_module(f"med_vlm_mlx.{command}")
    except MissingDependencyError as error:
        # One line naming the extra, in the MedMLX CLI error format.
        print(f"med-vlm-mlx: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    module.main()


if __name__ == "__main__":
    main()
