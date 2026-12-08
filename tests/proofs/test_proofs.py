"""Verify formal SMT-LIB2 invariant proofs with Z3."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).parent
PROOF_FILES = sorted(PROOFS_DIR.glob("*.smt2"))


@pytest.mark.parametrize("proof", PROOF_FILES, ids=lambda p: p.name)
def test_z3_proof_unsat(proof: Path) -> None:
    """Each SMT-LIB2 negation query must be proven unsat within the timeout."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 binary not found on PATH")
    result = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    verdicts = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert verdicts, f"{proof.name} produced no Z3 verdict"
    assert all(
        verdict == "unsat" for verdict in verdicts
    ), f"{proof.name} returned non-unsat verdicts: {verdicts}"
