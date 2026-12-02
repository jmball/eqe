"""Shared pytest configuration."""

import os
import tempfile
from pathlib import Path


def pytest_configure() -> None:
    """Keep tests away from the real machine-wide instrument lock.

    Tests and the processes they start use a private lock file, so running the
    suite on a lab computer never blocks, or is blocked by, a real eqe-server.
    """
    private = Path(tempfile.mkdtemp(prefix="eqe-test-lock-")) / "instruments.lock"
    os.environ["EQE_INSTRUMENT_LOCK"] = str(private)
