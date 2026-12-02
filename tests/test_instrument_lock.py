"""Tests of the machine-wide instrument lock and the programs that take it."""

import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from eqe import launch
from eqe.experiment.config import load_experiment_config
from eqe.instruments.lock import (
    InstrumentLock,
    InstrumentsBusy,
    default_lock_path,
    describe_holder,
    read_holder,
)
from examples.experiment_cli import main as cli_main

ROOT = Path(__file__).resolve().parents[1]
HARDWARE = ROOT / "examples" / "experiment.toml"
VIRTUAL = ROOT / "examples" / "virtual-experiment.toml"

HOLDER = """
import sys, time
from pathlib import Path
from eqe.instruments.lock import InstrumentLock
lock = InstrumentLock(Path(sys.argv[1]), program="holder")
lock.acquire()
print("held", flush=True)
time.sleep(60)
"""


@pytest.fixture
def lock_path() -> Path:
    """Return the private lock file the test suite uses.

    Returns
    -------
    pathlib.Path
        Path from EQE_INSTRUMENT_LOCK, set in conftest.py.
    """
    return Path(os.environ["EQE_INSTRUMENT_LOCK"])


def hold_in_another_process(path: Path) -> subprocess.Popen:
    """Start a process that holds the lock until killed.

    Parameters
    ----------
    path : pathlib.Path
        Lock file.

    Returns
    -------
    subprocess.Popen
        The holder, already holding the lock.
    """
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(path)],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None
    assert holder.stdout.readline().strip() == "held"
    return holder


def test_second_holder_is_refused_with_owner_details(lock_path: Path) -> None:
    """Only one holder at a time; the refusal names the holder."""
    first = InstrumentLock(lock_path, program="eqe-server", url="http://127.0.0.1:8000")
    with first:
        with pytest.raises(InstrumentsBusy) as caught:
            InstrumentLock(lock_path, program="experiment_cli.py").acquire()
        message = str(caught.value)
        assert "eqe-server run by" in message
        assert f"PID {os.getpid()}" in message
        assert "http://127.0.0.1:8000" in message
        assert "Stop it first" in message
        holder = read_holder(lock_path)
        assert holder is not None and holder["program"] == "eqe-server"
    assert read_holder(lock_path) is None
    with InstrumentLock(lock_path):
        pass


def test_lock_is_released_when_the_holder_crashes(lock_path: Path) -> None:
    """A killed holder leaves no stale lock behind."""
    holder = hold_in_another_process(lock_path)
    try:
        with pytest.raises(InstrumentsBusy, match="holder run by"):
            InstrumentLock(lock_path).acquire()
    finally:
        holder.kill()
        holder.wait()
    for _ in range(50):
        try:
            with InstrumentLock(lock_path):
                break
        except InstrumentsBusy:
            time.sleep(0.1)
    else:
        pytest.fail("the lock stayed held after its holder was killed")


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs a read-only file that the current user cannot write",
)
def test_read_only_lock_file_still_locks(tmp_path: Path) -> None:
    """A lock file created by another account, readable only, still works."""
    path = tmp_path / "instruments.lock"
    path.write_text("")
    path.chmod(0o444)
    with InstrumentLock(path):
        with pytest.raises(InstrumentsBusy):
            InstrumentLock(path).acquire()


def test_messages_without_owner_details() -> None:
    """A holder without a readable record is still explained."""
    assert "another program" in describe_holder(None)


def test_default_location_is_shared_by_every_account() -> None:
    """The default lock sits outside any user's home folder."""
    path = default_lock_path()
    assert Path.home() not in path.parents
    if sys.platform == "win32":
        assert path.parts[-2:] == ("eqe", "instruments.lock")
    else:
        assert path == Path("/tmp/eqe-instruments.lock")


def test_configuration_chooses_the_lock(tmp_path: Path, monkeypatch) -> None:
    """Hardware configurations lock; the path comes from config, then env."""
    hardware = load_experiment_config(HARDWARE)
    assert hardware.uses_hardware
    assert hardware.lock_path() == Path(os.environ["EQE_INSTRUMENT_LOCK"])
    monkeypatch.delenv("EQE_INSTRUMENT_LOCK")
    assert hardware.lock_path() == default_lock_path()
    virtual = load_experiment_config(VIRTUAL)
    assert not virtual.uses_hardware and virtual.lock("x") is None
    text = HARDWARE.read_text(encoding="utf-8").replace(
        'output_directories = ["measurements"]',
        'output_directories = ["measurements"]\ninstrument_lock = "locks/eqe.lock"',
    )
    (tmp_path / "setup.toml").write_text(text, encoding="utf-8")
    for name in ("reference-si.csv", "reference-ge.csv"):
        (tmp_path / name).write_bytes((ROOT / "examples" / name).read_bytes())
    custom = load_experiment_config(tmp_path / "setup.toml")
    assert custom.lock_path() == tmp_path / "locks" / "eqe.lock"


def test_server_refuses_to_start_while_locked(lock_path: Path) -> None:
    """A second eqe-server exits with the holder's details."""
    with InstrumentLock(lock_path, program="eqe-server"):
        result = subprocess.run(
            [sys.executable, "-m", "eqe.server.cli", "--config", str(HARDWARE)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    assert result.returncode == 2
    assert "EQE is already using the instruments: eqe-server run by" in result.stderr


def test_cli_command_refuses_while_locked(lock_path: Path, capsys) -> None:
    """The experiment CLI exits before connecting when the lock is held."""
    argv = ["experiment_cli.py", "--config", str(HARDWARE), "utility", "chopper"]
    with (
        InstrumentLock(lock_path, program="eqe-server"),
        patch("sys.argv", argv),
        patch("examples.experiment_cli.build_instruments"),
        patch("examples.experiment_cli.InstrumentSession") as session,
        pytest.raises(SystemExit) as caught,
    ):
        cli_main()
    assert caught.value.code == 2
    assert "already using the instruments" in capsys.readouterr().err
    session.assert_not_called()


def test_cli_holds_the_lock_while_running(lock_path: Path) -> None:
    """While a CLI command runs, others are refused; afterwards it is free."""
    argv = ["experiment_cli.py", "--config", str(HARDWARE), "utility", "chopper"]
    seen = []

    def run_utility(*args, **kwargs):
        """Check that the lock is held while the command works.

        Parameters
        ----------
        *args, **kwargs : object
            Ignored.

        Returns
        -------
        dict
            Applied values.
        """
        with pytest.raises(InstrumentsBusy, match="experiment_cli.py run by"):
            InstrumentLock(lock_path).acquire()
        seen.append(True)
        return {}

    with (
        patch("sys.argv", argv),
        patch("examples.experiment_cli.build_instruments"),
        patch("examples.experiment_cli.InstrumentSession"),
        patch("examples.experiment_cli.run_utility", run_utility),
    ):
        cli_main()
    assert seen == [True]
    with InstrumentLock(lock_path):
        pass


def test_launcher_explains_a_held_lock_before_starting(lock_path: Path) -> None:
    """The launcher refuses with the holder's details and starts nothing."""
    with InstrumentLock(lock_path, program="eqe-server"):
        message = launch.instruments_busy(HARDWARE)
        assert message is not None and "eqe-server run by" in message
        launcher = launch.Launcher(HARDWARE, 1, 2, browser=False)
        assert launcher.run() == 2
        assert launcher.server is None
    assert launch.instruments_busy(HARDWARE) is None
    assert launch.instruments_busy(VIRTUAL) is None
