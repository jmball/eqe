"""Run the launcher with the virtual setup and stop it as a user would."""

import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from eqe.launch import port_in_use

ROOT = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX signals; Windows uses Ctrl+Break"
)


def free_ports(count: int) -> list[int]:
    """Pick unused local ports.

    Parameters
    ----------
    count : int
        Number of ports.

    Returns
    -------
    list of int
        Port numbers.
    """
    import socket

    ports = []
    sockets = []
    for _ in range(count):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sockets.append(sock)
        ports.append(sock.getsockname()[1])
    for sock in sockets:
        sock.close()
    return ports


@pytest.mark.parametrize("stop_signal", [signal.SIGINT, signal.SIGHUP])
def test_launcher_starts_both_and_stops_safely(tmp_path: Path, stop_signal) -> None:
    """Both services start; Ctrl-C or closing the terminal stops them cleanly."""
    for name in (
        "experiment.toml",
        "virtual-experiment.toml",
        "reference-si.csv",
        "reference-ge.csv",
    ):
        shutil.copy2(ROOT / "examples" / name, tmp_path / name)
    server_port, gui_port = free_ports(2)
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("PYTEST")
    }
    launcher = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "eqe.launch",
            "--config",
            str(tmp_path / "virtual-experiment.toml"),
            "--no-browser",
            "--server-port",
            str(server_port),
            "--gui-port",
            str(gui_port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=environment,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{gui_port}/", timeout=2):
                    break
            except OSError:
                assert launcher.poll() is None, launcher.communicate()[0]
                time.sleep(0.5)
        launcher.send_signal(stop_signal)
        output, _ = launcher.communicate(timeout=60)
    finally:
        if launcher.poll() is None:
            launcher.kill()
    assert launcher.returncode == 0, output
    assert "Stopping the server" in output
    assert not port_in_use(server_port)
    assert not port_in_use(gui_port)
