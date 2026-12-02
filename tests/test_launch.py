"""Tests of the one-machine launcher and the platform scripts, without drivers."""

import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from eqe import launch

ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = ROOT / "launchers"


def test_port_check_sees_listeners_but_not_closed_connections() -> None:
    """A listening port is in use; a port left in TIME_WAIT is not."""
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert launch.port_in_use(port)
        with socket.create_connection(("127.0.0.1", port)):
            accepted, _ = server.accept()
            # Closing the accepted side first leaves the port in TIME_WAIT.
            accepted.close()
    assert not launch.port_in_use(port)


def test_config_comes_from_the_option_or_environment(monkeypatch, tmp_path) -> None:
    """--config is required unless EQE_CONFIG is set; a missing file stops."""
    monkeypatch.delenv("EQE_CONFIG", raising=False)
    with pytest.raises(SystemExit):
        launch.parser().parse_args([])
    monkeypatch.setenv("EQE_CONFIG", str(tmp_path / "setup.toml"))
    arguments = launch.parser().parse_args([])
    assert Path(arguments.config) == tmp_path / "setup.toml"
    assert arguments.browser and arguments.server_port == 8000
    with pytest.raises(SystemExit) as caught:
        launch.main([], launcher=lambda *args: pytest.fail("must not start"))
    assert caught.value.code == 2


def test_services_listen_on_localhost_only(tmp_path) -> None:
    """Both services bind 127.0.0.1, and the GUI opens a browser on request."""
    launcher = launch.Launcher(tmp_path / "setup.toml", 8001, 8081, browser=True)
    server, gui = launcher.server_command(), launcher.gui_command()
    assert server[server.index("--host") + 1] == "127.0.0.1"
    assert gui[gui.index("--host") + 1] == "127.0.0.1"
    assert gui[gui.index("--backend") + 1] == "http://127.0.0.1:8001"
    assert "--show" in gui
    quiet = launch.Launcher(tmp_path / "setup.toml", 8001, 8081, browser=False)
    assert "--show" not in quiet.gui_command()


def test_refuses_ports_already_in_use(tmp_path) -> None:
    """A taken port stops the launcher before anything starts."""
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        launcher = launch.Launcher(tmp_path / "setup.toml", port, port + 1, False)
        assert launcher.run() == 2
    assert launcher.server is None


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not installed")
@pytest.mark.parametrize("name", ["start-eqe-linux.sh", "start-eqe-macos.command"])
def test_shell_launchers_are_valid_and_executable(name: str) -> None:
    """The Linux and macOS scripts parse and are executable in git."""
    path = LAUNCHERS / name
    subprocess.run(["bash", "-n", str(path)], check=True)
    mode = subprocess.run(
        ["git", "ls-files", "--stage", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    if mode:
        assert mode[0] == "100755"


def test_windows_launcher_uses_crlf_line_endings() -> None:
    """cmd.exe needs CRLF for labels and goto to work reliably."""
    data = (LAUNCHERS / "start-eqe-windows.cmd").read_bytes()
    assert b"\r\n" in data
    assert b"\n" not in data.replace(b"\r\n", b"")


def test_scripts_install_the_same_extras() -> None:
    """Every script installs the server, GUI, and drivers and runs eqe.launch."""
    for path in LAUNCHERS.iterdir():
        text = path.read_text(encoding="utf-8")
        # --inexact adds what the launcher needs without removing other extras.
        assert (
            "uv sync --locked --inexact --extra server --extra gui --extra hardware"
            in text
        )
        assert "-m eqe.launch" in text
        assert "astral.sh/uv/install" in text


def test_module_runs_as_a_program() -> None:
    """python -m eqe.launch --help works without starting anything."""
    result = subprocess.run(
        [sys.executable, "-m", "eqe.launch", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--no-browser" in result.stdout


def test_stop_during_startup_is_a_clean_exit(tmp_path, monkeypatch) -> None:
    """Ctrl-C while waiting for a service to start ends with status 0."""

    class Service:
        """A started service that exits cleanly when interrupted."""

        returncode = None

        def poll(self):
            """Report the exit status.

            Returns
            -------
            int or None
                None while running.
            """
            return self.returncode

        def send_signal(self, signum):
            """Exit cleanly on an interrupt.

            Parameters
            ----------
            signum : int
                Signal number.
            """
            self.returncode = 0

        def kill(self):
            """Exit at once."""
            self.returncode = -9

        def wait(self):
            """Return the exit status.

            Returns
            -------
            int
                Exit status.
            """
            return self.returncode

    launcher = launch.Launcher(tmp_path / "setup.toml", 0, 0, browser=False)
    monkeypatch.setattr(launch, "port_in_use", lambda port: False)
    monkeypatch.setattr(launch, "instruments_busy", lambda config: None)
    monkeypatch.setattr(launch.subprocess, "Popen", lambda *a, **k: Service())

    def interrupted(url, process, timeout=120.0, cancelled=lambda: False):
        """Simulate Ctrl-C arriving while the launcher waits.

        Parameters
        ----------
        url : str
            Ignored.
        process : object
            Ignored.
        timeout : float, optional
            Ignored.
        cancelled : callable, optional
            Ignored.

        Returns
        -------
        bool
            False, as the wait was cancelled.
        """
        launcher.request_stop(2, None)
        return False

    monkeypatch.setattr(launch, "wait_until_ready", interrupted)
    assert launcher.run() == 0
