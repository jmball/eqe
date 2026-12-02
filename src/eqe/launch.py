"""Start the experiment server and GUI together on one machine: eqe-launch.

The launcher starts eqe-server, waits until it answers, starts eqe-gui, and
opens the page in the default browser. Both listen only on 127.0.0.1.

Stopping is designed around the server's cleanup. The two services run in
their own process groups, so a Ctrl-C in the terminal reaches only the
launcher. The launcher then interrupts the GUI and the server, in that order,
and waits for the server however long its cleanup takes (a running scan is
stopped and its outputs switched off first). A second Ctrl-C forces an
immediate exit, which may leave outputs on. On Linux and macOS, closing the
terminal window is handled the same way as Ctrl-C. On Windows, closing the
console window ends every process at once without cleanup, so stop with Ctrl-C.

The core library does not import this module; it needs the server and gui
extras, and the hardware extra for real or virtual instruments.
"""

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

HOST = "127.0.0.1"
WINDOWS = sys.platform == "win32"


def say(message: str) -> None:
    """Print a launcher message, ignoring a terminal that has gone away.

    Parameters
    ----------
    message : str
        Text to print.
    """
    try:
        print(f"[eqe-launch] {message}", flush=True)
    except OSError:
        pass


def port_in_use(port: int, host: str = HOST) -> bool:
    """Report whether a local TCP port is already taken.

    Parameters
    ----------
    port : int
        Port number.
    host : str, optional
        Interface; default 127.0.0.1.

    Returns
    -------
    bool
        True if binding the port fails.
    """
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        if not WINDOWS:
            # As uvicorn does, so a port left in TIME_WAIT by a just-stopped
            # service counts as free. (On Windows the option would allow
            # binding a port that another process is actively using.)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return True
    return False


def service_options() -> dict[str, Any]:
    """Return Popen options that keep terminal signals away from a service.

    Returns
    -------
    dict
        start_new_session on Linux and macOS, or a new process group on
        Windows, so only the launcher receives Ctrl-C and window hangups.
    """
    if WINDOWS:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def interrupt(process: subprocess.Popen) -> None:
    """Ask a service to shut down gracefully, as Ctrl-C would.

    Parameters
    ----------
    process : subprocess.Popen
        Running service. On Windows, Ctrl+Break is sent to its process group,
        which uvicorn handles like Ctrl-C.
    """
    if process.poll() is not None:
        return
    try:
        if WINDOWS:
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            process.send_signal(signal.SIGINT)
    except OSError:
        pass


def wait_until_ready(
    url: str,
    process: subprocess.Popen,
    timeout: float = 120.0,
    cancelled: Callable[[], bool] = lambda: False,
) -> bool:
    """Wait for a service to answer, or for it to exit.

    Parameters
    ----------
    url : str
        URL answering 200 once the service is ready.
    process : subprocess.Popen
        The service.
    timeout : float, optional
        Seconds to wait.
    cancelled : callable, optional
        Returns True to stop waiting, such as after Ctrl-C.

    Returns
    -------
    bool
        True when ready; False if the service exited, never answered, or the
        wait was cancelled.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None or cancelled():
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.25)
    return False


def instruments_busy(config: Path) -> str | None:
    """Check the instrument lock before starting anything.

    The server takes the lock itself; this check only lets the launcher explain
    a refusal before starting any process.

    Parameters
    ----------
    config : pathlib.Path
        Experiment configuration.

    Returns
    -------
    str or None
        Who is using the instruments and what to do, or None when they are
        free, the configuration is all-virtual, or it cannot be read (the
        server then reports the problem).
    """
    from .experiment.config import load_experiment_config
    from .instruments.lock import InstrumentsBusy

    try:
        lock = load_experiment_config(config).lock("eqe-launch")
    except (OSError, TypeError, ValueError):
        return None
    if lock is None:
        return None
    try:
        lock.acquire()
    except InstrumentsBusy as error:
        return str(error)
    except OSError:
        return None
    lock.release()
    return None


class Launcher:
    """Run the server and GUI and shut them down in a safe order.

    Parameters
    ----------
    config : pathlib.Path
        Experiment configuration for the server.
    server_port, gui_port : int
        Local ports.
    browser : bool
        Open the page in the default browser.
    python : str, optional
        Interpreter running the services; default this one.
    """

    def __init__(
        self,
        config: Path,
        server_port: int,
        gui_port: int,
        browser: bool,
        python: str = sys.executable,
    ) -> None:
        self.config = config
        self.server_port = server_port
        self.gui_port = gui_port
        self.browser = browser
        self.python = python
        self.server: subprocess.Popen | None = None
        self.gui: subprocess.Popen | None = None
        self.stopping = False
        self.forced = False

    @property
    def backend(self) -> str:
        """Return the server's URL.

        Returns
        -------
        str
            http://127.0.0.1:PORT.
        """
        return f"http://{HOST}:{self.server_port}"

    @property
    def page(self) -> str:
        """Return the GUI's URL.

        Returns
        -------
        str
            http://127.0.0.1:PORT.
        """
        return f"http://{HOST}:{self.gui_port}"

    def server_command(self) -> list[str]:
        """Build the server command.

        Returns
        -------
        list of str
            Command line.
        """
        return [
            self.python,
            "-m",
            "eqe.server.cli",
            "--config",
            str(self.config),
            "--host",
            HOST,
            "--port",
            str(self.server_port),
        ]

    def gui_command(self) -> list[str]:
        """Build the GUI command.

        Returns
        -------
        list of str
            Command line; includes --show to open the browser when requested.
        """
        command = [
            self.python,
            "-m",
            "eqe.gui.cli",
            "--backend",
            self.backend,
            "--host",
            HOST,
            "--port",
            str(self.gui_port),
        ]
        if self.browser:
            command.append("--show")
        return command

    def request_stop(self, signum: int, frame: object) -> None:
        """Handle Ctrl-C, termination, or hangup: stop once, force on repeat.

        Parameters
        ----------
        signum : int
            Signal number.
        frame : object
            Interrupted frame (unused).
        """
        if self.stopping:
            self.forced = True
            say("Second interrupt: exiting now; outputs may be left on.")
            for process in (self.gui, self.server):
                if process is not None and process.poll() is None:
                    process.kill()
            return
        self.stopping = True
        say("Stopping: the server finishes any cleanup first; please wait.")

    def install_handlers(self) -> None:
        """Route Ctrl-C, termination, and hangup to request_stop."""
        names = ["SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK"]
        for name in names:
            number = getattr(signal, name, None)
            if number is not None:
                signal.signal(number, self.request_stop)

    def shutdown(self) -> int:
        """Stop the GUI, then the server, waiting for the server's cleanup.

        Returns
        -------
        int
            The server's exit status, or 1 if it was killed or is missing.
        """
        for process, label in ((self.gui, "GUI"), (self.server, "server")):
            if process is None or process.poll() is not None:
                continue
            say(f"Stopping the {label}...")
            interrupt(process)
            while process.poll() is None and not self.forced:
                time.sleep(0.2)
            if process.poll() is None:
                process.kill()
                process.wait()
        if self.server is None or self.forced:
            return 1
        if self.server.returncode in (0, -signal.SIGINT):
            return 0
        say(f"The server exited with status {self.server.returncode}.")
        return 1

    def run(self) -> int:
        """Start both services and supervise them until stopped.

        Returns
        -------
        int
            Exit status: 0 after a normal stop, otherwise nonzero.
        """
        busy = instruments_busy(self.config)
        if busy is not None:
            say(busy)
            return 2
        for port, label in ((self.server_port, "server"), (self.gui_port, "GUI")):
            if port_in_use(port):
                say(
                    f"Port {port} for the {label} is in use by another program, "
                    "perhaps an EQE with a virtual configuration. Close it, or "
                    f"choose another port with --{label.lower()}-port."
                )
                return 2
        self.install_handlers()
        say(f"Starting the server with {self.config}...")
        self.server = subprocess.Popen(self.server_command(), **service_options())
        if not wait_until_ready(
            f"{self.backend}/config", self.server, cancelled=lambda: self.stopping
        ):
            if self.stopping:
                # Interrupted while starting: a clean stop is not a failure.
                return self.shutdown()
            say("The server did not start; see its messages above.")
            self.shutdown()
            return 1
        say("Starting the GUI...")
        self.gui = subprocess.Popen(self.gui_command(), **service_options())
        if not wait_until_ready(self.page, self.gui, cancelled=lambda: self.stopping):
            if self.stopping:
                return self.shutdown()
            say("The GUI did not start; see its messages above.")
            self.shutdown()
            return 1
        say(f"Ready: open {self.page} in a browser. Server: {self.backend}")
        say(
            "Press Ctrl-C here to stop. "
            + (
                "Do not close this window while a scan runs: that ends the "
                "server without cleanup."
                if WINDOWS
                else "Closing this window also stops EQE safely."
            )
        )
        while not self.stopping:
            for process, label in ((self.server, "server"), (self.gui, "GUI")):
                if process.poll() is not None:
                    say(f"The {label} exited unexpectedly; stopping.")
                    self.stopping = True
                    break
            time.sleep(0.5)
        return self.shutdown()


def parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser for eqe-launch.
    """
    result = argparse.ArgumentParser(
        prog="eqe-launch",
        description=(
            "Start the EQE server and GUI on this machine and open the page in "
            "the default browser. Press Ctrl-C to stop."
        ),
    )
    result.add_argument(
        "--config",
        type=Path,
        default=os.environ.get("EQE_CONFIG"),
        required="EQE_CONFIG" not in os.environ,
        help="Experiment TOML (default: the EQE_CONFIG environment variable)",
    )
    result.add_argument(
        "--server-port", type=int, default=8000, help="Server port (8000)"
    )
    result.add_argument("--gui-port", type=int, default=8080, help="GUI port (8080)")
    result.add_argument(
        "--no-browser",
        dest="browser",
        action="store_false",
        help="Do not open a browser",
    )
    return result


def main(
    argv: Sequence[str] | None = None,
    launcher: Callable[..., Launcher] = Launcher,
) -> None:
    """Run the launcher and exit with its status.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments excluding the program name.
    launcher : callable, optional
        Launcher factory; tests may substitute it.
    """
    arguments = parser().parse_args(argv)
    config = Path(arguments.config).expanduser().resolve()
    if not config.is_file():
        say(f"Configuration file not found: {config}")
        raise SystemExit(2)
    raise SystemExit(
        launcher(
            config, arguments.server_port, arguments.gui_port, arguments.browser
        ).run()
    )


if __name__ == "__main__":
    main()
