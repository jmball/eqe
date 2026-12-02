"""Screenshot the experiment-control GUI with headless Chromium.

A development aid for checking how the page actually renders, which the
simulated-user tests cannot show. It drives Chromium (or Chrome) through the
DevTools protocol, waits in real time for the page's live updates, saves a
full-page PNG, and can print the result of a JavaScript expression evaluated in
the page, such as which controls are disabled.

With --demo it needs nothing else running and never touches hardware: it
copies the virtual configuration to a temporary folder, starts eqe-server and
eqe-gui on free local ports, runs a reference scan and an EQE scan through the
API so the plots have data, takes the screenshot, and stops both processes.

Requires the server, gui, and hardware extras (for the virtual instruments) and
a Chromium-based browser:

    uv run python tools/gui_screenshot.py --demo --output gui.png
    uv run python tools/gui_screenshot.py --url http://127.0.0.1:8080 \\
        --output gui.png --eval "document.title"
"""

import argparse
import asyncio
import base64
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Any

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
BROWSERS = ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable")
EXAMPLE_FILES = (
    "experiment.toml",
    "virtual-experiment.toml",
    "reference-si.csv",
    "reference-ge.csv",
)
DEMO_VALUES = {
    "monochromator.start_nm": 400.0,
    "monochromator.stop_nm": 900.0,
    "monochromator.step_nm": 25.0,
    "lock_in_amplifier.duration": 0.0,
}


def find_browser(name: str | None = None) -> str:
    """Find a Chromium-based browser executable.

    Parameters
    ----------
    name : str or None, optional
        Executable name or path; None searches BROWSERS on PATH.

    Returns
    -------
    str
        Path to the browser.

    Raises
    ------
    FileNotFoundError
        If no browser is found.
    """
    for candidate in (name,) if name else BROWSERS:
        found = shutil.which(candidate)
        if found:
            return found
    raise FileNotFoundError(
        "no Chromium-based browser found; install chromium or pass --browser"
    )


def service_environment() -> dict[str, str]:
    """Return the environment for the demo services.

    NiceGUI switches to its own test mode when it sees pytest's variables, so
    they are removed when this tool itself runs under pytest.

    Returns
    -------
    dict of str to str
        Copy of the environment without PYTEST_* variables.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("PYTEST")
    }


def free_port() -> int:
    """Return a currently unused local TCP port.

    Returns
    -------
    int
        Port number.
    """
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class DevTools:
    """Send DevTools protocol commands over one page's WebSocket.

    Parameters
    ----------
    socket : aiohttp.ClientWebSocketResponse
        Connection to the page target.
    """

    def __init__(self, socket: aiohttp.ClientWebSocketResponse) -> None:
        self._socket = socket
        self._next_id = 0

    async def call(self, method: str, **params: Any) -> dict[str, Any]:
        """Send a command and wait for its result, skipping events.

        Parameters
        ----------
        method : str
            Protocol method, such as Page.navigate.
        **params : object
            Method parameters.

        Returns
        -------
        dict
            The command's result.
        """
        self._next_id += 1
        ident = self._next_id
        await self._socket.send_json({"id": ident, "method": method, "params": params})
        while True:
            message = await self._socket.receive_json()
            if message.get("id") == ident:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message.get("result", {})


@asynccontextmanager
async def headless_page(
    browser: str, session: aiohttp.ClientSession, sandbox: bool
) -> AsyncGenerator[DevTools]:
    """Start a headless browser and connect to its first page.

    Parameters
    ----------
    browser : str
        Browser executable.
    session : aiohttp.ClientSession
        HTTP session for the DevTools endpoints.
    sandbox : bool
        Keep the browser's sandbox; it often fails in containers and VMs, and
        the page is local and trusted, so it is off by default.

    Returns
    -------
    async context manager
        Yields the page's DevTools connection.
    """
    profile = Path(tempfile.mkdtemp(prefix="eqe-browser-"))
    arguments = [
        browser,
        "--headless",
        "--disable-gpu",
        "--hide-scrollbars",
        "--remote-debugging-port=0",
        f"--user-data-dir={profile}",
        "about:blank",
    ]
    if not sandbox:
        arguments.insert(1, "--no-sandbox")
    process = subprocess.Popen(
        arguments, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        port_file = profile / "DevToolsActivePort"
        for _ in range(100):
            if port_file.exists() and port_file.read_text().strip():
                break
            await asyncio.sleep(0.1)
        else:
            raise RuntimeError("the browser did not start its DevTools endpoint")
        port = int(port_file.read_text().splitlines()[0])
        async with session.get(f"http://127.0.0.1:{port}/json/list") as response:
            targets = await response.json()
        target = next(item for item in targets if item["type"] == "page")
        async with session.ws_connect(
            target["webSocketDebuggerUrl"], max_msg_size=0
        ) as socket:
            yield DevTools(socket)
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
        shutil.rmtree(profile, ignore_errors=True)


async def capture(
    url: str,
    output: Path,
    *,
    browser: str,
    width: int = 1600,
    height: int = 1000,
    wait: float = 6.0,
    full_page: bool = True,
    expression: str | None = None,
    sandbox: bool = False,
) -> object:
    """Load a page, wait in real time, and save a PNG screenshot.

    Parameters
    ----------
    url : str
        Page to load.
    output : pathlib.Path
        PNG file to write.
    browser : str
        Browser executable.
    width, height : int, optional
        Viewport size in CSS pixels.
    wait : float, optional
        Seconds to wait after navigating, for live updates to arrive.
    full_page : bool, optional
        Grow the viewport to the page's full height before capturing.
    expression : str or None, optional
        JavaScript evaluated in the page after the wait, before the capture. A
        promise is awaited, so an async function can click through the page
        and wait for it to update.
    sandbox : bool, optional
        Keep the browser sandbox.

    Returns
    -------
    object
        The expression's JSON-compatible value, or None.
    """
    async with aiohttp.ClientSession() as session:
        async with headless_page(browser, session, sandbox) as page:
            metrics = {
                "width": width,
                "height": height,
                "deviceScaleFactor": 1,
                "mobile": False,
            }
            await page.call("Emulation.setDeviceMetricsOverride", **metrics)
            await page.call("Page.enable")
            await page.call("Page.navigate", url=url)
            await asyncio.sleep(wait)
            value = None
            if expression is not None:
                result = await page.call(
                    "Runtime.evaluate",
                    expression=expression,
                    returnByValue=True,
                    awaitPromise=True,
                )
                value = result.get("result", {}).get("value")
            if full_page:
                layout = await page.call("Page.getLayoutMetrics")
                content = layout["cssContentSize"]["height"]
                metrics["height"] = max(height, int(content))
                await page.call("Emulation.setDeviceMetricsOverride", **metrics)
                await asyncio.sleep(1.0)
            shot = await page.call("Page.captureScreenshot", format="png")
            output.write_bytes(base64.b64decode(shot["data"]))
            return value


async def wait_until_ready(session: aiohttp.ClientSession, url: str) -> None:
    """Wait for a local service to answer.

    Parameters
    ----------
    session : aiohttp.ClientSession
        HTTP session.
    url : str
        URL that answers 200 once the service is ready.
    """
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            async with session.get(url) as response:
                if response.status == 200:
                    return
        except aiohttp.ClientError:
            pass
        await asyncio.sleep(0.25)
    raise RuntimeError(f"{url} did not become ready")


async def run_scan(
    session: aiohttp.ClientSession, backend: str, sample: str, device: int
) -> None:
    """Start a virtual scan through the API and wait for it to finish.

    Parameters
    ----------
    session : aiohttp.ClientSession
        HTTP session.
    backend : str
        Server URL.
    sample : str
        Sample name.
    device : int
        Device number in slot A.
    """
    body = {
        "user_name": "demo",
        "experiment_id": "screenshot",
        "device": {"sample_name": sample, "device_number": device, "slot": "A"},
        "values": DEMO_VALUES,
    }
    async with session.post(f"{backend}/scan", json=body) as response:
        if response.status != 202:
            raise RuntimeError(f"scan of {sample} refused: {await response.text()}")
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        async with session.get(f"{backend}/state") as response:
            state = await response.json()
        if not state["busy"]:
            outcome = state["outcome"]["result"]
            if outcome != "completed":
                raise RuntimeError(f"scan of {sample} {outcome}")
            return
        await asyncio.sleep(0.2)
    raise RuntimeError(f"scan of {sample} did not finish")


def stop_process(process: subprocess.Popen) -> None:
    """Interrupt a service as Ctrl-C would, then make sure it exits.

    Parameters
    ----------
    process : subprocess.Popen
        Running service.
    """
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


async def demo(arguments: argparse.Namespace, browser: str) -> object:
    """Serve the virtual setup, run scans, and capture the GUI.

    Parameters
    ----------
    arguments : argparse.Namespace
        Parsed options.
    browser : str
        Browser executable.

    Returns
    -------
    object
        Value of the optional expression.
    """
    directory = Path(tempfile.mkdtemp(prefix="eqe-demo-"))
    for name in EXAMPLE_FILES:
        shutil.copy2(ROOT / "examples" / name, directory / name)
    server_port, gui_port = free_port(), free_port()
    backend = f"http://127.0.0.1:{server_port}"
    log = (directory / "services.log").open("w")
    processes = []
    try:
        processes.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "eqe.server.cli",
                    "--config",
                    str(directory / "virtual-experiment.toml"),
                    "--port",
                    str(server_port),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=service_environment(),
            )
        )
        async with aiohttp.ClientSession() as session:
            await wait_until_ready(session, f"{backend}/config")
            if arguments.scans:
                await run_scan(session, backend, "ref_si", 1)
                await run_scan(session, backend, "cell", 2)
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "eqe.gui.cli",
                        "--backend",
                        backend,
                        "--port",
                        str(gui_port),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=service_environment(),
                )
            )
            await wait_until_ready(session, f"http://127.0.0.1:{gui_port}/")
        return await capture(
            f"http://127.0.0.1:{gui_port}/",
            arguments.output,
            browser=browser,
            width=arguments.width,
            height=arguments.height,
            wait=arguments.wait,
            full_page=arguments.full_page,
            expression=arguments.eval,
            sandbox=arguments.sandbox,
        )
    except BaseException:
        print(f"Service log: {directory / 'services.log'}", file=sys.stderr)
        raise
    finally:
        for process in reversed(processes):
            stop_process(process)
        log.close()


def parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser for this tool.
    """
    result = argparse.ArgumentParser(
        description="Screenshot the EQE GUI with headless Chromium."
    )
    source = result.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="Page to capture, such as http://127.0.0.1:8080")
    source.add_argument(
        "--demo",
        action="store_true",
        help="Serve the virtual setup on free ports, run scans, and capture it",
    )
    result.add_argument(
        "--output", type=Path, default=Path("gui.png"), help="PNG file (gui.png)"
    )
    result.add_argument("--width", type=int, default=1600, help="Viewport width (1600)")
    result.add_argument(
        "--height", type=int, default=1000, help="Minimum viewport height (1000)"
    )
    result.add_argument(
        "--wait", type=float, default=6.0, help="Seconds to wait for live updates (6)"
    )
    result.add_argument(
        "--viewport-only",
        dest="full_page",
        action="store_false",
        help="Capture only the viewport instead of the whole page",
    )
    result.add_argument(
        "--no-scans",
        dest="scans",
        action="store_false",
        help="With --demo, do not run the reference and EQE scans",
    )
    result.add_argument(
        "--eval",
        help=(
            "JavaScript evaluated before the capture (promises are awaited, so it "
            "can click and wait); its value is printed"
        ),
    )
    result.add_argument("--browser", help="Browser executable (searched on PATH)")
    result.add_argument(
        "--sandbox", action="store_true", help="Keep the browser sandbox enabled"
    )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    """Capture the GUI as requested on the command line.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments excluding the program name.
    """
    arguments = parser().parse_args(argv)
    browser = find_browser(arguments.browser)
    if arguments.demo:
        value = asyncio.run(demo(arguments, browser))
    else:
        value = asyncio.run(
            capture(
                arguments.url,
                arguments.output,
                browser=browser,
                width=arguments.width,
                height=arguments.height,
                wait=arguments.wait,
                full_page=arguments.full_page,
                expression=arguments.eval,
                sandbox=arguments.sandbox,
            )
        )
    print(f"Saved {arguments.output}")
    if arguments.eval is not None:
        print(value if isinstance(value, str) else json.dumps(value))


if __name__ == "__main__":
    main()
