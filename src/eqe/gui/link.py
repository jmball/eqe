"""One shared, self-healing connection from the GUI process to eqe-server.

Every browser tab served by one eqe-gui process reads the same BackendLink.
The link subscribes to /events first, then reads /config and /state, and
applies only events newer than the snapshot, so nothing is missed. Each change
increments version, which pages poll to refresh. When the server is
unreachable the link marks itself disconnected and retries with backoff.
"""

import asyncio
import copy
import logging
from collections.abc import Callable, Coroutine
from typing import Any

from .backend import Backend, BackendUnavailable

logger = logging.getLogger(__name__)


class _Resync(Exception):
    """Events were skipped; reload the snapshot."""


class BackendLink:
    """Mirror the server's configuration and state for every page.

    Parameters
    ----------
    backend : Backend
        Server access.
    retry_delay : float, optional
        First reconnection delay in seconds; doubles up to max_delay.
    max_delay : float, optional
        Longest reconnection delay in seconds.
    """

    def __init__(
        self, backend: Backend, retry_delay: float = 0.5, max_delay: float = 5.0
    ) -> None:
        self.backend = backend
        self.config: dict[str, Any] | None = None
        self.state: dict[str, Any] | None = None
        self.connected = False
        self.error: str | None = None
        self.version = 0
        # Append-only popup messages: warnings and outcomes, keyed by "notice".
        self.notices: list[dict[str, Any]] = []
        self._retry_delay = retry_delay
        self._max_delay = max_delay
        self._task: asyncio.Task | None = None
        self._reached = False

    def start(
        self,
        create_task: Callable[[Coroutine[Any, Any, None]], asyncio.Task] | None = None,
    ) -> None:
        """Start following the server, once per process.

        Parameters
        ----------
        create_task : callable or None, optional
            Task factory, such as nicegui.background_tasks.create; default
            asyncio.create_task.
        """
        if self._task is None or self._task.done():
            self._task = (create_task or asyncio.create_task)(self._follow())

    async def stop(self) -> None:
        """Stop following and close the backend."""
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        await self.backend.close()

    def _changed(self) -> None:
        """Mark that pages should refresh."""
        self.version += 1

    def _disconnected(self, reason: str) -> None:
        """Record that the server is unreachable.

        Parameters
        ----------
        reason : str
            Why the connection failed or ended.
        """
        if self.connected or self.error != reason:
            logger.warning("Backend unreachable: %s", reason)
        self.connected = False
        self.error = reason
        self._changed()

    async def _follow(self) -> None:
        """Keep a connection open, reconnecting with backoff."""
        delay = self._retry_delay
        while True:
            self._reached = False
            try:
                await self._session()
            except asyncio.CancelledError:
                raise
            except _Resync:
                continue
            except BackendUnavailable as error:
                self._disconnected(str(error))
            except Exception as error:
                logger.exception("Event stream failed")
                self._disconnected(str(error) or type(error).__name__)
            else:
                self._disconnected("event stream ended")
            if self._reached:
                # Reconnect promptly after losing a working connection.
                delay = self._retry_delay
            await asyncio.sleep(delay)
            delay = min(delay * 2, self._max_delay)

    async def _session(self) -> None:
        """Subscribe, load the snapshot, then apply events until disconnected."""
        async with self.backend.subscribe() as stream:
            status, config = await self.backend.request("GET", "/config")
            if status != 200:
                raise BackendUnavailable(f"GET /config returned {status}")
            status, state = await self.backend.request("GET", "/state")
            if status != 200:
                raise BackendUnavailable(f"GET /state returned {status}")
            self.config = config
            self.state = state
            self.connected = True
            self._reached = True
            self.error = None
            self._changed()
            while True:
                self.apply(await stream.receive())

    def apply(self, event: dict[str, Any]) -> None:
        """Apply one server event to the mirrored state.

        Parameters
        ----------
        event : dict
            Event with sequence, type, and data.

        Raises
        ------
        _Resync
            If an event was skipped, so the snapshot must be reloaded.
        """
        state = self.state
        if state is None:
            return
        sequence = event["sequence"]
        if sequence <= state["sequence"]:
            return
        if sequence != state["sequence"] + 1:
            raise _Resync()
        state["sequence"] = sequence
        kind = event["type"]
        data = copy.deepcopy(event["data"])
        if kind == "status":
            state["busy"] = data["busy"]
            state["operation"] = data["operation"]
        elif kind == "run":
            state["run"] = data
        elif kind == "point":
            run = state.get("run")
            if run is not None:
                run["rows"].append(data["row"])
                directory = data.get("directory")
                directories = run.setdefault("directories", [])
                if directory and directory not in directories:
                    directories.append(directory)
        elif kind == "warning":
            if state.get("operation") is not None:
                state["operation"]["warnings"].append(data["message"])
            self.notices.append({"notice": "warning", "message": data["message"]})
        elif kind == "outcome":
            state["outcome"] = data
            run = state.get("run")
            if run is not None and run.get("operation_id") == data["operation_id"]:
                run["result"] = data["result"]
            self.notices.append({"notice": "outcome", **data})
        elif kind == "alert":
            state["alert"] = data
        elif kind == "utilities":
            state["utilities"] = data
        self._changed()

    async def request(
        self, method: str, path: str, body: object | None = None
    ) -> tuple[int, Any]:
        """Send a request through the backend.

        Parameters
        ----------
        method : str
            HTTP method.
        path : str
            Path such as /stop.
        body : object or None, optional
            JSON body.

        Returns
        -------
        tuple
            Status code and decoded JSON.
        """
        return await self.backend.request(method, path, body)
