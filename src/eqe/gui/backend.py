"""HTTP and WebSocket access to eqe-server."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Protocol

import aiohttp


class BackendUnavailable(ConnectionError):
    """The server could not be reached or the event stream ended."""


class EventStream(Protocol):
    """A connected event subscription."""

    async def receive(self) -> dict[str, Any]:
        """Wait for the next event.

        Returns
        -------
        dict
            Event with sequence, type, and data.

        Raises
        ------
        BackendUnavailable
            If the stream closed.
        """
        ...


class Backend(Protocol):
    """Requests and event subscriptions; HttpBackend implements it."""

    async def request(
        self, method: str, path: str, body: object | None = None
    ) -> tuple[int, Any]:
        """Send a request.

        Parameters
        ----------
        method : str
            HTTP method.
        path : str
            Path such as /state.
        body : object or None, optional
            JSON body.

        Returns
        -------
        tuple
            Status code and decoded JSON (None when empty).

        Raises
        ------
        BackendUnavailable
            If the server cannot be reached.
        """
        ...

    def subscribe(self) -> Any:
        """Open the event stream as an async context manager.

        Returns
        -------
        async context manager
            Yields an EventStream once connected.
        """
        ...

    async def close(self) -> None:
        """Release connections."""
        ...


class _WebSocketStream:
    """Event stream over an aiohttp WebSocket.

    Parameters
    ----------
    socket : aiohttp.ClientWebSocketResponse
        Connected socket.
    """

    def __init__(self, socket: aiohttp.ClientWebSocketResponse) -> None:
        self._socket = socket

    async def receive(self) -> dict[str, Any]:
        """Wait for the next JSON event.

        Returns
        -------
        dict
            Event with sequence, type, and data.
        """
        message = await self._socket.receive()
        if message.type == aiohttp.WSMsgType.TEXT:
            return message.json()
        raise BackendUnavailable(f"event stream ended ({message.type.name})")


class HttpBackend:
    """Talk to eqe-server with aiohttp.

    Parameters
    ----------
    base_url : str
        Server URL, such as http://lab-pc:8000.
    timeout : float, optional
        Seconds allowed per request; default 15. Requests return as soon as
        the server has accepted or refused the work.
    """

    def __init__(self, base_url: str, timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        self._session: aiohttp.ClientSession | None = None

    def _client(self) -> aiohttp.ClientSession:
        """Return the shared session, creating it on first use.

        Returns
        -------
        aiohttp.ClientSession
            Session bound to the running event loop.
        """
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
        return self._session

    async def request(
        self, method: str, path: str, body: object | None = None
    ) -> tuple[int, Any]:
        """Send a request and decode its JSON response.

        Parameters
        ----------
        method : str
            HTTP method.
        path : str
            Path such as /state.
        body : object or None, optional
            JSON body.

        Returns
        -------
        tuple
            Status code and decoded JSON (None when empty).
        """
        try:
            async with self._client().request(
                method, self.base_url + path, json=body
            ) as response:
                text = await response.text()
                data = None if not text else await response.json(content_type=None)
                return response.status, data
        except (aiohttp.ClientError, TimeoutError) as error:
            raise BackendUnavailable(str(error) or type(error).__name__) from error

    @asynccontextmanager
    async def subscribe(self) -> AsyncGenerator[_WebSocketStream]:
        """Connect to /events.

        Returns
        -------
        async context manager
            Yields the connected stream.
        """
        try:
            socket = await self._client().ws_connect(
                self.base_url + "/events", heartbeat=20.0
            )
        except (aiohttp.ClientError, TimeoutError) as error:
            raise BackendUnavailable(str(error) or type(error).__name__) from error
        try:
            yield _WebSocketStream(socket)
        finally:
            await socket.close()

    async def close(self) -> None:
        """Close the HTTP session."""
        if self._session is not None:
            await self._session.close()
