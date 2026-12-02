"""Deliver server events from worker threads to every connected client."""

import asyncio
from typing import Any


class EventHub:
    """Fan out events to subscribers on the server's event loop.

    Events are published from any thread, including the operation worker, and
    delivered in publication order to a queue per subscriber. Before bind() is
    called, or after the loop closes, events are dropped; clients recover by
    reading the state snapshot, whose sequence number tells them which events
    they have already seen.
    """

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queues: set[asyncio.Queue[dict[str, Any]]] = set()

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        """Deliver future events on a running event loop.

        Parameters
        ----------
        loop : asyncio.AbstractEventLoop
            The server's loop, which owns every subscriber queue.
        """
        self._loop = loop

    def publish(self, event: dict[str, Any]) -> None:
        """Queue an event for every subscriber; safe from any thread.

        Parameters
        ----------
        event : dict
            JSON-ready event.
        """
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._deliver, event)
        except RuntimeError:
            # The loop closed between the check and the call.
            pass

    def _deliver(self, event: dict[str, Any]) -> None:
        """Put an event on every subscriber queue, on the loop thread.

        Parameters
        ----------
        event : dict
            JSON-ready event.
        """
        for queue in self._queues:
            queue.put_nowait(event)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        """Register a new subscriber; call on the loop thread.

        Returns
        -------
        asyncio.Queue
            Unbounded queue receiving every later event.
        """
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._queues.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Stop delivering events to a subscriber.

        Parameters
        ----------
        queue : asyncio.Queue
            Queue returned by subscribe().
        """
        self._queues.discard(queue)
