"""Cooperative stop requests for long instrument waits.

A caller that may need to stop a measurement early creates a threading.Event
and passes it as stop to the operations that support it. Another thread calls
stop.set(). Waits performed on the host, such as lock-in settling delays and
buffer polling, then end promptly and raise MeasurementStopped. A single
instrument command that is already in progress, such as a monochromator move,
still runs to completion; stopping never abandons a transaction midway, so the
caller's normal cleanup can still talk to every instrument.
"""

import threading
import time


class MeasurementStopped(Exception):
    """A measurement or wait ended early because a stop was requested."""


def check_stop(stop: threading.Event | None) -> None:
    """Raise when a stop has been requested.

    Parameters
    ----------
    stop : threading.Event or None
        Stop request, or None when the caller cannot stop the operation.

    Raises
    ------
    MeasurementStopped
        If stop is set.
    """
    if stop is not None and stop.is_set():
        raise MeasurementStopped("Stop requested")


def wait_or_stop(seconds: float, stop: threading.Event | None) -> None:
    """Wait for a delay unless a stop is requested first.

    Parameters
    ----------
    seconds : float
        Nonnegative delay in seconds.
    stop : threading.Event or None
        Stop request. None waits the full delay with time.sleep.

    Raises
    ------
    MeasurementStopped
        If stop is set before or during the wait. A set event ends the wait at
        once rather than at the end of the delay.
    """
    if stop is None:
        time.sleep(seconds)
        return
    if stop.wait(seconds):
        raise MeasurementStopped("Stop requested")
