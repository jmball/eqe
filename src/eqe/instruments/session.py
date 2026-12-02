"""Session lifecycle; no bulk settings application or measurement sequencing."""

from types import TracebackType

from .assembly import Instruments
from .base import Instrument, Resource


class InstrumentSession:
    """Manage connection, initialization, and cleanup for an assembled setup.

    A session takes an Instruments collection, connects its shared resources,
    resets those explicitly configured for reset, and initializes its adapters.
    It does not apply measurement settings or run the measurement procedure.
    Callers continue to use the collection's adapters to control instruments.

    Use a with block for automatic cleanup, or call connect() and close()
    explicitly. Shutdown attempts every initialized or partially initialized
    adapter's cleanup before disconnecting attempted resources, including after
    startup failure. Cleanup failures are reported alongside any original error.

    Repeated close() calls are harmless. Repeated connect() calls while open are
    also harmless, but a closed or failed session cannot be reopened; create a
    new session for another connection cycle.
    """

    def __init__(self, instruments: Instruments):
        """Take lifecycle ownership without connecting or applying settings.

        Parameters
        ----------
        instruments : Instruments
            Assembled adapters and shared resources owned by this session during
            its single connection cycle.
        """
        self.instruments = instruments
        self._resources: list[Resource] = []
        self._adapters: list[Instrument] = []
        self._connected = False
        self._closed = False

    def connect(self) -> None:
        """Connect resources, perform configured resets, then initialize adapters.

        Repeated calls while connected are harmless. Settings are never applied.
        Failed startup triggers cleanup of every resource or adapter attempted.

        Raises
        ------
        RuntimeError
            If the session has already closed or failed.
        BaseExceptionGroup
            If startup fails and cleanup also fails, preserving all failures.
        """
        if self._closed:
            raise RuntimeError(
                "A closed session cannot be reconnected; create a new session"
            )
        if self._connected:
            return
        try:
            for resource in self.instruments.resources.values():
                self._resources.append(resource)
                resource.connect()
            for name in self.instruments.reset_resources:
                resource = self.instruments.resources[name]
                try:
                    resource.reset()
                except BaseException as error:
                    error.add_note(f"Resetting resource {name}")
                    raise
            for adapter in self.instruments.adapters.values():
                self._adapters.append(adapter)
                adapter.initialize()
        except BaseException as error:
            failures = self._shutdown()
            if failures:
                raise BaseExceptionGroup(
                    "Session initialization and cleanup failed", [error, *failures]
                ) from None
            raise
        self._connected = True

    def _shutdown(self) -> list[BaseException]:
        """Attempt reverse-order adapter cleanup followed by resource disconnection.

        Returns
        -------
        list[BaseException]
            All cleanup failures, with ownership notes attached. An already
            closed session returns an empty list without repeating operations.
        """
        if self._closed:
            return []
        self._closed = True
        self._connected = False
        failures: list[BaseException] = []
        for adapter in reversed(self._adapters):
            try:
                adapter.cleanup()
            except BaseException as error:
                error.add_note(f"Cleaning up adapter {adapter.name}")
                failures.append(error)
        for resource in reversed(self._resources):
            try:
                resource.disconnect()
            except BaseException as error:
                error.add_note(f"Disconnecting resource {type(resource).__name__}")
                failures.append(error)
        self._adapters.clear()
        self._resources.clear()
        return failures

    def close(self) -> None:
        """Clean up outputs and disconnect resources, tolerating repeated calls.

        Raises
        ------
        BaseExceptionGroup
            If cleanup fails, after every remaining shutdown step is attempted.
        """
        failures = self._shutdown()
        if failures:
            raise BaseExceptionGroup("Session cleanup failed", failures)

    def __enter__(self) -> "InstrumentSession":
        """Connect and initialize on context-manager entry.

        Returns
        -------
        InstrumentSession
            This connected session; measurement settings remain unapplied.
        """
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        """Close the session without suppressing an exception from the context body.

        Parameters
        ----------
        exc_type : type[BaseException] or None
            Type of the exception raised in the context body, if any.
        exc : BaseException or None
            Original context-body exception to preserve alongside cleanup errors.
        traceback : TracebackType or None
            Context-body traceback supplied by the context-manager protocol.

        Returns
        -------
        bool
            False, allowing an original exception to propagate when cleanup succeeds.

        Raises
        ------
        BaseExceptionGroup
            If cleanup fails; includes the original context exception when present.
        """
        failures = self._shutdown()
        if failures:
            raise BaseExceptionGroup(
                "Session cleanup failed",
                ([exc] if exc is not None else []) + failures,
            ) from None
        return False


CLEANUP_NOTE_PREFIXES = ("Cleaning up", "Disconnecting resource")
"""Note prefixes that sessions and the experiment add to cleanup failures."""


def cleanup_failures(error: BaseException | None) -> list[BaseException]:
    """Find the cleanup failures within an exception and its groups.

    Sessions and the experiment runner add a note starting with one of
    CLEANUP_NOTE_PREFIXES to each failure while switching outputs off,
    restoring state, or disconnecting. Such a failure means an output may still
    be on, so callers report it more prominently than an ordinary failure.

    Parameters
    ----------
    error : BaseException or None
        Exception raised by an operation, possibly an exception group.

    Returns
    -------
    list of BaseException
        Cleanup failures in traversal order; empty for None or none found.
    """
    if error is None:
        return []
    notes = getattr(error, "__notes__", ())
    if any(str(note).startswith(CLEANUP_NOTE_PREFIXES) for note in notes):
        return [error]
    if isinstance(error, BaseExceptionGroup):
        return [
            failure for inner in error.exceptions for failure in cleanup_failures(inner)
        ]
    return []
