"""Session lifecycle; no bulk settings application or measurement sequencing."""

from types import TracebackType

from .assembly import Instruments
from .base import Instrument, Resource


class InstrumentSession:
    """One-shot connection owner with idempotent close and partial-failure recovery."""

    def __init__(self, instruments: Instruments):
        self.instruments = instruments
        self._resources: list[Resource] = []
        self._adapters: list[Instrument] = []
        self._connected = False
        self._closed = False

    def connect(self) -> None:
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
            for adapter in self.instruments.adapters.values():
                self._adapters.append(adapter)
                adapter.initialize()
            self.instruments.validate_settings(connected=True)
        except BaseException as error:
            failures = self._shutdown()
            if failures:
                raise BaseExceptionGroup(
                    "Session initialization and cleanup failed", [error, *failures]
                ) from None
            raise
        self._connected = True

    def _shutdown(self) -> list[BaseException]:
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
        failures = self._shutdown()
        if failures:
            raise BaseExceptionGroup("Session cleanup failed", failures)

    def __enter__(self) -> "InstrumentSession":
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        failures = self._shutdown()
        if failures:
            raise BaseExceptionGroup(
                "Session cleanup failed",
                ([exc] if exc is not None else []) + failures,
            ) from None
        return False
