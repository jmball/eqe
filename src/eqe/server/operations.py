"""Run scans and utilities on instruments, each in its own session.

Every operation builds the configured adapters, opens a fresh
InstrumentSession (which applies configured resource resets), does its work,
and closes the session again, so a scan always starts from the known state
described by the configuration and nothing stays connected between
operations. Utilities connect only the role they control.
"""

import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, Protocol

from ..experiment.config import ExperimentConfig, ScanRequest
from ..experiment.run import (
    PointCallback,
    ScanResult,
    StatusCallback,
    WarningCallback,
    run_experiment,
)
from ..experiment.utilities import run_utility
from ..instruments import Instruments, InstrumentSession, build_instruments

Builder = Callable[..., Instruments]


class InstrumentOperations(Protocol):
    """Instrument work the controller performs; Operations implements it."""

    def record_capacity(self) -> int | None:
        """Return the lock-in record limit from unconnected adapters.

        Returns
        -------
        int or None
            X/Y pairs per record, or None without a lock-in.
        """
        ...

    def scan(
        self,
        request: ScanRequest,
        *,
        on_point: PointCallback,
        on_warning: WarningCallback,
        on_status: StatusCallback,
        stop: threading.Event,
    ) -> tuple[ScanResult, ...]:
        """Run a scan in its own instrument session.

        Parameters
        ----------
        request : ScanRequest
            Validated request.
        on_point, on_warning, on_status : callable
            Progress callbacks.
        stop : threading.Event
            Cooperative stop request.

        Returns
        -------
        tuple of ScanResult
            Saved scans.
        """
        ...

    def utility(self, name: str, values: Mapping[str, object]) -> dict[str, object]:
        """Run a utility in its own instrument session.

        Parameters
        ----------
        name : str
            Utility name.
        values : mapping
            Field values.

        Returns
        -------
        dict
            Applied values.
        """
        ...


class Operations:
    """Instrument work performed by the server's worker thread.

    Parameters
    ----------
    config : ExperimentConfig
        Loaded configuration, fixed for the server's lifetime.
    build : callable, optional
        Adapter factory with the signature of build_instruments; tests may
        substitute fakes. Construction must perform no I/O.
    session_class : type, optional
        Session lifecycle class; default InstrumentSession.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        build: Builder = build_instruments,
        session_class: Callable[[Instruments], Any] = InstrumentSession,
    ) -> None:
        self.config = config
        self._build = build
        self._session_class = session_class

    def record_capacity(self) -> int | None:
        """Read the lock-in record limit from unconnected adapters.

        Returns
        -------
        int or None
            buffer_capacity in X/Y pairs, or None without a lock-in role.
        """
        instruments = self._build(
            self.config.system, led_driver_names=self.config.led_drivers
        )
        lock_in = instruments.lock_in_amplifier
        return None if lock_in is None else lock_in.buffer_capacity

    def scan(
        self,
        request: ScanRequest,
        *,
        on_point: PointCallback,
        on_warning: WarningCallback,
        on_status: StatusCallback,
        stop: threading.Event,
    ) -> tuple[ScanResult, ...]:
        """Run a scan in a new session with every configured instrument.

        Parameters
        ----------
        request : ScanRequest
            Validated request.
        on_point, on_warning, on_status : callable
            Progress callbacks passed to run_experiment.
        stop : threading.Event
            Cooperative stop request.

        Returns
        -------
        tuple of ScanResult
            Saved scans.
        """
        instruments = self._build(
            self.config.system, led_driver_names=self.config.led_drivers
        )
        return self._in_session(
            instruments,
            lambda: run_experiment(
                instruments,
                self.config,
                request,
                on_point=on_point,
                on_warning=on_warning,
                stop=stop,
                on_status=on_status,
            ),
        )

    def utility(self, name: str, values: Mapping[str, object]) -> dict[str, object]:
        """Run one utility in a session connecting only its role.

        Parameters
        ----------
        name : str
            Utility name, such as monochromator or chopper.
        values : mapping
            Field values; omitted fields use their defaults.

        Returns
        -------
        dict
            Applied values.
        """
        system = replace(
            self.config.system,
            roles={name: self.config.system.roles[name]},
            led_driver_names=(),
        )
        instruments = self._build(system)
        return self._in_session(
            instruments, lambda: run_utility(instruments, self.config, name, values)
        )

    def _in_session[T](self, instruments: Instruments, work: Callable[[], T]) -> T:
        """Connect, run work, and always close the session.

        Parameters
        ----------
        instruments : Instruments
            Unconnected adapters.
        work : callable
            Operation to run while connected.

        Returns
        -------
        object
            The work's result.

        Raises
        ------
        BaseExceptionGroup
            If closing fails; session cleanup failures carry notes that
            eqe.instruments.cleanup_failures recognizes.
        """
        session = self._session_class(instruments)
        try:
            session.connect()
            result = work()
        except BaseException as error:
            try:
                session.close()
            except BaseException as close_error:
                raise BaseExceptionGroup(
                    "Operation and session cleanup failed", [error, close_error]
                ) from None
            raise
        session.close()
        return result
