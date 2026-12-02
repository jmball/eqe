"""Repository-owned lock-in fake shared by role and acquisition tests."""

import threading

from eqe.instruments import (
    LockInAcquisition,
    LockInAmplifier,
    Mode,
    RCFilter,
    check_stop,
    instrument_attribute,
)


class FakeLockInAmplifier(LockInAmplifier):
    """Lock-in fake that records acquisition and autorange calls."""

    def __init__(self, *, hardware_buffer_capacity=16383, max_record_samples=None):
        """Initialize fake state with construction-time recording limits.

        Parameters
        ----------
        hardware_buffer_capacity : int or None, optional
            Native pair capacity, or None for streaming.
        max_record_samples : int or None, optional
            Optional configured ceiling; required for streaming.
        """
        super().__init__(
            "lock_in_amplifier",
            Mode.VIRTUAL,
            hardware_buffer_capacity=hardware_buffer_capacity,
            max_record_samples=max_record_samples,
        )
        self._sample_rate = 512.0
        self._filter = RCFilter(0.1, 4)
        self.acquisitions = 0
        self.ranges = 0
        self.settling_requests: list[float | None] = []

    @LockInAmplifier.low_pass_filter.getter
    def low_pass_filter(self) -> RCFilter:
        """Read an immutable value of the fake filter.

        Returns
        -------
        RCFilter
            Current filter configuration.
        """
        return self._filter

    @low_pass_filter.setter
    def low_pass_filter(self, value: RCFilter) -> None:
        """Validate discrete hardware choices and apply the filter on assignment.

        Parameters
        ----------
        value : RCFilter
            Complete immutable configuration to validate before changing state.
        """
        if value.time_constant not in (0.01, 0.1, 0.3) or value.order not in (
            1,
            2,
            3,
            4,
        ):
            raise ValueError("Unsupported RC configuration")
        self._filter = value

    @instrument_attribute(
        float, unit="Hz", choices=(0.0625, 1.0, 16.0, 128.0, 256.0, 512.0)
    )
    def sample_rate(self) -> float:
        """Read the explicitly selected fake recording rate.

        Returns
        -------
        float
            Actual samples per second.
        """
        return self._sample_rate

    @sample_rate.setter
    def sample_rate(self, value: float) -> None:
        """Apply a supported fake recording rate.

        Parameters
        ----------
        value : float
            Supported samples per second after descriptor validation.
        """
        self._sample_rate = value

    @property
    def sample_rates(self) -> tuple[float, ...]:
        """Return SR830-like sampling rates.

        Returns
        -------
        tuple of float
            Rates in samples/s.
        """
        return (0.0625, 1.0, 16.0, 128.0, 256.0, 512.0)

    def _wait_to_settle(
        self,
        time_constants: float | None = None,
        stop: threading.Event | None = None,
    ) -> None:
        """Record settling requests without sleeping in the test double.

        Parameters
        ----------
        time_constants : float or None, optional
            Requested multiplier, or None for the adapter's internal default.
        stop : threading.Event or None, optional
            Stop request; a set event raises MeasurementStopped.
        """
        check_stop(stop)
        self.settling_requests.append(time_constants)

    def initialize(self) -> None:
        """Leave the fake adapter unchanged during initialization."""
        pass

    def auto_range(
        self, *, timeout: float | None = None, stop: threading.Event | None = None
    ) -> None:
        """Record one autorange request with immediate synthetic completion.

        Parameters
        ----------
        timeout : float or None, optional
            Completion budget in seconds; ignored because this fake completes
            immediately.
        stop : threading.Event or None, optional
            Stop request; a set event raises MeasurementStopped.
        """
        check_stop(stop)
        self.ranges += 1

    def _read_samples(
        self,
        sample_count: int,
        sample_rate: float | None,
        stop: threading.Event | None = None,
    ) -> LockInAcquisition:
        """Return fake regular samples without performing I/O or sleeping.

        Parameters
        ----------
        sample_count : int
            Requested pair count.
        sample_rate : float or None
            Recording rate in samples/s, or None for a snapshot.
        stop : threading.Event or None, optional
            Stop request; a set event raises MeasurementStopped.

        Returns
        -------
        LockInAcquisition
            Owned samples with inferred relative times.
        """
        check_stop(stop)
        self.acquisitions += 1
        return LockInAcquisition(
            [3.0] * sample_count,
            [4.0] * sample_count,
            [
                index / sample_rate if sample_rate else 0.0
                for index in range(sample_count)
            ],
            sample_rate=sample_rate,
            timestamps_inferred=True,
            reference_frequency=80.0,
        )
