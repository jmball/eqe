"""Demonstrate immutable RC settings and saved sample records without hardware.

This fake adapter returns synthetic samples immediately. It does not simulate
instrument dynamics, wait for real recording durations, or couple to other devices.
Production adapters supply native buffered or timestamped streamed samples.
"""

import tomllib
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from eqe.instruments import (
    LockInAcquisition,
    LockInAmplifier,
    Mode,
    RCFilter,
    validate_fields,
)
from eqe.instruments.filters import positive_number


class DemoLockInAmplifier(LockInAmplifier):
    """Supply fixed synthetic samples through the shared acquisition interface."""

    def __init__(self, *, max_record_samples: int | None = None):
        """Create disconnected state with an optional configured recording ceiling.

        Parameters
        ----------
        max_record_samples : int or None, optional
            Positive retained-pair ceiling, capped by the fake hardware capacity.
        """
        super().__init__(
            "demo_lockin",
            Mode.VIRTUAL,
            hardware_buffer_capacity=16383,
            max_record_samples=max_record_samples,
        )
        self._sample_rate = 512.0
        self._filter = RCFilter(0.1, 4)
        self._connected = False

    @LockInAmplifier.low_pass_filter.getter
    def low_pass_filter(self) -> RCFilter:
        """Read an immutable configuration value.

        Returns
        -------
        RCFilter
            Current synthetic instrument configuration.
        """
        return self._filter

    @low_pass_filter.setter
    def low_pass_filter(self, value: RCFilter) -> None:
        """Require connection, validate supported choices, then apply the filter.

        Parameters
        ----------
        value : RCFilter
            Requested immutable configuration; rejected values are not queued.
        """
        if not self._connected:
            raise RuntimeError("Demo lock-in is disconnected")
        if value.time_constant not in (0.01, 0.1, 0.3) or value.order not in (
            1,
            2,
            3,
            4,
        ):
            raise ValueError("Unsupported filter time constant or order")
        self._filter = value

    @LockInAmplifier.sample_rate.getter
    def sample_rate(self) -> float:
        """Read the current synthetic sampling rate.

        Returns
        -------
        float
            Samples per second.
        """
        return self._sample_rate

    @sample_rate.setter
    def sample_rate(self, value: float) -> None:
        """Require connection and apply an explicitly supported rate.

        Parameters
        ----------
        value : float
            Positive supported samples per second; no automatic rounding.
        """
        if not self._connected:
            raise RuntimeError("Demo lock-in is disconnected")
        if value not in self.sample_rates:
            raise ValueError(f"sample_rate must be one of {self.sample_rates}")
        self._sample_rate = value

    @property
    def sample_rates(self) -> tuple[float, ...]:
        """Read synthetic supported sampling rates.

        Returns
        -------
        tuple of float
            Supported samples/s, including this adapter's transfer limits.
        """
        return (1.0, 16.0, 128.0, 256.0, 512.0)

    def initialize(self) -> None:
        """Mark the fake connected without applying settings or performing I/O."""
        self._connected = True

    def cleanup(self) -> None:
        """Mark the fake disconnected without saving pending writes."""
        self._connected = False

    def auto_range(self, *, timeout: float | None = None) -> None:
        """Leave the synthetic signal unchanged and complete immediately.

        Parameters
        ----------
        timeout : float or None, optional
            Completion budget in seconds; ignored because this demo completes
            immediately.
        """

    def _wait_to_settle(self, time_constants: float | None = None) -> None:
        """Validate an override without sleeping in this synthetic example.

        Parameters
        ----------
        time_constants : float or None, optional
            Nonnegative finite override, or None for the adapter recommendation.
        """
        if time_constants is not None and time_constants != 0:
            positive_number(time_constants, "time_constants")

    def _read_samples(
        self, sample_count: int, sample_rate: float | None
    ) -> LockInAcquisition:
        """Generate fixed samples instead of accessing an instrument buffer.

        Parameters
        ----------
        sample_count : int
            Number of sample pairs selected by the role.
        sample_rate : float or None
            Selected samples/s, or None for one fresh pair.

        Returns
        -------
        LockInAcquisition
            Synthetic X/Y values in volts and inferred relative times in seconds.
        """
        return LockInAcquisition(
            x=[3.0] * sample_count,
            y=[4.0] * sample_count,
            time=[
                index / sample_rate if sample_rate else 0.0
                for index in range(sample_count)
            ],
            sample_rate=sample_rate,
            timestamps_inferred=True,
            reference_frequency=80.0,
            detection_frequency=80.0,
            settings={"signal_source": "synthetic demonstration"},
        )


def main() -> None:
    """Assign immutable filters, acquire both modes, and save a complete record."""
    with Path(__file__).with_suffix(".toml").open("rb") as config_file:
        config = tomllib.load(config_file)
    validate_fields(config["properties"], {}, {"max_record_samples": int})
    lock_in = DemoLockInAmplifier(
        max_record_samples=config["properties"].get("max_record_samples")
    )
    lock_in.initialize()
    try:
        lock_in.sample_rate = config["settings"]["sample_rate"]
        lock_in.low_pass_filter = RCFilter(time_constant=0.1, order=4)
        lock_in.low_pass_filter = replace(
            lock_in.low_pass_filter, time_constant=0.3, order=2
        )
        lock_in.auto_range()
        snapshot = lock_in.acquire()
        record = lock_in.acquire(duration=2.0)
        print(f"Snapshot: R={snapshot.magnitude:g} V, phase={snapshot.phase:g} deg")
        print(
            f"Record: {len(record.x)} pairs at {record.sample_rate:g} samples/s; "
            f"R={record.magnitude:g} V"
        )
        print(
            f"RC noise bandwidth={record.equivalent_noise_bandwidth:g} Hz; "
            f"2f alias={record.twice_detection_alias_frequency:g} Hz"
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wavelength_450.json"
            record.save(path, metadata={"wavelength_nm": 450, "dut": "example"})
            print(
                f"Saved all X/Y samples and acquisition metadata ({path.stat().st_size} bytes)"
            )
    finally:
        lock_in.cleanup()


if __name__ == "__main__":
    main()
