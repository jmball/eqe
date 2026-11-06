"""SR830 voltage-input configuration and fresh, instrument-clocked X/Y records."""

from collections.abc import Mapping
from math import isfinite
from time import monotonic, sleep
from typing import Any

from ..acquisition import LockInAcquisition
from ..config import Mode
from ..filters import RCFilter
from ..roles import (
    Coupling,
    InputGrounding,
    InputMode,
    LockInAmplifier,
    ReferenceSource,
)
from .common import DriverResource

TIME_CONSTANTS = tuple(float(f"{v}e{power}") for power in range(-5, 5) for v in (1, 3))
SAMPLE_RATES = tuple(2.0**power for power in range(-4, 10))


class SR830LockInAmplifier(LockInAmplifier):
    """Translate role settings into SR830 codes and retain unscaled voltage samples.

    Buffered acquisition selects X/Y display quantities without ratios, offsets,
    or expansion, disables trigger-start and fast transfer, and clears stale
    records after settling. It leaves collection paused on success or failure.
    These storage, display, and output-scaling settings remain in effect after
    acquisition and are not restored. The reference trigger edge and line-notch
    filters remain native settings;
    callers can configure them explicitly through the connected resource driver.
    Concurrent access or front-panel changes during acquisition are unsupported.

    Parameters
    ----------
    name : str
        Logical name of the lock-in amplifier.
    resource : DriverResource
        Borrowed resource containing an installed SR830 driver.
    max_record_samples : int or None, optional
        Installation retention ceiling; native capacity is 16383 pairs.
    mode : Mode, optional
        Hardware mode by default; virtual drivers may reuse this adapter.
    """

    def __init__(
        self,
        name: str,
        resource: DriverResource,
        *,
        max_record_samples: int | None = None,
        mode: Mode = Mode.HARDWARE,
    ):
        self.resource = resource
        super().__init__(
            name,
            mode,
            hardware_buffer_capacity=16383,
            max_record_samples=max_record_samples,
        )
        self.update_attribute("sample_rate", choices=SAMPLE_RATES)
        self.update_attribute("harmonic", minimum=1, maximum=19999)

    def initialize(self) -> None:
        """Require a connection; measurement configuration remains explicit."""
        self.resource.driver

    @LockInAmplifier.low_pass_filter.getter
    def low_pass_filter(self) -> RCFilter:
        """Read the native RC filter as an immutable physical configuration.

        Returns
        -------
        RCFilter
            Per-stage time constant in seconds and order from one through four.
        """
        driver = self.resource.driver
        return RCFilter(
            TIME_CONSTANTS[driver.time_constant], driver.lowpass_filter_slope + 1
        )

    @low_pass_filter.setter
    def low_pass_filter(self, value: RCFilter) -> None:
        """Validate the whole filter before writing native time constant and slope.

        Parameters
        ----------
        value : RCFilter
            Supported SR830 time constant and order one through four.
        """
        driver = self.resource.driver
        if not isinstance(value, RCFilter):
            raise TypeError("low_pass_filter must be an RCFilter")
        if value.time_constant not in TIME_CONSTANTS or value.order not in range(1, 5):
            raise ValueError("Unsupported SR830 RC filter configuration")
        driver.time_constant = TIME_CONSTANTS.index(value.time_constant)
        driver.lowpass_filter_slope = value.order - 1
        if self.low_pass_filter != value:
            raise RuntimeError(
                "SR830 did not retain the requested filter configuration"
            )

    @property
    def sample_rates(self) -> tuple[float, ...]:
        """Return all supported periodic storage rates.

        Returns
        -------
        tuple of float
            Rates from 0.0625 to 512 samples/s.
        """
        return SAMPLE_RATES

    @LockInAmplifier.sample_rate.getter
    def sample_rate(self) -> float:
        """Read the selected regular storage rate, rejecting trigger-clocked mode.

        Returns
        -------
        float
            Actual samples per second.
        """
        code = self.resource.driver.sample_rate
        if code not in range(len(SAMPLE_RATES)):
            raise ValueError("Select a periodic SR830 sample rate before acquiring")
        return SAMPLE_RATES[code]

    @sample_rate.setter
    def sample_rate(self, value: float) -> None:
        """Select an exact supported periodic sample rate.

        Parameters
        ----------
        value : float
            Samples per second from sample_rates.
        """
        self.resource.driver.sample_rate = SAMPLE_RATES.index(value)

    @LockInAmplifier.input_mode.getter
    def input_mode(self) -> InputMode:
        """Read voltage input selection, rejecting native current-input modes.

        Returns
        -------
        InputMode
            Single-ended A or differential A minus B voltage input.
        """
        code = self.resource.driver.input_configuration
        if code not in (0, 1):
            raise ValueError("SR830 converter acquisition requires a voltage input")
        return (InputMode.SINGLE_ENDED, InputMode.DIFFERENTIAL)[code]

    @input_mode.setter
    def input_mode(self, value: InputMode) -> None:
        """Select single-ended or differential voltage input.

        Parameters
        ----------
        value : InputMode
            Required voltage input connection.
        """
        self.resource.driver.input_configuration = (
            InputMode.SINGLE_ENDED,
            InputMode.DIFFERENTIAL,
        ).index(value)

    @LockInAmplifier.input_coupling.getter
    def input_coupling(self) -> Coupling:
        """Read voltage input coupling.

        Returns
        -------
        Coupling
            AC or DC coupling.
        """
        return (Coupling.AC, Coupling.DC)[self.resource.driver.input_coupling]

    @input_coupling.setter
    def input_coupling(self, value: Coupling) -> None:
        """Set voltage input coupling.

        Parameters
        ----------
        value : Coupling
            AC or DC input coupling.
        """
        self.resource.driver.input_coupling = (Coupling.AC, Coupling.DC).index(value)

    @LockInAmplifier.input_grounding.getter
    def input_grounding(self) -> InputGrounding:
        """Read input shield grounding through the SR830's native impedances.

        Returns
        -------
        InputGrounding
            Floating (10 kilohm) or grounded (10 ohm) shield connection.
        """
        return (InputGrounding.FLOATING, InputGrounding.GROUNDED)[
            self.resource.driver.input_shield_grounding
        ]

    @input_grounding.setter
    def input_grounding(self, value: InputGrounding) -> None:
        """Select input shield grounding.

        Parameters
        ----------
        value : InputGrounding
            Floating or grounded shield mode.
        """
        self.resource.driver.input_shield_grounding = (
            InputGrounding.FLOATING,
            InputGrounding.GROUNDED,
        ).index(value)

    @LockInAmplifier.reference_source.getter
    def reference_source(self) -> ReferenceSource:
        """Read the reference source.

        Returns
        -------
        ReferenceSource
            External or internal reference.
        """
        return (ReferenceSource.EXTERNAL, ReferenceSource.INTERNAL)[
            self.resource.driver.reference_source
        ]

    @reference_source.setter
    def reference_source(self, value: ReferenceSource) -> None:
        """Select the reference source without changing frequency or trigger edge.

        Parameters
        ----------
        value : ReferenceSource
            External or internal reference source.
        """
        self.resource.driver.reference_source = (
            ReferenceSource.EXTERNAL,
            ReferenceSource.INTERNAL,
        ).index(value)

    @LockInAmplifier.harmonic.getter
    def harmonic(self) -> int:
        """Read detection harmonic.

        Returns
        -------
        int
            Harmonic multiplier of the reference frequency.
        """
        return self.resource.driver.harmonic

    @harmonic.setter
    def harmonic(self, value: int) -> None:
        """Set detection harmonic within native frequency-dependent limits.

        Parameters
        ----------
        value : int
            Positive harmonic multiplier.
        """
        self.resource.driver.harmonic = value

    @LockInAmplifier.synchronous_filter_enabled.getter
    def synchronous_filter_enabled(self) -> bool:
        """Read configured synchronous-filter enablement.

        Returns
        -------
        bool
            True enables automatic native frequency gating.
        """
        return bool(self.resource.driver.sync_filter_status)

    @synchronous_filter_enabled.setter
    def synchronous_filter_enabled(self, value: bool) -> None:
        """Enable native synchronous filtering where frequency permits.

        Parameters
        ----------
        value : bool
            Requested enable setting; does not force activity above the cutoff.
        """
        self.resource.driver.sync_filter_status = int(value)

    @LockInAmplifier.synchronous_filter_active.getter
    def synchronous_filter_active(self) -> bool:
        """Determine activity outside the native frequency-hysteresis band.

        The driver exposes no query for the actual SYNC indicator. Enabled
        operation within 199.21 through 203.12 Hz therefore raises rather than
        recording a guessed state that depends on unobserved frequency history.

        Returns
        -------
        bool
            Actual activity when it can be determined from frequency and enablement.
        """
        if not self.synchronous_filter_enabled:
            return False
        frequency = self.resource.driver.reference_frequency * self.harmonic
        if not isfinite(frequency) or frequency <= 0:
            raise RuntimeError("SR830 reference frequency is unavailable or unlocked")
        if 199.21 <= frequency <= 203.12:
            raise RuntimeError(
                "SR830 sync activity is indeterminate in its 199.21–203.12 Hz hysteresis band"
            )
        return frequency < 199.21

    def auto_range(self) -> None:
        """Run native one-time auto gain and wait for command completion.

        SR830 auto gain is ineffective above a one-second time constant. Reject
        that case explicitly; configure a shorter filter before ranging and then
        restore the desired measurement filter. This command never changes it.
        """
        if self.low_pass_filter.time_constant > 1:
            raise ValueError("SR830 auto_range requires a time constant of at most 1 s")
        self.resource.driver.auto_gain()
        self.resource.driver.wait_until_ready()

    def _wait_to_settle(self, time_constants: float | None = None) -> None:
        """Wait native RC recommendations plus one period for active sync filtering.

        Parameters
        ----------
        time_constants : float or None, optional
            RC time-constant multiplier; None uses the native slope recommendation.
        """
        driver = self.resource.driver
        driver.wait_for_settling(time_constants=time_constants)
        if self.synchronous_filter_active:
            frequency = driver.reference_frequency * self.harmonic
            if not isfinite(frequency) or frequency <= 0:
                raise RuntimeError(
                    "SR830 reference frequency is unavailable or unlocked"
                )
            sleep(1 / frequency)

    def _read_samples(
        self, sample_count: int, sample_rate: float | None
    ) -> LockInAcquisition:
        """Collect a snapshot or complete fresh X/Y storage record.

        Parameters
        ----------
        sample_count : int
            Required number of X/Y pairs.
        sample_rate : float or None
            Periodic rate, or None for a coherent snapshot.

        Returns
        -------
        LockInAcquisition
            Owned voltage samples with inferred relative times and native settings.
        """
        count = sample_count
        driver = self.resource.driver
        self.input_mode  # Verify X/Y are voltage quantities before collecting.
        if sample_rate is None:
            x, y = driver.measure_multiple((1, 2))
            xs, ys = (x,), (y,)
        else:
            driver.pause()
            try:
                driver.data_transfer_mode = 0
                driver.trigger_start_mode = 0
                driver.end_of_buffer_mode = 0
                driver.set_display(1, 0, 0)
                driver.set_display(2, 0, 0)
                for parameter in (1, 2):
                    driver.set_output_offset_expand(parameter, 0.0, 0)
                driver.reset_data_buffers()
                driver.start()
                deadline = monotonic() + count / sample_rate + max(5.0, 2 / sample_rate)
                while driver.buffer_size < count:
                    driver.check_measurement_status()
                    if monotonic() >= deadline:
                        raise TimeoutError(
                            "SR830 storage stopped progressing before the requested record completed"
                        )
                    sleep(min(0.05, 1 / sample_rate))
                driver.pause()
                driver.check_measurement_status()
                xs = driver.get_ascii_buffer_data(1, 0, count)
                ys = driver.get_ascii_buffer_data(2, 0, count)
            finally:
                driver.pause()
        return LockInAcquisition(
            x=xs,
            y=ys,
            time=tuple(i / sample_rate if sample_rate else 0.0 for i in range(count)),
            sample_rate=sample_rate,
            timestamps_inferred=True,
            reference_frequency=driver.reference_frequency,
            settings={
                "sensitivity_code": int(driver.sensitivity),
                "reserve_mode_code": int(driver.reserve_mode),
                "reference_phase_shift_degrees": driver.reference_phase_shift,
                "reference_trigger_code": int(driver.reference_trigger),
                "line_notch_filter_code": int(driver.line_notch_filter_status),
            },
        )

    def cleanup(self) -> None:
        """Stop storage without resetting settings or disconnecting the resource."""
        if self.resource.connected:
            self.resource.driver.pause()


def _create_driver() -> Any:
    """Import the installed SR830 driver and construct it without connecting.

    Returns
    -------
    object
        Disconnected native driver; its resource owns the connection lifecycle.
    """
    from sr830 import SR830  # ty: ignore[unresolved-import]

    return SR830()


class SR830Resource(DriverResource):
    """Own the native SR830 driver connection used by this module's adapter.

    Parameters
    ----------
    resource_name : str
        VISA resource address or alias.
    connect_options : mapping, optional
        Native connection keyword arguments; no settings are applied here.
    """

    def __init__(
        self, resource_name: str, *, connect_options: Mapping[str, Any] | None = None
    ):
        super().__init__(
            resource_name,
            driver_factory=_create_driver,
            connect_options=connect_options,
            reset_method="reset",
            completion_method="wait_until_ready",
        )


def _create_virtual_driver() -> Any:
    """Import the existing virtual SR830 driver without opening hardware.

    Returns
    -------
    object
        Disconnected virtual driver from the same installed driver distribution.
    """
    from virtual_sr830 import VirtualSR830  # ty: ignore[unresolved-import]

    return VirtualSR830()


class VirtualSR830Resource(DriverResource):
    """Own an existing virtual SR830 driver without coupling it to other devices.

    Parameters
    ----------
    resource_name : str
        Resource name passed to the virtual driver's connection interface.
    connect_options : mapping, optional
        Keyword arguments accepted by that virtual driver.
    """

    def __init__(
        self, resource_name: str, *, connect_options: Mapping[str, Any] | None = None
    ):
        super().__init__(
            resource_name,
            driver_factory=_create_virtual_driver,
            connect_options=connect_options,
            reset_method="reset",
            completion_method="wait_until_ready",
        )
