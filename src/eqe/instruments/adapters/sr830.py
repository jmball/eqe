"""SR830 voltage-input configuration and fresh, instrument-clocked X/Y records."""

from __future__ import annotations

from collections.abc import Mapping
from math import isclose, isfinite
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, cast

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

if TYPE_CHECKING:
    from sr830 import SR830
    from virtual_sr830 import VirtualSR830


def _settings() -> Any:
    """Load public native setting enums only when their metadata is needed.

    Returns
    -------
    module
        Installed SR830 settings, including physical-value properties. Importing
        metadata performs no instrument I/O and requires the optional driver.
    """
    from sr830 import settings

    return settings


class SR830LockInAmplifier(LockInAmplifier):
    """Translate role settings into SR830 codes and retain unscaled voltage samples.

    Buffered acquisition selects X/Y display quantities without ratios, offsets,
    or expansion, disables trigger-start and fast transfer, and clears stale
    records after settling. It discards latched LIAS events immediately before
    each measurement and checks for new overload or unlock events afterward;
    reading LIAS consumes its latched events. It leaves collection paused on
    success or failure.
    These storage, display, and output-scaling settings remain in effect after
    acquisition and are not restored. The reference trigger edge and line-notch
    filters remain native settings;
    callers can configure them explicitly through the connected resource driver.
    Construction reads the native driver's fixed capacity and harmonic bounds
    without connecting. The optional driver package must therefore be installed
    when constructing this adapter. Concurrent access or front-panel changes
    during acquisition are unsupported.

    Parameters
    ----------
    name : str
        Logical name of the lock-in amplifier.
    resource : DriverResource
        Borrowed resource containing an installed SR830 driver.
    max_record_samples : int or None, optional
        Installation retention ceiling; native capacity comes from the driver.
    mode : Mode, optional
        Hardware mode by default; virtual drivers may reuse this adapter.
    """

    def __init__(
        self,
        name: str,
        resource: DriverResource[SR830],
        *,
        max_record_samples: int | None = None,
        mode: Mode = Mode.HARDWARE,
    ):
        native = resource.native_driver
        super().__init__(
            name,
            mode,
            hardware_buffer_capacity=native.buffer_capacity,
            max_record_samples=max_record_samples,
            resource=resource,
        )
        minimum, maximum = native.harmonic_limits
        self.update_attribute("harmonic", minimum=minimum, maximum=maximum)

    @property
    def resource(self) -> DriverResource[SR830]:
        """Return the typed shared SR830 resource.

        Returns
        -------
        DriverResource
            Shared resource containing the native lock-in driver.
        """
        return cast(DriverResource["SR830"], super().resource)

    def initialize(self) -> None:
        """Require a connection and discover driver-declared periodic sample rates.

        No measurement settings are written. Harmonic bounds and physical
        sample-rate choices come from the installed driver.
        """
        driver = self.resource.driver
        minimum, maximum = driver.harmonic_limits
        self.update_attribute("harmonic", minimum=minimum, maximum=maximum)
        self.update_attribute("sample_rate", choices=self.sample_rates)

    @LockInAmplifier.low_pass_filter.getter
    def low_pass_filter(self) -> RCFilter:
        """Read the native RC filter as an immutable physical configuration.

        Returns
        -------
        RCFilter
            Per-stage time constant in seconds and order from one through four.
        """
        driver = self.resource.driver
        settings = _settings()
        slope = settings.LowPassFilterSlope(driver.lowpass_filter_slope)
        return RCFilter(
            settings.TimeConstant(driver.time_constant).seconds,
            order=slope.decibels_per_octave // 6,
        )

    @low_pass_filter.setter
    def low_pass_filter(self, value: RCFilter) -> None:
        """Validate the whole filter before writing native time constant and slope.

        Parameters
        ----------
        value : RCFilter
            Time constant and filter order supported by the installed driver.
            Matching tolerates relative floating-point roundoff up to 1e-12.
            Both fields are validated before either setting is written.
        """
        driver = self.resource.driver
        if not isinstance(value, RCFilter):
            raise TypeError("low_pass_filter must be an RCFilter")
        settings = _settings()
        time_constant = next(
            (
                setting
                for setting in settings.TimeConstant
                if isclose(
                    setting.seconds, value.time_constant, rel_tol=1e-12, abs_tol=0.0
                )
            ),
            None,
        )
        slope = next(
            (
                setting
                for setting in settings.LowPassFilterSlope
                if setting.decibels_per_octave == 6 * value.order
            ),
            None,
        )
        if time_constant is None or slope is None:
            raise ValueError("Unsupported SR830 RC filter configuration")
        driver.time_constant = time_constant
        driver.lowpass_filter_slope = slope
        actual = self.low_pass_filter
        if actual.order != value.order or not isclose(
            actual.time_constant, value.time_constant, rel_tol=1e-12, abs_tol=0.0
        ):
            raise RuntimeError(
                "SR830 did not retain the requested filter configuration"
            )

    @property
    def sample_rates(self) -> tuple[float, ...]:
        """Return periodic storage rates declared by the native driver.

        Returns
        -------
        tuple of float
            Available samples per second, excluding trigger-driven storage.
        """
        return tuple(
            sorted(
                setting.hertz
                for setting in _settings().SampleRate
                if setting.hertz is not None
            )
        )

    @LockInAmplifier.sample_rate.getter
    def sample_rate(self) -> float:
        """Read the selected regular storage rate, rejecting trigger-clocked mode.

        Returns
        -------
        float
            Actual samples per second.
        """
        driver = self.resource.driver
        rate = _settings().SampleRate(driver.sample_rate).hertz
        if rate is None:
            raise ValueError("Select a periodic SR830 sample rate before acquiring")
        return rate

    @sample_rate.setter
    def sample_rate(self, value: float) -> None:
        """Select an exact supported periodic sample rate.

        Parameters
        ----------
        value : float
            Samples per second from sample_rates.
        """
        driver = self.resource.driver
        setting = next(
            (setting for setting in _settings().SampleRate if setting.hertz == value),
            None,
        )
        if setting is None:
            raise ValueError("Unsupported SR830 periodic sample rate")
        driver.sample_rate = setting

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
        """Read native synchronous-filter activity, rejecting unknown state.

        The driver owns frequency gating and hysteresis. Unknown activity cannot
        satisfy the common role's boolean recording and settling requirements.

        Returns
        -------
        bool
            Activity reported by the native driver.

        Raises
        ------
        RuntimeError
            If the driver cannot determine the actual activity.
        """
        active = self.resource.driver.synchronous_filter_active
        if active is None:
            raise RuntimeError("SR830 synchronous-filter activity is unknown")
        return active

    def auto_range(self, *, timeout: float | None = None) -> None:
        """Run native auto gain and rely on its completion wait.

        Native validation reports when auto gain is unavailable for the current
        settings. This adapter does not duplicate eligibility rules or change
        the filter to make the operation available. A supplied timeout is a
        positive completion-wait budget in seconds; timeout does not necessarily
        abort auto gain. Acquisition settling is a separate operation.

        Parameters
        ----------
        timeout : float or None, optional
            Native completion-wait budget in seconds, or None to preserve the
            driver's default.
        """
        driver = self.resource.driver
        if timeout is None:
            driver.auto_gain()
        else:
            driver.auto_gain(timeout=timeout)

    def _check_measurement_status(self) -> None:
        """Raise when the native LIAS register reports a measurement fault.

        The driver exposes LIAS as a diagnostic property and leaves the policy
        for overload and reference unlock to its caller.
        """
        from sr830 import InstrumentError

        LiaStatusFlag = _settings().LiaStatusFlag
        status = self.resource.driver.lia_status
        errors = [
            message
            for flag, message in (
                (LiaStatusFlag.INPUT_OVERLOAD, "Input or amplifier overload"),
                (LiaStatusFlag.FILTER_OVERLOAD, "Time constant filter overload"),
                (LiaStatusFlag.OUTPUT_OVERLOAD, "Output overload"),
                (LiaStatusFlag.REFERENCE_UNLOCK, "Reference unlock detected"),
            )
            if status & flag
        ]
        if errors:
            raise InstrumentError("; ".join(errors))

    def _discard_measurement_status(self) -> None:
        """Read and consume LIAS events predating the next measurement."""
        _ = self.resource.driver.lia_status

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
            # Discard latched configuration and settling events before SNAP.
            self._discard_measurement_status()
            x, y = driver.measure_multiple((1, 2))
            self._check_measurement_status()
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
                # Ignore setup events, then monitor events from this acquisition.
                self._discard_measurement_status()
                driver.start()
                deadline = monotonic() + count / sample_rate + max(5.0, 2 / sample_rate)
                while driver.buffer_size < count:
                    self._check_measurement_status()
                    if monotonic() >= deadline:
                        raise TimeoutError(
                            "SR830 storage stopped progressing before the requested record completed"
                        )
                    sleep(min(0.05, 1 / sample_rate))
                driver.pause()
                self._check_measurement_status()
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


def _create_driver() -> SR830:
    """Import the installed SR830 driver and construct it without connecting.

    Returns
    -------
    object
        Disconnected native driver; its resource owns the connection lifecycle.
    """
    from sr830 import SR830

    return SR830()


class SR830Resource(DriverResource["SR830"]):
    """Own the native SR830 driver connection used by this module's adapter.

    Parameters
    ----------
    resource_name : str
        VISA resource address or alias.
    connect_options : mapping, optional
        Native connection keyword arguments; no settings are applied here.
    """

    driver_id = "srs_sr830"

    def __init__(
        self, resource_name: str, *, connect_options: Mapping[str, Any] | None = None
    ):
        super().__init__(
            resource_name,
            driver_factory=_create_driver,
            connect_options=connect_options,
        )

    def reset(self) -> None:
        """Restore SR830 defaults explicitly and wait until the driver is ready.

        This affects all lock-in settings and acquisition state shared through
        this resource. Reinitialize the adapter and reapply experiment settings.
        """
        self.driver.reset()
        self.driver.wait_until_ready()


def _create_virtual_driver() -> VirtualSR830:
    """Import the existing virtual SR830 driver without opening hardware.

    Returns
    -------
    object
        Disconnected virtual driver from the same installed driver distribution.
    """
    from virtual_sr830 import VirtualSR830

    return VirtualSR830()


class VirtualSR830Resource(DriverResource["VirtualSR830"]):
    """Own an existing virtual SR830 driver without coupling it to other devices.

    Parameters
    ----------
    resource_name : str
        Resource name passed to the virtual driver's connection interface.
    connect_options : mapping, optional
        Keyword arguments accepted by that virtual driver.
    """

    driver_id = "virtual_sr830"

    def __init__(
        self, resource_name: str, *, connect_options: Mapping[str, Any] | None = None
    ):
        super().__init__(
            resource_name,
            driver_factory=_create_virtual_driver,
            connect_options=connect_options,
        )

    def reset(self) -> None:
        """Reset the virtual SR830 explicitly and wait until it is ready."""
        self.driver.reset()
        self.driver.wait_until_ready()
