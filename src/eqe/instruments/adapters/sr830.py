"""SR830 voltage-input configuration and fresh, instrument-clocked X/Y records."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from math import hypot, isclose, isfinite
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, cast

from ..acquisition import LockInAcquisition
from ..attributes import instrument_attribute
from ..config import Mode
from ..filters import RCFilter, positive_number
from ..roles import (
    Coupling,
    InputGrounding,
    InputMode,
    LockInAmplifier,
    ReferenceSource,
)
from ..stopping import check_stop, wait_or_stop
from .common import DriverResource

if TYPE_CHECKING:
    from sr830 import SR830
    from virtual_sr830 import VirtualSR830


def _pause(seconds: float, stop: threading.Event | None) -> None:
    """Wait on the host, ending early when a stop is requested.

    Parameters
    ----------
    seconds : float
        Nonnegative delay in seconds.
    stop : threading.Event or None
        Stop request; None sleeps the full delay.

    Raises
    ------
    MeasurementStopped
        If stop is set before or during the wait.
    """
    if stop is None:
        sleep(seconds)
    else:
        wait_or_stop(seconds, stop)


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
    acquisition and are not restored. Reference trigger edge and line-notch
    filters are writable through native enum names. Each acquisition also
    records four sequential AUX input readings; they are not simultaneous with
    X/Y or with one another.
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
        self._auto_range_mode = "native"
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
        settings = _settings()
        self.update_attribute(
            "reference_trigger",
            choices=tuple(setting.name for setting in settings.ReferenceTrigger),
        )
        self.update_attribute(
            "line_notch_filter",
            choices=tuple(setting.name for setting in settings.LineNotchFilter),
        )

    @instrument_attribute(str)
    def reference_trigger(self) -> str:
        """Read external reference edge using its native enum member name.

        Returns
        -------
        str
            Native ReferenceTrigger member name.
        """
        return _settings().ReferenceTrigger(self.resource.driver.reference_trigger).name

    @reference_trigger.setter
    def reference_trigger(self, value: str) -> None:
        """Set the SR830 external reference trigger edge by native enum name.

        Parameters
        ----------
        value : str
            ReferenceTrigger member name, such as TTL_RISING_EDGE.
        """
        try:
            setting = _settings().ReferenceTrigger[value]
        except KeyError as exc:
            raise ValueError(f"Unsupported SR830 reference trigger: {value}") from exc
        self.resource.driver.reference_trigger = setting

    @instrument_attribute(str)
    def line_notch_filter(self) -> str:
        """Read the configured line-frequency notch filter mode.

        Returns
        -------
        str
            Native LineNotchFilter member name.
        """
        return (
            _settings()
            .LineNotchFilter(self.resource.driver.line_notch_filter_status)
            .name
        )

    @line_notch_filter.setter
    def line_notch_filter(self, value: str) -> None:
        """Set line-notch filtering by native enum name.

        Parameters
        ----------
        value : str
            LineNotchFilter member name, such as BOTH.
        """
        try:
            setting = _settings().LineNotchFilter[value]
        except KeyError as exc:
            raise ValueError(f"Unsupported SR830 line notch filter: {value}") from exc
        self.resource.driver.line_notch_filter_status = setting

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

    @instrument_attribute(str, choices=("native", "custom"))
    def auto_range_mode(self) -> str:
        """Read whether ranging uses the native command or software search.

        Returns
        -------
        str
            Native by default; custom supports time constants above one second.
        """
        return self._auto_range_mode

    @auto_range_mode.setter
    def auto_range_mode(self, value: str) -> None:
        """Select the ranging algorithm without changing hardware gain.

        Parameters
        ----------
        value : str
            Either native or custom. Assignment requires a connected resource.
        """
        self.resource.driver
        self._auto_range_mode = value

    def auto_range(
        self, *, timeout: float | None = None, stop: threading.Event | None = None
    ) -> None:
        """Select a range using the configured native or custom algorithm.

        Custom ranging starts at the largest full scale and runs Auto Reserve
        for each candidate. Settled X/Y magnitudes target 20--80% of full scale.
        Reversing into a visited range retains the larger range after a fresh
        safety check. Weak signals at minimum full scale are accepted. Changes
        to the requested RC filter or unresolved overloads raise explicitly.

        Parameters
        ----------
        timeout : float or None, optional
            Native mode forwards this completion budget to Auto Gain. Custom
            mode uses an overall budget checked between operations and passes
            remaining time to Auto Reserve. Settling and transport operations
            cannot be interrupted; an expired budget is reported on return.
            None uses native command defaults with a bounded number of steps.
        stop : threading.Event or None, optional
            Stop request. Custom mode checks it before each candidate range and
            during each settling wait. Native Auto Gain is one instrument
            command, so the request is checked only before it starts.
        """
        check_stop(stop)
        driver = self.resource.driver
        if self.auto_range_mode == "native":
            if timeout is None:
                driver.auto_gain()
            else:
                driver.auto_gain(timeout=timeout)
            return
        self._custom_auto_range(timeout, stop)

    def _custom_auto_range(
        self, timeout: float | None, stop: threading.Event | None = None
    ) -> None:
        """Search driver-declared voltage ranges with reserve-aware settling.

        Parameters
        ----------
        timeout : float or None
            Optional overall search budget in seconds.
        stop : threading.Event or None, optional
            Stop request checked before each candidate and while settling.
        """
        deadline = (
            None
            if timeout is None
            else monotonic() + positive_number(timeout, "timeout")
        )
        driver = self.resource.driver
        self.input_mode  # Reject current inputs before interpreting volts.
        requested_filter = self.low_pass_filter
        settings = _settings()
        ranges = sorted(settings.Sensitivity, key=lambda item: item.multiplier)
        index = len(ranges) - 1
        visited: set[int] = set()
        final_check = False
        flags = settings.LiaStatusFlag
        for _ in range(len(ranges) + 1):
            check_stop(stop)
            self._range_budget(deadline)
            visited.add(index)
            driver.sensitivity = ranges[index]
            remaining = self._range_budget(deadline)
            if remaining is None:
                driver.auto_reserve()
            else:
                driver.auto_reserve(timeout=remaining)
            self._range_budget(deadline)
            if self.low_pass_filter != requested_filter:
                raise RuntimeError(
                    "SR830 changed the requested RC filter while ranging"
                )
            self._discard_measurement_status()
            self._wait_to_settle(stop=stop)
            self._range_budget(deadline)
            if self.low_pass_filter != requested_filter:
                raise RuntimeError(
                    "SR830 changed the requested RC filter while settling"
                )
            x, y = driver.measure_multiple((1, 2))
            magnitude = hypot(x, y)
            status = driver.lia_status
            self._range_budget(deadline)
            if status & flags.REFERENCE_UNLOCK:
                raise RuntimeError("SR830 reference unlocked during ranging")
            if not isfinite(magnitude):
                raise RuntimeError("SR830 returned a nonfinite ranging reading")
            overloaded = bool(
                status
                & (flags.INPUT_OVERLOAD | flags.FILTER_OVERLOAD | flags.OUTPUT_OVERLOAD)
            )
            full_scale = ranges[index].multiplier
            unsafe = overloaded or magnitude > full_scale
            if unsafe:
                if final_check or index == len(ranges) - 1:
                    raise RuntimeError(
                        "SR830 overload persists after reserve adjustment"
                    )
                next_index = index + 1
            elif final_check:
                return
            elif magnitude < 0.2 * full_scale and index > 0:
                next_index = index - 1
            elif magnitude > 0.8 * full_scale and index < len(ranges) - 1:
                next_index = index + 1
            else:
                return
            if next_index in visited:
                index = max(index, next_index)
                final_check = True
            else:
                index = next_index
        raise RuntimeError("SR830 could not establish a stable acquisition range")

    @staticmethod
    def _range_budget(deadline: float | None) -> float | None:
        """Check the custom search deadline and return remaining seconds.

        Parameters
        ----------
        deadline : float or None
            Monotonic deadline, or None when no overall budget was requested.

        Returns
        -------
        float or None
            Positive remaining time, or None for native command defaults.

        Raises
        ------
        TimeoutError
            If the search budget has expired.
        """
        if deadline is None:
            return None
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("SR830 custom ranging exceeded its completion budget")
        return remaining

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

    def _wait_to_settle(
        self,
        time_constants: float | None = None,
        stop: threading.Event | None = None,
    ) -> None:
        """Wait native RC recommendations plus one period for active sync filtering.

        The native driver calculates the delay (settling_delay); this adapter
        waits it, so a stop request ends the wait at once.

        Parameters
        ----------
        time_constants : float or None, optional
            RC time-constant multiplier; None uses the native slope recommendation.
        stop : threading.Event or None, optional
            Stop request; when set, raise MeasurementStopped without waiting.
        """
        driver = self.resource.driver
        delay = driver.settling_delay(time_constants=time_constants)
        if self.synchronous_filter_active:
            frequency = driver.reference_frequency * self.harmonic
            if not isfinite(frequency) or frequency <= 0:
                raise RuntimeError(
                    "SR830 reference frequency is unavailable or unlocked"
                )
            delay += 1 / frequency
        _pause(delay, stop)

    def _read_samples(
        self,
        sample_count: int,
        sample_rate: float | None,
        stop: threading.Event | None = None,
    ) -> LockInAcquisition:
        """Collect a snapshot or complete fresh X/Y storage record.

        Parameters
        ----------
        sample_count : int
            Required number of X/Y pairs.
        sample_rate : float or None
            Periodic rate, or None for a coherent snapshot.
        stop : threading.Event or None, optional
            Stop request checked while the record fills. When set, storage is
            paused and MeasurementStopped is raised.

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
                    _pause(min(0.05, 1 / sample_rate), stop)
                driver.pause()
                xs = driver.get_ascii_buffer_data(1, 0, count)
                ys = driver.get_ascii_buffer_data(2, 0, count)
            finally:
                driver.pause()
        auxiliary = {
            f"aux{channel}": float(driver.get_aux_in(channel))
            for channel in range(1, 5)
        }
        self._check_measurement_status()
        return LockInAcquisition(
            x=xs,
            y=ys,
            time=tuple(i / sample_rate if sample_rate else 0.0 for i in range(count)),
            sample_rate=sample_rate,
            timestamps_inferred=True,
            reference_frequency=driver.reference_frequency,
            auxiliary=auxiliary,
            settings={
                "auto_range_mode": self.auto_range_mode,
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
