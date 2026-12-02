"""Role contracts. Concrete adapters declare their supported attributes.

Optional attributes must not be declared by an adapter that cannot provide them.
See docs/instruments.md for the attribute names, units, and command semantics.
"""

import threading
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import replace
from enum import Enum
from math import ceil, isfinite
from numbers import Real
from time import time
from typing import cast

from .acquisition import LockInAcquisition
from .attributes import instrument_attribute
from .base import Instrument, Resource
from .config import Mode
from .filters import RCFilter, positive_number
from .stopping import check_stop


class Coupling(str, Enum):
    """AC/DC coupling modes for lock-in inputs and current-to-voltage converters."""

    AC = "ac"
    DC = "dc"


class InputMode(str, Enum):
    """Lock-in input connection modes."""

    SINGLE_ENDED = "single_ended"
    DIFFERENTIAL = "differential"


class InputGrounding(str, Enum):
    """Input shield grounding choices; floating does not imply galvanic isolation.

    Concrete adapters document the electrical connection provided by each mode.
    """

    GROUNDED = "grounded"
    FLOATING = "floating"


class ReferenceSource(str, Enum):
    """Lock-in reference signal sources."""

    INTERNAL = "internal"
    EXTERNAL = "external"


class LockInAmplifier(Instrument):
    """Coordinate X/Y sampling while adapters supply hardware operations.

    Callers explicitly configure low_pass_filter and other supported properties,
    optionally auto_range(), then acquire(). Acquisition settles by default using
    the adapter recommendation; settling_time_constants=0 skips that wait. A None duration
    selects one fresh filtered X/Y pair. Positive durations select regular
    instrument-timed samples, preserving the full record for offline analysis.
    Acquisition never automatically ranges or changes filter settings.

    The common acquire() uses the explicitly selected sample_rate and rejects
    records exceeding buffer_capacity without changing that rate. Streaming
    adapters advertise sustainable rates and require a configured retention limit.
    Adapters must detect overflow, data loss, and incomplete acquisition rather
    than silently returning shortened or interpolated data.

    The low_pass_filter property returns an immutable RCFilter value. Assign a
    complete configuration to validate and apply it; dataclasses.replace() can
    preserve unchanged fields. Reading a field never writes hardware. Constructors
    perform no I/O. Hardware validation must happen before writes where possible;
    failed writes must not be represented as successful cached configuration.

    Other setup properties are optional instrument attributes. Unsupported
    declarations are absent on instances. Sensitivity, range, and reserve remain
    adapter-specific. Optional synchronous-filter controls remain separate from
    the RC configuration. Acquisition records supported enable and activity states.

    Attributes
    ----------
    low_pass_filter : RCFilter
        Immutable low-pass configuration; order counts stages and time_constant is
        the per-stage value in seconds. Only RC filters are currently modeled.
    sample_rate : float
        User-selected regular acquisition rate in samples/s; getter reads actual rate.
    sample_rates : tuple of float
        Supported regular acquisition rates in samples/s, including transfer limits.
    hardware_buffer_capacity : int or None
        Fixed instrument capacity per X/Y channel; None for streaming acquisition.
    max_record_samples : int or None
        Configured read-only retention ceiling, required for streaming instruments.
    buffer_capacity : int
        Smaller of hardware capacity and configured ceiling, omitting absent limits.
    input_mode : InputMode
        Optional single-ended or differential input selection.
    input_coupling : Coupling
        Optional AC/DC voltage input coupling, separate from current-to-voltage conversion coupling.
    input_grounding : InputGrounding
        Optional grounded or floating shield connection, as documented by adapter.
    reference_source : ReferenceSource
        Optional internal or external reference selection.
    harmonic : int
        Optional detection harmonic; one selects the fundamental.
    synchronous_filter_enabled : bool
        Optional configured enable setting. Hardware may gate actual activity by
        frequency even when enabled. Assignment is explicit, not automatic.
    synchronous_filter_active : bool
        Optional read-only actual activity, including native frequency gating.
        Adapters exposing enablement must also expose this state for recording.
    """

    def __init__(
        self,
        name: str,
        mode: Mode,
        *,
        hardware_buffer_capacity: int | None,
        max_record_samples: int | None = None,
        resource: Resource | None = None,
    ):
        """Validate fixed recording limits without connecting or applying settings.

        Parameters
        ----------
        name : str
            Logical instrument name.
        mode : Mode
            Hardware, virtual, or disabled implementation mode.
        hardware_buffer_capacity : int or None
            Positive native capacity per X/Y channel, supplied by the concrete
            adapter from its model specifications. None indicates streaming.
        max_record_samples : int or None, optional
            Positive installation-configured maximum retained pairs. Optional
            for fixed hardware buffers; required for streaming. Larger ceilings
            cannot increase hardware capacity. This value is not a runtime setting.

        resource : Resource or None, optional
            Shared controller borrowed by this adapter; None for resource-free
            implementations. Connection ownership remains with the session.

        Raises
        ------
        TypeError
            If a supplied limit is not an integer or is a boolean.
        ValueError
            If a supplied limit is nonpositive or both limits are absent.
        """
        limits = {
            "hardware_buffer_capacity": hardware_buffer_capacity,
            "max_record_samples": max_record_samples,
        }
        for field, value in limits.items():
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(f"{field} must be an integer or None")
                if value < 1:
                    raise ValueError(f"{field} must be positive")
        if hardware_buffer_capacity is None and max_record_samples is None:
            raise ValueError("Streaming adapters require max_record_samples")
        self._hardware_buffer_capacity = hardware_buffer_capacity
        self._max_record_samples = max_record_samples
        self._buffer_capacity = min(
            value for value in limits.values() if value is not None
        )
        super().__init__(name, mode, resource=resource)

    @instrument_attribute(InputMode, optional=True)
    @abstractmethod
    def input_mode(self) -> InputMode:
        """Declare the optional input mode property.

        Returns
        -------
        InputMode
            Single-ended or differential voltage input selection.
        """
        ...

    @instrument_attribute(Coupling, optional=True)
    @abstractmethod
    def input_coupling(self) -> Coupling:
        """Declare the optional input coupling property.

        Returns
        -------
        Coupling
            AC or DC coupling of the lock-in voltage input.
        """
        ...

    @instrument_attribute(InputGrounding, optional=True)
    @abstractmethod
    def input_grounding(self) -> InputGrounding:
        """Declare the optional input grounding property.

        Returns
        -------
        InputGrounding
            Input shield connection; electrical details depend on the adapter.
        """
        ...

    @instrument_attribute(ReferenceSource, optional=True)
    @abstractmethod
    def reference_source(self) -> ReferenceSource:
        """Declare the optional reference source property.

        Returns
        -------
        ReferenceSource
            Internal or external reference selection.
        """
        ...

    @instrument_attribute(int, optional=True)
    @abstractmethod
    def harmonic(self) -> int:
        """Declare the optional harmonic property.

        Returns
        -------
        int
            Detection harmonic, with 1 denoting the fundamental.
        """
        ...

    @instrument_attribute(bool, optional=True)
    @abstractmethod
    def synchronous_filter_enabled(self) -> bool:
        """Read the optional configured synchronous or sinc filter enable setting.

        Returns
        -------
        bool
            Native enable request, which does not guarantee activity at every
            frequency. Concrete adapters add a setter for user configuration.
        """
        ...

    @instrument_attribute(bool, optional=True)
    @abstractmethod
    def synchronous_filter_active(self) -> bool:
        """Read whether the optional synchronous or sinc filter is actually active.

        Returns
        -------
        bool
            Actual activity considering frequency, reference mode, and native
            gating. Implement as read-only; do not infer it from enablement alone.
        """
        ...

    @instrument_attribute(RCFilter)
    @abstractmethod
    def low_pass_filter(self) -> RCFilter:
        """Read the complete current low-pass configuration as an immutable value.

        Returns
        -------
        RCFilter
            Current per-stage time constant and order, independent of later writes.
        """
        ...

    @low_pass_filter.setter
    @abstractmethod
    def low_pass_filter(self, value: RCFilter) -> None:
        """Validate and apply a complete low-pass configuration.

        Parameters
        ----------
        value : RCFilter
            Immutable configuration. Check connection state and hardware-specific
            limits before writing; reject disconnected assignments without caching
            them. Report I/O failures without caching success. Do not change
            synchronous filtering.
        """
        ...

    @instrument_attribute(float, unit="Hz")
    @abstractmethod
    def sample_rate(self) -> float:
        """Read the actual selected regular recording rate.

        Returns
        -------
        float
            Samples per second, including native rate quantization/readback.
        """
        ...

    @sample_rate.setter
    @abstractmethod
    def sample_rate(self, value: float) -> None:
        """Validate a supported rate and configure regular instrument-timed sampling.

        Parameters
        ----------
        value : float
            Positive finite samples/s supported by the concrete adapter. Check
            connection and native/transfer limits before writing. Reject unsupported
            settings rather than silently choosing a different acquisition rate.
        """
        ...

    @property
    @abstractmethod
    def sample_rates(self) -> tuple[float, ...]:
        """Return rates supported for complete, regular X/Y acquisitions.

        Returns
        -------
        tuple of float
            Available rates in samples/s after instrument and transfer limits.
        """
        ...

    @property
    def hardware_buffer_capacity(self) -> int | None:
        """Read the fixed native capacity supplied at construction.

        Returns
        -------
        int or None
            Samples per channel, or None for streaming without a fixed record limit.
        """
        return self._hardware_buffer_capacity

    @property
    def max_record_samples(self) -> int | None:
        """Read the optional configured retention ceiling without hardware access.

        Returns
        -------
        int or None
            Configured maximum pairs per record, or None when hardware alone limits it.
        """
        return self._max_record_samples

    @property
    def buffer_capacity(self) -> int:
        """Read the effective limit; never larger than either supplied ceiling.

        Returns
        -------
        int
            Maximum retained sample pairs, valid before connecting and read-only.
        """
        return self._buffer_capacity

    def acquire(
        self,
        duration: float | None = None,
        *,
        settling_time_constants: float | None = None,
        stop: threading.Event | None = None,
    ) -> LockInAcquisition:
        """Settle, then record one pair or a regular record without changing settings.

        Timed records use the selected sample_rate. Overflow raises without
        reducing the rate or modifying any settings.
        Do not change the filter or silently truncate, wrap, or decimate samples.
        RC attenuation at Nyquist is returned as a diagnostic, not an aliasing
        guarantee. No universal rejection threshold has been selected.

        Parameters
        ----------
        duration : float or None, optional
            Positive finite recording time in seconds, excluding settling and
            transfer. None takes one filtered X/Y pair. Zero is invalid.
            Count is ceil(duration * rate); nominal time is count / rate,
            while first-to-last sample span is (count - 1) / rate.
        settling_time_constants : float or None, optional
            Nonnegative multiplier passed to the adapter's private settling
            method. None selects its recommendation for the complete active
            filter chain. Zero skips settling entirely. Positive overrides use
            the nominal low-pass time constant; the adapter also accounts for
            additional active filter stages. Every call waits afresh, without
            tracking earlier changes or elapsed time.
        stop : threading.Event or None, optional
            Stop request. When set, settling and record waits end promptly and
            MeasurementStopped is raised; an instrument command already in
            progress completes first. None waits without interruption.

        Returns
        -------
        LockInAcquisition
            Owned full samples, vector-average properties, actual timing, and
            filter snapshot. No uncertainty estimate is calculated.

        Raises
        ------
        TypeError
            If duration or settling_time_constants has an invalid type.
        ValueError
            If duration/settling override is invalid or the selected rate would
            exceed recording capacity.
        RuntimeError
            If capabilities are invalid, or data count/rate/settings do not match.
            Adapters also raise for loss, overflow, overload, or incomplete records.
        MeasurementStopped
            If stop is set before or during settling or recording.
        """
        check_stop(stop)
        if settling_time_constants is not None:
            if isinstance(settling_time_constants, bool) or not isinstance(
                settling_time_constants, Real
            ):
                raise TypeError("settling_time_constants must be a real number or None")
            if not isfinite(settling_time_constants) or settling_time_constants < 0:
                raise ValueError(
                    "settling_time_constants must be finite and nonnegative"
                )
        rate = None
        count = 1
        if duration is not None:
            duration = positive_number(duration, "duration")
            capacity = self.buffer_capacity
            try:
                rate = positive_number(self.sample_rate, "sample_rate")
            except (TypeError, ValueError) as error:
                raise RuntimeError("Adapter returned an invalid sample_rate") from error
            required = duration * rate
            if not isfinite(required) or required > capacity:
                raise ValueError(
                    f"Duration {duration:g} s at {rate:g} samples/s exceeds capacity "
                    f"{capacity} pairs; maximum duration is {capacity / rate:g} s. "
                    "Shorten duration or explicitly choose another supported rate."
                )
            count = max(1, ceil(required))
        if (
            "synchronous_filter_enabled" in self.attributes
            and "synchronous_filter_active" not in self.attributes
        ):
            raise RuntimeError(
                "Synchronous filter enablement requires readable active state"
            )
        if settling_time_constants != 0:
            self._wait_to_settle(settling_time_constants, stop=stop)
        check_stop(stop)
        if rate is not None and self.sample_rate != rate:
            raise RuntimeError("Sample rate changed while settling")
        low_pass = self.low_pass_filter
        common_settings = {
            "settling_time_constants": settling_time_constants,
            "hardware_buffer_capacity": self.hardware_buffer_capacity,
            "max_record_samples": self.max_record_samples,
            "buffer_capacity": self.buffer_capacity,
        }
        for name in (
            "input_mode",
            "input_coupling",
            "input_grounding",
            "reference_source",
            "harmonic",
            "synchronous_filter_enabled",
            "synchronous_filter_active",
        ):
            if name in self.attributes:
                value = getattr(self, name)
                common_settings[name] = (
                    value.value if isinstance(value, Enum) else value
                )
        started_at = time()
        result = self._read_samples(count, rate, stop=stop)
        if len(result.x) != count or result.sample_rate != rate:
            raise RuntimeError(
                "Adapter returned an incomplete record or a different rate"
            )
        if rate is not None and self.sample_rate != rate:
            raise RuntimeError("Sample rate changed during acquisition")
        if self.low_pass_filter != low_pass:
            raise RuntimeError("Low-pass configuration changed during acquisition")
        for name in ("synchronous_filter_enabled", "synchronous_filter_active"):
            if name in common_settings and getattr(self, name) != common_settings[name]:
                raise RuntimeError(
                    "Synchronous filter state changed during acquisition"
                )
        detection_frequency = result.detection_frequency
        if detection_frequency is None and result.reference_frequency is not None:
            harmonic = common_settings.get("harmonic", result.settings.get("harmonic"))
            if (
                isinstance(harmonic, int)
                and not isinstance(harmonic, bool)
                and harmonic > 0
            ):
                detection_frequency = result.reference_frequency * harmonic
        return replace(
            result,
            detection_frequency=detection_frequency,
            requested_duration=duration,
            low_pass_filter=low_pass,
            started_at=started_at,
            settings={**result.settings, **common_settings},
        )

    @abstractmethod
    def _read_samples(
        self,
        sample_count: int,
        sample_rate: float | None,
        stop: threading.Event | None = None,
    ) -> LockInAcquisition:
        """Collect fresh, instrument-timed samples and stop recording on all exits.

        Clear acquisition buffers or discard stale streamed data before recording,
        after the settling wait. This belongs to the concrete acquisition method,
        not Resource.reset(): never reset instrument settings to prepare a record.
        Snapshots must also return fresh data. Use one-shot storage or bounded
        streaming; allow no wraparound, data loss, interpolation, or stale samples.
        Configure X/Y traces without ratios, offsets, or expansion affecting their
        units. Configure native immediate/free-running acquisition and disable
        external trigger/gate dependencies. Use finite native waits or no-progress
        checks where needed; successful status queries do not prove sampling is
        advancing. Keep transport timeouts in the resource/driver. Detect overload
        and reference loss where the hardware supports it.
        Timing must come from hardware or actual regular rate, never Python sleeps
        between queries. Snapshot X/Y should be read simultaneously if supported.

        Parameters
        ----------
        sample_count : int
            Exact number of fresh pairs required, or one for a snapshot.
        sample_rate : float or None
            Supported rate in samples/s, or None for a single filtered reading.
        stop : threading.Event or None, optional
            Stop request checked while waiting for a record. When set, stop
            recording and raise MeasurementStopped (see wait_or_stop).

        Returns
        -------
        LockInAcquisition
            Full X/Y record with relative times, actual rate, timestamp provenance,
            and any auxiliary readings, reference frequency, and native settings.
            The role adds requested duration and filter snapshot. Supply the actual
            detection_frequency directly, or provide reference_frequency and a
            known harmonic for 2f diagnostics. Never assume an unknown harmonic
            equals one.
        """
        ...

    @abstractmethod
    def auto_range(
        self, *, timeout: float | None = None, stop: threading.Event | None = None
    ) -> None:
        """Select suitable acquisition ranges once and wait for adjustment to finish.

        Concrete adapters use native commands or a software algorithm to select
        settings appropriate to the total input, including interfering signals.
        They handle coupled controls such as sensitivity and reserve internally,
        using margins to avoid unnecessary range changes, and check for overload.
        Report failure if usable acquisition settings cannot be established.

        This command does not enable continuous ranging, change measurement
        units, acquire a returned reading, or perform final signal settling.
        Subsequent acquire() performs settling unless explicitly disabled.
        Implementation-specific sampling for range selection is permitted.

        Parameters
        ----------
        timeout : float or None, optional
            Positive maximum completion-wait budget in seconds. None leaves the
            native driver's default budget in effect. A timeout does not
            necessarily stop the instrument's auto-ranging operation. This wait
            is separate from acquisition settling.
        stop : threading.Event or None, optional
            Stop request checked between ranging steps and during host-side
            settling waits. When set, raise MeasurementStopped; a native ranging
            command already in progress completes first.

        Raises
        ------
        RuntimeError
            If suitable acquisition settings cannot be established. Driver and
            communication errors propagate rather than being treated as success.
        TimeoutError
            If the native completion wait exceeds its budget. The instrument may
            continue auto-ranging after this exception.
        MeasurementStopped
            If stop is set.
        """

    @abstractmethod
    def _wait_to_settle(
        self,
        time_constants: float | None = None,
        stop: threading.Event | None = None,
    ) -> None:
        """Wait for the complete active filter chain before sample collection.

        Called by acquire() for None or a positive, finite time_constants value.
        None selects the instrument recommendation using all active stages,
        including synchronous/sinc filtering. Positive values override the nominal
        low-pass multiplier; account for additional stages as appropriate. Wait
        the full delay from invocation without changing settings or acquiring
        data. Zero is handled by acquire() and does not call this method.

        Parameters
        ----------
        time_constants : float or None, optional
            Nonnegative multiplier for the active filter's nominal time constant.
            None selects the instrument's recommendation for its current filter
            configuration.
        stop : threading.Event or None, optional
            Stop request. Wait with wait_or_stop so a set event ends the wait at
            once with MeasurementStopped.

        Raises
        ------
        ValueError
            If the multiplier, time constant, or resulting delay is invalid.
        MeasurementStopped
            If stop is set before or during the wait.
        """
        ...


class Monochromator(Instrument):
    """Define the interface for selecting the wavelength of measurement light.

    Concrete adapters translate wavelength requests into driver operations. They
    select the appropriate grating and optical filter using installation-configured
    wavelength thresholds and wait for all required movement to complete before
    returning from an assignment. The experiment can then wait for signal settling
    separately, without implementing optical component selection or motion polling.

    Subclasses implement the wavelength property and inherited initialization
    contract. They declare grating and filter properties when those controls are
    supported, so callers can also select optical components explicitly. Supported
    wavelength ranges and resolutions belong to the concrete adapter.

    The wavelength used after scans and for manual alignment is not a property
    of the instrument; it is the experiment's utilities.monochromator.wavelength
    default.

    Parameters
    ----------
    name : str
        Logical instrument name.
    mode : Mode
        Hardware, virtual, or disabled implementation mode.
    resource : Resource or None, optional
        Borrowed controller, or None for resource-free adapters.

    Attributes
    ----------
    wavelength : float
        Selected wavelength in nanometres; assignment blocks until movement ends.
    grating : int
        One-based grating position, when supported.
    filter : int
        One-based optical filter position, when supported.
    """

    grating: int
    filter: int

    @instrument_attribute(float, unit="nm")
    @abstractmethod
    def wavelength(self) -> float:
        """Return the selected wavelength.

        Returns
        -------
        float
            Wavelength in nanometers.
        """
        ...


def wavelength_position(wavelength: float, thresholds: tuple[float, ...]) -> int:
    """One-based grating/filter position; equality remains on the lower position.

    Concrete adapters supply validated installation thresholds and perform
    the movement. A threshold is crossed only above its exact wavelength.

    Parameters
    ----------
    wavelength : float
        Requested wavelength in nanometers.
    thresholds : tuple of float
        Strictly increasing, nonnegative wavelength boundaries in nanometers.

    Returns
    -------
    int
        One-based position selected by the threshold convention.

    Raises
    ------
    ValueError
        If the wavelength or thresholds are non-finite, negative, or unordered.
    """
    if not isfinite(wavelength) or wavelength < 0:
        raise ValueError("Wavelength must be finite and nonnegative")
    if any(not isfinite(value) or value < 0 for value in thresholds):
        raise ValueError("Thresholds must be finite and nonnegative")
    if any(a >= b for a, b in zip(thresholds, thresholds[1:])):
        raise ValueError("Thresholds must be strictly increasing")
    return 1 + sum(value < wavelength for value in thresholds)


class CurrentToVoltageConverter(Instrument):
    """Define the interface for converting DUT current to lock-in input voltage.

    Implementations receive current from the device under test (DUT) and provide
    a voltage signal to the lock-in amplifier. They can use an active transimpedance
    amplifier, a passive shunt resistor, or an SMU-based arrangement. Concrete
    adapters expose supported controls and known fixed read-only conversion gain.
    Callers inspect metadata before using optional controls; unsupported properties
    are absent. Passive implementations must document loading and the frequency
    range over which their stated conversion gain applies.

    Subclasses implement the inherited initialization contract and their supported
    properties. Assigning bias must wait for the voltage change to complete.
    Setting bias_enabled to false opens the DUT circuit without changing the
    configured bias value; setting bias to zero is a separate operation. There
    is no separate attribute for powering converter electronics on or off.

    The supplied cleanup() attempts zero bias followed by opening the circuit,
    skipping absent or read-only controls and continuing if an operation fails.

    Attributes
    ----------
    gain : float
        Effective current-to-voltage conversion gain in volts per ampere, when known.
        For an ideal unloaded shunt, its numerical value equals resistance in ohms.
    coupling : Coupling
        AC or DC coupling selection, when supported.
    bias : float
        Requested DUT bias in volts, when supported.
    bias_enabled : bool
        Whether the configured bias is applied rather than open circuit, when
        this control is supported.
    remote_sense : bool
        Whether bias regulation uses voltage sensed at the DUT, when supported.
    """

    gain: float
    coupling: Coupling
    bias: float
    remote_sense: bool
    bias_enabled: bool

    def cleanup(self) -> None:
        """Set writable bias to zero, then open the circuit where supported."""
        self._cleanup_values({"bias": 0.0, "bias_enabled": False})


class Chopper(Instrument):
    """Define the interface for a chopper that periodically interrupts the light.

    The chopper modulates illumination so a lock-in can measure the corresponding
    signal component. Concrete adapters translate supported frequency and enable
    properties into driver operations and implement the initialization contract.
    Chopper configuration does not configure the lock-in reference source or
    establish the physical reference wiring; those remain independent.

    Cleanup preserves motor state so illumination remains available for manual
    alignment between measurements. Stop the chopper explicitly with enabled=False.

    Attributes
    ----------
    frequency : float
        Optical modulation frequency in hertz, when supported.
    enabled : bool
        Whether the chopper is operating, when supported.
    """

    frequency: float
    enabled: bool

    def validate_frequency(
        self, frequency: object, settings: Mapping[str, object] | None = None
    ) -> float:
        """Check a frequency against the limits that apply after setup settings.

        Experiments call this before enabling outputs, while setup settings such
        as a blade have not yet been written. The default implementation assumes
        settings do not change frequency limits and checks the published frequency
        metadata. Adapters whose limits depend on a setting override it. Nothing
        is written; a read-only frequency is read for comparison.

        Parameters
        ----------
        frequency : object
            Requested modulation frequency in hertz.
        settings : mapping or None, optional
            Setup settings that will be written before frequency, by property name.
            Default None means the current settings remain in force.

        Returns
        -------
        float
            The validated frequency in hertz.

        Raises
        ------
        ValueError
            If frequency is unsupported, outside the applicable limits, or differs
            from a fixed read-only frequency.
        TypeError
            If frequency is not a real number.
        """
        info = self.attributes.get("frequency")
        if info is None:
            raise ValueError(f"{self.name} does not expose frequency")
        info.validate(frequency)
        if not info.writable and self.frequency != frequency:
            raise ValueError(
                f"{self.name}.frequency is fixed and differs from {frequency}"
            )
        return float(cast(float, frequency))

    def cleanup(self) -> None:
        """Preserve chopper motion for alignment; stopping is an explicit action."""


class LEDDriver(Instrument):
    """Define the interface for one independently controlled LED driver output.

    Each adapter represents a single logical output, such as a named bias light,
    rather than an entire multichannel power supply. Several output adapters can
    borrow the same controller Resource, or use different controllers, without
    changing how the experiment iterates over its selected LEDs.

    Concrete adapters implement initialization and their supported properties,
    delegating operations to the appropriate physical channel. Disabling an
    output must wait for completion and must not reset sibling channels. The
    session owns the shared connection; output adapters never disconnect it.
    The supplied cleanup() disables this output when enabled is writable.

    Attributes
    ----------
    current : float
        Requested LED drive current in amperes, when supported.
    voltage_limit : float
        Configured voltage limit in volts, when supported.
    enabled : bool
        Whether this output is enabled, when supported.
    """

    current: float
    voltage_limit: float
    enabled: bool

    def cleanup(self) -> None:
        """Disable this output when its optional enabled attribute is available."""
        self._cleanup_values({"enabled": False})


class DeviceSelector(Instrument):
    """Define the interface for switching the measurement path to a DUT.

    A device selector routes the connected instruments to a selected device under
    test (DUT). A sample is the physical specimen being measured. Callers supply
    an uppercase slot key identifying where that specimen is mounted and a
    one-based device number within that slot. Adapters map the logical selection
    to a physical route and wait for their documented completion condition.
    They implement the selection property, initialization, and any device-specific
    interlocks. Completion may be command acknowledgement rather than contact
    readback; concrete adapters document which state they report.

    The adapter manages its own switching hardware. The experiment coordinates
    other instruments, such as removing DUT bias and disabling LEDs before
    switching; assigning selection does not perform those cross-instrument steps.

    Attributes
    ----------
    selection : tuple of str and int
        Uppercase mounted slot key and one-based relative device number.
        Assignment blocks until the adapter's documented completion condition
        is met, which may be acknowledgement rather than physical contact
        readback.
    """

    @instrument_attribute(tuple)
    @abstractmethod
    def selection(self) -> tuple[str, int]:
        """Return the selected logical slot key and one-based device.

        Returns
        -------
        tuple of str and int
            Current logical slot and device number.
        """
        ...

    def validate_selection(self, value: object) -> tuple[str, int]:
        """Validate logical selection shape without performing I/O.

        Parameters
        ----------
        value : object
            Requested tuple containing an uppercase slot key and positive device
            number.

        Returns
        -------
        tuple of str and int
            Validated slot key and device number.

        Raises
        ------
        TypeError
            If value has the wrong shape or a field has the wrong type.
        ValueError
            If slot is not A..Z or device is less than one.
        """
        if not isinstance(value, tuple) or len(value) != 2:
            raise TypeError("selection must be a (slot, device_number) tuple")
        slot, device_number = value
        if not isinstance(slot, str):
            raise TypeError("selection slot must be an uppercase letter")
        if len(slot) != 1 or not "A" <= slot <= "Z":
            raise ValueError("selection slot must be an uppercase letter A..Z")
        if isinstance(device_number, bool) or not isinstance(device_number, int):
            raise TypeError("selection device_number must be an integer")
        if device_number < 1:
            raise ValueError("selection device_number must be at least 1")
        return slot, device_number
