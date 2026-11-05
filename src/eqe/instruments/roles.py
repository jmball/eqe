"""Role contracts. Concrete adapters declare their supported attributes.

Optional attributes must not be declared by an adapter that cannot provide them.
See docs/instruments.md for the attribute names, units, and command semantics.
"""

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import replace
from enum import Enum
from math import ceil, isfinite
from time import time

from .acquisition import LockInAcquisition
from .attributes import instrument_attribute
from .base import Instrument
from .filters import RCFilter, positive_number


class Coupling(str, Enum):
    """AC/DC input coupling modes for lock-in and transimpedance amplifiers."""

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


class LockIn(Instrument):
    """Coordinate X/Y sampling while adapters supply hardware operations.

    Callers explicitly configure low_pass_filter and other supported properties,
    optionally auto_range(), wait_to_settle(), then acquire(). A None duration
    selects one fresh filtered X/Y pair. Positive durations select regular
    instrument-timed samples, preserving the full record for offline analysis.
    Acquisition never automatically ranges, waits for settling, or changes filters.

    The common acquire() selects the highest supported rate fitting the adapter's
    capacity, and checks the returned count and timing. Streaming adapters expose
    sustainable, deliberately bounded rates and a maximum retained record size.
    Adapters must detect overflow, data loss, and incomplete acquisition rather
    than silently returning shortened or interpolated data.

    The low_pass_filter property returns a live RCFilter. Nested field writes
    delegate to the same validation and hardware setter as whole-value assignment.
    Adapter getters return unbound snapshots. Constructors perform no I/O.
    Hardware validation must happen before writes where possible; failed writes
    must not be represented as successful cached configuration updates.

    Other setup properties are optional instrument attributes. Unsupported
    declarations are absent on instances. Sensitivity, range, and reserve remain
    adapter-specific. Synchronous filtering is outside this interface for now.

    Attributes
    ----------
    low_pass_filter : RCFilter
        Live low-pass configuration; order counts stages and time_constant is
        the per-stage value in seconds. Only RC filters are currently modeled.
    sample_rates : tuple of float
        Supported regular acquisition rates in samples/s, including transfer limits.
    buffer_capacity : int
        Usable samples per X/Y channel in one acquisition, including memory limits.
    input_mode : InputMode
        Optional single-ended or differential input selection.
    input_coupling : Coupling
        Optional AC/DC voltage input coupling, separate from TIA coupling.
    input_grounding : InputGrounding
        Optional grounded or floating shield connection, as documented by adapter.
    reference_source : ReferenceSource
        Optional internal or external reference selection.
    harmonic : int
        Optional detection harmonic; one selects the fundamental.
    """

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

    @instrument_attribute(RCFilter)
    def low_pass_filter(self) -> RCFilter:
        """Return live access to the complete low-pass filter configuration.

        Returns
        -------
        RCFilter
            RC configuration whose nested field assignments update the adapter.
        """
        return RCFilter._bound(self._read_low_pass_filter, self._apply_low_pass_filter)

    @low_pass_filter.setter
    def low_pass_filter(self, value: RCFilter) -> None:
        """Validate and apply a complete configuration without retaining its owner.

        Parameters
        ----------
        value : RCFilter
            Standalone or live configuration; current values are copied.
        """
        self._apply_low_pass_filter(value)

    def _apply_low_pass_filter(self, value: RCFilter) -> None:
        """Use the same validation path for whole and nested property writes.

        Parameters
        ----------
        value : RCFilter
            Requested configuration, copied before validation and writes.
        """
        snapshot = value.snapshot()
        self._validate_low_pass_filter(snapshot)
        self._write_low_pass_filter(snapshot)

    def _validate_low_pass_filter(self, value: RCFilter) -> None:
        """Validate adapter-specific choices without I/O or changing settings.

        Override to reject unsupported per-stage time constants and orders. This
        hook is also used by validate_settings() before connecting resources.

        Parameters
        ----------
        value : RCFilter
            Generically validated configuration snapshot.
        """

    @abstractmethod
    def _read_low_pass_filter(self) -> RCFilter:
        """Read current effective filter configuration without returning a live view.

        Returns
        -------
        RCFilter
            Unbound configuration reflecting actual adapter settings.
        """
        ...

    @abstractmethod
    def _write_low_pass_filter(self, value: RCFilter) -> None:
        """Apply an already validated complete low-pass configuration.

        Parameters
        ----------
        value : RCFilter
            Unbound configuration. Report I/O failures and do not cache success
            when hardware writes failed. Do not change synchronous filtering.
        """
        ...

    def validate_settings(
        self, settings: Mapping[str, object], *, connected: bool = False
    ) -> dict[str, object]:
        """Normalize an RC configuration table and validate without hardware writes.

        Parameters
        ----------
        settings : mapping of str to object
            Instrument settings. low_pass_filter accepts RCFilter or a TOML-style
            table with type="rc", time_constant in seconds, and integer order.
        connected : bool, optional
            Whether all capabilities must already be resolved.

        Returns
        -------
        dict of str to object
            Validated settings, with the filter copied into an unbound RCFilter.
        """
        normalized = dict(settings)
        value = normalized.get("low_pass_filter")
        if isinstance(value, Mapping):
            if (
                set(value) != {"type", "time_constant", "order"}
                or value["type"] != "rc"
            ):
                raise ValueError(
                    "low_pass_filter requires type='rc', time_constant, and order"
                )
            value = RCFilter(value["time_constant"], value["order"])
            normalized["low_pass_filter"] = value
        checked = super().validate_settings(normalized, connected=connected)
        if isinstance(value, RCFilter):
            snapshot = value.snapshot()
            self._validate_low_pass_filter(snapshot)
            checked["low_pass_filter"] = snapshot
        return checked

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
    @abstractmethod
    def buffer_capacity(self) -> int:
        """Return usable record capacity per channel, not bytes across channels.

        Returns
        -------
        int
            Positive maximum number of X/Y sample pairs retained per acquisition.
        """
        ...

    def acquire(self, duration: float | None = None) -> LockInAcquisition:
        """Record one pair or a complete regular record, without settling or ranging.

        For timed records choose the highest supported rate fitting capacity.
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

        Returns
        -------
        LockInAcquisition
            Owned full samples, vector-average properties, actual timing, and
            filter snapshot. No uncertainty estimate is calculated.

        Raises
        ------
        TypeError
            If duration is not a real number or is a boolean.
        ValueError
            If duration is invalid or no supported rate fits capacity.
        RuntimeError
            If capabilities are invalid, or data count/rate/settings do not match.
            Adapters also raise for loss, overflow, overload, or incomplete records.
        """
        rate = None
        count = 1
        if duration is not None:
            duration = positive_number(duration, "duration")
            capacity = self.buffer_capacity
            rates = self.sample_rates
            if (
                isinstance(capacity, bool)
                or not isinstance(capacity, int)
                or capacity < 1
            ):
                raise RuntimeError("buffer_capacity must be a positive integer")
            try:
                rates = tuple(positive_number(value, "sample rate") for value in rates)
            except (TypeError, ValueError) as error:
                raise RuntimeError("Invalid supported sample rates") from error
            fitting = [value for value in rates if value <= capacity / duration]
            if not fitting:
                maximum = capacity / min(rates) if rates else 0.0
                raise ValueError(
                    f"No sample rate fits duration {duration:g} s in {capacity} pairs; "
                    f"maximum duration is {maximum:g} s"
                )
            rate = max(fitting)
            count = ceil(duration * rate)
            if count > capacity:
                raise ValueError("Rounded sample count exceeds buffer capacity")
        low_pass = self._read_low_pass_filter().snapshot()
        common_settings = {}
        for name in (
            "input_mode",
            "input_coupling",
            "input_grounding",
            "reference_source",
            "harmonic",
        ):
            if name in self.attributes:
                value = getattr(self, name)
                common_settings[name] = (
                    value.value if isinstance(value, Enum) else value
                )
        started_at = time()
        result = self._read_samples(count, rate)
        if len(result.x) != count or result.sample_rate != rate:
            raise RuntimeError(
                "Adapter returned an incomplete record or a different rate"
            )
        if self._read_low_pass_filter() != low_pass:
            raise RuntimeError("Low-pass configuration changed during acquisition")
        return replace(
            result,
            requested_duration=duration,
            low_pass_filter=low_pass,
            started_at=started_at,
            settings={**result.settings, **common_settings},
        )

    @abstractmethod
    def _read_samples(
        self, sample_count: int, sample_rate: float | None
    ) -> LockInAcquisition:
        """Collect fresh, instrument-timed samples and stop recording on all exits.

        Clear stale buffers before recording. Use one-shot storage or bounded
        streaming; allow no wraparound, data loss, interpolation, or stale samples.
        Configure X/Y traces without ratios, offsets, or expansion affecting their
        units. Detect overload and reference loss where the hardware supports it.
        Timing must come from hardware or actual regular rate, never Python sleeps
        between queries. Snapshot X/Y should be read simultaneously if supported.

        Parameters
        ----------
        sample_count : int
            Exact number of fresh pairs required, or one for a snapshot.
        sample_rate : float or None
            Supported rate in samples/s, or None for a single filtered reading.

        Returns
        -------
        LockInAcquisition
            Full X/Y record with relative times, actual rate, timestamp provenance,
            and any auxiliary readings, reference frequency, and native settings.
            The role adds requested duration and filter snapshot.
        """
        ...

    @abstractmethod
    def auto_range(self) -> None:
        """Select suitable acquisition ranges once and wait for adjustment to finish.

        Concrete adapters use native commands or a software algorithm to select
        settings appropriate to the total input, including interfering signals.
        They handle coupled controls such as sensitivity and reserve internally,
        using margins to avoid unnecessary range changes, and check for overload.
        Report failure if usable acquisition settings cannot be established.

        This command does not enable continuous ranging, change measurement
        units, acquire a returned reading, or perform the caller's final settling
        wait. Call wait_to_settle() explicitly before subsequent acquisition.
        Implementation-specific sampling for range selection is permitted.

        Raises
        ------
        RuntimeError
            If suitable acquisition settings cannot be established. Driver and
            communication errors propagate rather than being treated as success.
        """

    @abstractmethod
    def wait_to_settle(self, time_constants: float | None = None) -> None:
        """Wait a full duration from invocation without checking signal stability.

        Concrete adapters implement the delay and choose the instrument's
        recommended multiplier internally when none is supplied. Wait the full
        duration from invocation without changing settings or acquiring data.

        Parameters
        ----------
        time_constants : float or None, optional
            Nonnegative multiplier for the active filter's nominal time constant.
            None selects the instrument's recommendation for its current filter
            configuration.

        Raises
        ------
        ValueError
            If the multiplier, time constant, or resulting delay is invalid.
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

    This preserves the existing set_wavelength threshold convention. Concrete
    adapters supply validated installation thresholds and perform the movement.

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


class TIA(Instrument):
    """Define the interface for converting DUT current to lock-in input voltage.

    A transimpedance amplifier (TIA) receives current from the device under test
    (DUT) and supplies a voltage signal to the lock-in amplifier. Concrete adapters
    expose the controls their implementation supports, including fixed read-only
    values for passive amplifiers. Callers inspect metadata before using optional
    controls; this base does not create properties for unsupported capabilities.

    Subclasses implement the inherited initialization contract and their supported
    properties. Assigning bias must wait for the voltage change to complete.
    Setting bias_enabled to false opens the DUT circuit without changing the
    configured bias value; setting bias to zero is a separate operation. There
    is no attribute for powering the amplifier electronics on or off.

    The supplied cleanup() attempts zero bias followed by opening the circuit,
    skipping absent or read-only controls and continuing if an operation fails.

    Attributes
    ----------
    gain : float
        Current-to-voltage conversion gain in volts per ampere, when known.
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
        """Disable bias and set its value to zero where those attributes exist."""
        self._cleanup_values({"bias": 0.0, "bias_enabled": False})


class Chopper(Instrument):
    """Define the interface for a chopper that periodically interrupts the light.

    The chopper modulates illumination so a lock-in can measure the corresponding
    signal component. Concrete adapters translate supported frequency and enable
    properties into driver operations and implement the initialization contract.
    Chopper configuration does not configure the lock-in reference source or
    establish the physical reference wiring; those remain independent.

    The supplied cleanup() disables the chopper when enabled is writable.

    Attributes
    ----------
    frequency : float
        Optical modulation frequency in hertz, when supported.
    enabled : bool
        Whether the chopper is operating, when supported.
    """

    frequency: float
    enabled: bool

    def cleanup(self) -> None:
        """Disable the chopper when its optional enabled attribute is available."""
        self._cleanup_values({"enabled": False})


class LEDOutput(Instrument):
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


class Multiplexor(Instrument):
    """Define the interface for switching the measurement path between named DUTs.

    A multiplexor routes the connected instruments to a selected device under
    test (DUT). Concrete adapters translate a logical DUT name into configured
    channel or relay settings and wait until switching completes. They implement
    the selection property, initialization, and any device-specific interlocks.

    The adapter manages its own switching hardware. The experiment coordinates
    other instruments, such as removing DUT bias and disabling LEDs before
    switching; assigning selection does not perform those cross-instrument steps.

    Attributes
    ----------
    selection : str
        Logical name of the selected DUT connection; assignment blocks until
        switching completes.
    """

    @instrument_attribute(str)
    @abstractmethod
    def selection(self) -> str:
        """Return the selected DUT name; assignment blocks until selection completes.

        Returns
        -------
        str
            Current named DUT selection.
        """
        ...
