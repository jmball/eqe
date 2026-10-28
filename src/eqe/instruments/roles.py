"""Role contracts. Concrete adapters declare their supported attributes.

Optional attributes must not be declared by an adapter that cannot provide them.
See docs/instruments.md for the attribute names, units, and command semantics.
"""

import time
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from numbers import Real
from types import MappingProxyType

from .attributes import instrument_attribute
from .base import Instrument


class Coupling(str, Enum):
    """Input coupling modes supported by a transimpedance amplifier."""

    AC = "ac"
    DC = "dc"


class InputMode(str, Enum):
    """Lock-in input connection modes."""

    SINGLE_ENDED = "single_ended"
    DIFFERENTIAL = "differential"


class ReferenceSource(str, Enum):
    """Lock-in reference signal sources."""

    INTERNAL = "internal"
    EXTERNAL = "external"


@dataclass(frozen=True)
class LockInReading:
    """A single lock-in reading and its auxiliary input values.

    Parameters
    ----------
    x, y, magnitude : float
        In-phase, quadrature, and magnitude signal values in volts.
    phase : float
        Signal phase in degrees.
    reference_frequency : float
        Reference frequency in hertz.
    auxiliary : Mapping[str, float], optional
        Auxiliary readings keyed by stable, adapter-defined channel names, not
        installation-specific labels or experiment roles. Each adapter must
        document the channel names and their units. The mapping is copied and
        exposed read-only.
    """

    x: float
    y: float
    magnitude: float
    phase: float
    reference_frequency: float
    auxiliary: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Copy auxiliary values into an immutable mapping."""
        object.__setattr__(self, "auxiliary", MappingProxyType(dict(self.auxiliary)))


class LockIn(Instrument):
    """Define the common interface for lock-in amplifier adapters used by EQE.

    A lock-in measures the amplitude and phase of an input signal relative to a
    reference signal. Concrete adapters translate this interface into commands
    for a hardware driver or an independent virtual implementation.

    Subclasses implement acquisition, automatic sensitivity selection, the time
    constant, and the recommended settling multiplier for the current filter
    configuration. They also implement the inherited initialization contract.
    Supported settings are exposed as instrument properties with metadata;
    callers inspect that metadata before using optional capabilities.
    Concrete adapters declare supported time constants and other setting limits,
    using discrete choices or bounds appropriate to their instrument.

    Callers configure settings, optionally call auto_range(), wait using
    wait_to_settle(), and call acquire() for one LockInReading. Acquisition uses
    the current settings without automatically changing sensitivity, waiting for
    settling, or averaging. The caller controls the sequence and repetition.

    Attributes
    ----------
    time_constant : float
        Low-pass filter time constant in seconds.
    recommended_settling_time_constants : float
        Recommended wait multiplier for the current filter configuration.
    sensitivity : float
        Input sensitivity in volts, when supported by the adapter.
    filter_slope : float
        Low-pass filter slope in dB per octave, when supported.
    input_mode : InputMode
        Single-ended or differential input selection, when supported.
    reference_source : ReferenceSource
        Internal or external reference selection, when supported.
    """

    # Annotations document optional role attributes without creating properties.
    # Check advertised metadata before using an optional capability.
    sensitivity: float
    filter_slope: float
    input_mode: InputMode
    reference_source: ReferenceSource

    @instrument_attribute(float, unit="s")
    @abstractmethod
    def time_constant(self) -> float:
        """Return the lock-in low-pass time constant.

        Returns
        -------
        float
            Time constant in seconds.
        """
        ...

    @property
    @abstractmethod
    def recommended_settling_time_constants(self) -> float:
        """Return recommended wait as a multiple of the current time constant.

        Returns
        -------
        float
            Nonnegative multiplier for time_constant.
        """

    @abstractmethod
    def acquire(self) -> LockInReading:
        """Acquire one reading without autoranging, settling, or averaging.

        Returns
        -------
        LockInReading
            Signal values and supported auxiliary inputs.
        """
        ...

    @abstractmethod
    def auto_range(self) -> None:
        """Select sensitivity; callers explicitly request settling afterward."""

    def wait_to_settle(self, time_constants: float | None = None) -> None:
        """Wait a full duration from invocation without checking signal stability.

        Parameters
        ----------
        time_constants : float, optional
            Nonnegative multiplier for time_constant. If omitted, use the
            instrument's recommended settling multiplier.

        Raises
        ------
        ValueError
            If the multiplier, time constant, or resulting delay is invalid.
        """
        multiplier = (
            self.recommended_settling_time_constants
            if time_constants is None
            else time_constants
        )
        time_constant = self.time_constant
        for name, value in (
            ("time_constants", multiplier),
            ("time_constant", time_constant),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{self.name}.{name} must be finite and nonnegative")
        delay = multiplier * time_constant
        if not isfinite(delay):
            raise ValueError(f"{self.name}: settling delay overflow")
        time.sleep(delay)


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
