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
        Auxiliary values keyed by name. The mapping is copied and exposed read-only.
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
    """Acquisition never implicitly autoranges, settles, or averages."""

    # Annotations document optional role attributes without creating properties.
    # Check advertised metadata before using an optional capability.
    sensitivity: float
    filter_slope: float
    input_mode: InputMode
    reference_source: ReferenceSource

    @instrument_attribute(float, unit="s", minimum=0.0)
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
            Nonnegative multiplier for ``time_constant``.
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
            Nonnegative multiplier for ``time_constant``. If omitted, use the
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
    """Monochromator whose wavelength assignment selects optics and blocks.

    Optional ``grating`` and ``filter`` attributes are one-based positions.
    """

    grating: int
    filter: int

    @instrument_attribute(float, unit="nm", minimum=0.0)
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
    """Current-to-voltage conversion; gain, coupling, bias and sense are optional.

    bias_enabled=False opens the circuit without overwriting bias. There is no
    amplifier power attribute. Bias assignment must block until complete. Gain
    is in V/A and bias is in V.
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
    """Optical modulation with optional frequency (Hz) and enabled attributes."""

    frequency: float
    enabled: bool

    def cleanup(self) -> None:
        """Disable the chopper when its optional enabled attribute is available."""
        self._cleanup_values({"enabled": False})


class LEDOutput(Instrument):
    """One LED output, borrowing its controller resource without owning it.

    current (A), voltage_limit (V), and enabled are optional attributes.
    Disabling must block and must not reset sibling channels.
    """

    current: float
    voltage_limit: float
    enabled: bool

    def cleanup(self) -> None:
        """Disable this output when its optional enabled attribute is available."""
        self._cleanup_values({"enabled": False})


class Multiplexor(Instrument):
    """Named DUT selection; assignment blocks, without changing other instruments."""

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
