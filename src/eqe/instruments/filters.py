"""Immutable RC low-pass configuration values and ideal response calculations."""

from dataclasses import dataclass, field
from math import expm1, hypot, isfinite, log, log10, pi, sqrt
from numbers import Real


def positive_number(value: float, name: str) -> float:
    """Validate a finite positive real number, excluding booleans.

    Parameters
    ----------
    value : float
        Number to validate.
    name : str
        Setting name used in error messages.

    Returns
    -------
    float
        Validated value.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


@dataclass(frozen=True)
class RCFilter:
    """Describe cascaded RC stages independently of an instrument connection.

    Read or assign a complete configuration through LockInAmplifier.low_pass_filter.
    Use dataclasses.replace() to create a changed value before assignment.
    Values are immutable and can be retained directly in acquisition records.
    The time_constant field metadata declares unit="s" for dataclass inspection.

    Parameters
    ----------
    time_constant : float
        Positive finite time constant of each stage, in seconds.
    order : int
        Positive number of identical cascaded stages. Orders 1 through 4
        correspond to 6 through 24 dB per octave. Hardware limits are validated
        by the adapter, not this generic configuration type.

    Raises
    ------
    TypeError
        If time_constant is not real or order is not an integer, or either is bool.
    ValueError
        If time_constant is nonfinite or either parameter is nonpositive.
    """

    time_constant: float = field(metadata={"unit": "s"})
    order: int

    def __post_init__(self) -> None:
        """Validate generic values during construction, including replace() calls."""
        positive_number(self.time_constant, "time_constant")
        if isinstance(self.order, bool) or not isinstance(self.order, int):
            raise TypeError("order must be an integer")
        if self.order < 1:
            raise ValueError("order must be positive")

    @property
    def bandwidth_3db(self) -> float:
        """Calculate the bandwidth of the complete RC cascade.

        Returns
        -------
        float
            Minus-three-decibel bandwidth in hertz.
        """
        return sqrt(expm1(log(2) / self.order)) / (2 * pi * self.time_constant)

    @property
    def equivalent_noise_bandwidth(self) -> float:
        """Calculate one-sided equivalent noise bandwidth of the RC cascade.

        Integrate the squared, DC-normalized response over positive frequencies.
        This predicts transmitted white-noise power, not an uncertainty estimate.
        Only the modeled RC stages are included; synchronous and other filters
        are excluded. Orders 1 through 4 give 1/(4T), 1/(8T), 3/(32T), and
        5/(64T), respectively, with per-stage time constant T in seconds.

        Returns
        -------
        float
            One-sided equivalent noise bandwidth in hertz.
        """
        factor = 1.0
        for stage in range(1, self.order):
            factor *= (2 * stage - 1) / (2 * stage)
        return factor / (4 * self.time_constant)

    def attenuation(self, frequency: float) -> float:
        """Calculate ideal RC attenuation; this is not an aliasing guarantee.

        Parameters
        ----------
        frequency : float
            Finite nonnegative frequency in hertz.

        Returns
        -------
        float
            Attenuation in decibels, positive for rejection and zero at DC.
        """
        if isinstance(frequency, bool) or not isinstance(frequency, Real):
            raise TypeError("frequency must be a real number")
        if not isfinite(frequency) or frequency < 0:
            raise ValueError("frequency must be finite and nonnegative")
        return (
            20 * self.order * log10(hypot(1, 2 * pi * frequency * self.time_constant))
        )
