"""RC low-pass configuration values and live instrument property access."""

from collections.abc import Callable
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


@dataclass(init=False, repr=False, eq=False)
class RCFilter:
    """Configure cascaded RC stages, optionally bound to an instrument.

    A standalone instance stores configuration locally. The low_pass_filter
    property of a LockIn returns a live instance: reading queries the adapter,
    and assigning a field writes a complete validated configuration through the
    adapter. Retaining this instance does not cache old hardware settings.
    snapshot() returns an independent, unbound configuration.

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

    _time_constant: float
    _order: int
    _read: Callable[[], "RCFilter"] | None = field(default=None, repr=False)
    _write: Callable[["RCFilter"], None] | None = field(default=None, repr=False)

    def __init__(self, time_constant: float, order: int):
        """Store validated per-stage time constant and stage count.

        Parameters
        ----------
        time_constant : float
            Per-stage time constant in seconds.
        order : int
            Positive integer stage count.
        """
        self._read = None
        self._write = None
        self.time_constant = time_constant
        self.order = order

    def __repr__(self) -> str:
        """Return a description using current values.

        Returns
        -------
        str
            Constructor-style description.
        """
        current = self.snapshot()
        return f"RCFilter(time_constant={current._time_constant!r}, order={current._order!r})"

    def __eq__(self, other: object) -> bool:
        """Compare current configuration values, excluding instrument ownership.

        Parameters
        ----------
        other : object
            Configuration to compare.

        Returns
        -------
        bool
            Whether both configurations have equal current values.
        """
        if not isinstance(other, RCFilter):
            return NotImplemented
        left, right = self.snapshot(), other.snapshot()
        return (left._time_constant, left._order) == (
            right._time_constant,
            right._order,
        )

    @property
    def time_constant(self) -> float:
        """Read the per-stage time constant.

        Returns
        -------
        float
            Time constant in seconds.
        """
        return self._read().time_constant if self._read else self._time_constant

    @time_constant.setter
    def time_constant(self, value: float) -> None:
        """Validate and apply a per-stage time constant.

        Parameters
        ----------
        value : float
            Positive finite time constant in seconds.
        """
        checked = positive_number(value, "time_constant")
        if self._write:
            self._write(RCFilter(checked, self.order))
        else:
            self._time_constant = checked

    @property
    def order(self) -> int:
        """Read the number of cascaded RC stages.

        Returns
        -------
        int
            Stage count; each stage contributes 6 dB per octave.
        """
        return self._read().order if self._read else self._order

    @order.setter
    def order(self, value: int) -> None:
        """Validate and apply a stage count.

        Parameters
        ----------
        value : int
            Positive integer stage count, excluding booleans.
        """
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("order must be an integer")
        if value < 1:
            raise ValueError("order must be positive")
        if self._write:
            self._write(RCFilter(self.time_constant, value))
        else:
            self._order = value

    def snapshot(self) -> "RCFilter":
        """Copy current values without retaining an instrument connection.

        Returns
        -------
        RCFilter
            Independent configuration suitable for assignment or saved metadata.
        """
        current = self._read() if self._read else self
        return RCFilter(current._time_constant, current._order)

    @classmethod
    def _bound(
        cls, read: Callable[[], "RCFilter"], write: Callable[["RCFilter"], None]
    ) -> "RCFilter":
        """Create live property access without querying or configuring hardware.

        Parameters
        ----------
        read : callable
            Adapter getter returning an unbound configuration snapshot.
        write : callable
            Adapter setter validating and applying a complete configuration.

        Returns
        -------
        RCFilter
            Live configuration delegating reads and writes to the adapter.
        """
        result = cls(1.0, 1)
        result._read, result._write = read, write
        return result

    @property
    def bandwidth_3db(self) -> float:
        """Calculate the bandwidth of the complete RC cascade.

        Returns
        -------
        float
            Minus-three-decibel bandwidth in hertz.
        """
        current = self.snapshot()
        return sqrt(expm1(log(2) / current.order)) / (2 * pi * current.time_constant)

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
        current = self.snapshot()
        return (
            20
            * current.order
            * log10(hypot(1, 2 * pi * frequency * current.time_constant))
        )
