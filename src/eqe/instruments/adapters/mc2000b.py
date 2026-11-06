"""Adapter for a Thorlabs MC2000B optical chopper."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from numbers import Real
from typing import Any

from ..attributes import instrument_attribute
from ..config import Mode
from ..roles import Chopper
from .common import DriverResource


class MC2000BChopper(Chopper):
    """Expose an MC2000B as an optical chopper through a shared resource.

    The driver's frequency is the internal reference frequency, so
    optical_frequency_ratio explicitly maps it to optical modulation
    frequency for the configured blade and reference output path. The ratio
    depends on the installed blade and optical interruption pattern; callers
    must supply a verified value and matching expected blade/reference/output
    settings. No mode, blade, or output setting is changed automatically.

    Parameters
    ----------
    name : str
        Logical instrument name.
    resource : DriverResource
        Shared resource holding the connected MC2000B driver.
    optical_frequency_ratio : float
        Optical modulation frequency divided by the driver's internal frequency.
        Must be finite and positive, and verified for the selected optical path.
    expected_blade : int, optional
        Required blade index, from 0 through 14; default is 6 (MC1F10HP).
    expected_reference : int, optional
        Required internal reference mode, 0 or 1; default is 0 (INT-OUTER).
    expected_reference_output : int, optional
        Required reference output mode, from 0 through 4; default is 2 (INNER).
    mode : Mode, optional
        Implementation mode, normally hardware.
    """

    def __init__(
        self,
        name: str,
        resource: DriverResource,
        *,
        optical_frequency_ratio: float,
        expected_blade: int = 6,
        expected_reference: int = 0,
        expected_reference_output: int = 2,
        mode: Mode = Mode.HARDWARE,
    ) -> None:
        """Store installation mapping and borrowed resource without I/O."""
        if isinstance(optical_frequency_ratio, bool) or not isinstance(
            optical_frequency_ratio, Real
        ):
            raise TypeError("optical_frequency_ratio must be a real number")
        if not isfinite(optical_frequency_ratio) or optical_frequency_ratio <= 0:
            raise ValueError("optical_frequency_ratio must be finite and positive")
        if not isinstance(mode, Mode):
            raise TypeError("mode must be a Mode")
        expected = {
            "expected_blade": (expected_blade, 0, 14),
            "expected_reference": (expected_reference, 0, 1),
            "expected_reference_output": (expected_reference_output, 0, 4),
        }
        for field, (value, minimum, maximum) in expected.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an integer")
            if not minimum <= value <= maximum:
                raise ValueError(
                    f"{field} must be in the range {minimum} through {maximum}"
                )
        self._resource = resource
        self._optical_frequency_ratio = float(optical_frequency_ratio)
        self._expected_blade = expected_blade
        self._expected_reference = expected_reference
        self._expected_reference_output = expected_reference_output
        super().__init__(name, mode)

    def _driver(self) -> Any:
        """Return the connected driver or reject disconnected access.

        Returns
        -------
        object
            Connected MC2000B driver borrowed from the resource.

        Raises
        ------
        RuntimeError
            If the shared resource is disconnected.
        """
        if not getattr(self._resource, "connected", False):
            raise RuntimeError("MC2000B resource is not connected")
        return self._resource.driver

    def _validate_frequency_mode(self, driver: Any) -> None:
        """Require configured installation settings without changing them.

        Parameters
        ----------
        driver : object
            Connected MC2000B driver to inspect.

        Raises
        ------
        RuntimeError
            If blade, reference mode, or output mode differs from installation
            configuration.
        """
        if (
            driver.blade != self._expected_blade
            or driver.reference != self._expected_reference
            or driver.reference_output != self._expected_reference_output
        ):
            raise RuntimeError(
                "MC2000B settings do not match expected blade/reference/output "
                f"({self._expected_blade}, {self._expected_reference}, "
                f"{self._expected_reference_output})"
            )

    def initialize(self) -> None:
        """Verify connection and the supported frequency mode without writes."""
        driver = self._driver()
        self._validate_frequency_mode(driver)

    @instrument_attribute(float, unit="Hz", minimum=0, optional=True)
    def frequency(self) -> float:
        """Read optical modulation frequency using the configured ratio.

        Returns
        -------
        float
            Optical modulation frequency in hertz.
        """
        driver = self._driver()
        self._validate_frequency_mode(driver)
        return float(driver.frequency) * self._optical_frequency_ratio

    @frequency.setter
    def frequency(self, value: float) -> None:
        """Set the corresponding internal reference frequency explicitly.

        Parameters
        ----------
        value : float
            Requested optical modulation frequency in hertz.
        """
        driver = self._driver()
        self._validate_frequency_mode(driver)
        if value <= 0:
            raise ValueError("Optical modulation frequency must be positive")
        driver.frequency = float(value) / self._optical_frequency_ratio

    @instrument_attribute(bool, optional=True)
    def enabled(self) -> bool:
        """Read whether the chopper motor is enabled.

        Returns
        -------
        bool
            Whether the native driver reports the motor enabled.
        """
        return bool(self._driver().enable)

    @enabled.setter
    def enabled(self, value: bool) -> None:
        """Enable or stop the chopper motor explicitly.

        Parameters
        ----------
        value : bool
            Whether to run the chopper motor.
        """
        self._driver().enable = value

    def cleanup(self) -> None:
        """Stop the motor when connected, without disconnecting its resource."""
        if getattr(self._resource, "connected", False):
            super().cleanup()


def _create_driver() -> Any:
    """Import the installed MC2000B driver and construct it without connecting.

    Returns
    -------
    object
        Disconnected native driver; its resource owns the connection lifecycle.
    """
    from thorlabs_mc2000b import MC2000B  # ty: ignore[unresolved-import]

    return MC2000B()


class MC2000BResource(DriverResource):
    """Own the native MC2000B driver connection used by this module's adapter.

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
            reset_method=None,
            completion_method=None,
        )
