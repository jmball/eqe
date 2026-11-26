"""Adapter for a Thorlabs MC2000B optical chopper."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite, ulp
from numbers import Real
from typing import TYPE_CHECKING, Any, cast

from ..attributes import instrument_attribute
from ..config import Mode
from ..roles import Chopper
from .common import DriverResource

if TYPE_CHECKING:
    from thorlabs_mc2000b import MC2000B, VirtualMC2000B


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
        Shared resource holding a hardware or virtual MC2000B driver.
    optical_frequency_ratio : float
        Optical modulation frequency divided by the driver's internal frequency.
        Must be finite and positive, and verified for the selected optical path.
    expected_blade : str, optional
        Required blade name; default is MC1F10HP.
    expected_reference : str, optional
        Required internal reference mode name; default is internal_outer.
    expected_reference_output : str, optional
        Required reference output mode name; default is inner.
    mode : Mode, optional
        Implementation mode, normally hardware.
    """

    def __init__(
        self,
        name: str,
        resource: DriverResource[MC2000B | VirtualMC2000B],
        *,
        optical_frequency_ratio: float,
        expected_blade: str = "MC1F10HP",
        expected_reference: str = "internal_outer",
        expected_reference_output: str = "inner",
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
        settings = _settings()
        self._expected_blade = _enum_member(
            settings.Blade, expected_blade, "expected_blade"
        )
        self._expected_reference = _enum_member(
            settings.ReferenceInputMode, expected_reference, "expected_reference"
        )
        self._expected_reference_output = _enum_member(
            settings.ReferenceOutputMode,
            expected_reference_output,
            "expected_reference_output",
        )
        if self._expected_reference not in (
            settings.ReferenceInputMode.INTERNAL,
            settings.ReferenceInputMode.INTERNAL_OUTER,
            settings.ReferenceInputMode.INTERNAL_INNER,
        ):
            raise ValueError("expected_reference must be an internal reference mode")
        if self._expected_reference not in self._expected_blade.reference_input_modes:
            raise ValueError(
                f"{expected_reference!r} is not available for blade {expected_blade}"
            )
        if (
            self._expected_reference_output
            not in self._expected_blade.reference_output_modes
        ):
            raise ValueError(
                f"{expected_reference_output!r} is not available for blade "
                f"{expected_blade}"
            )
        self._optical_frequency_ratio = float(optical_frequency_ratio)
        super().__init__(name, mode, resource=resource)
        frequency_range = self._expected_blade.frequency_range
        if frequency_range is not None:
            self.update_attribute(
                "frequency",
                minimum=frequency_range[0] * self._optical_frequency_ratio,
                maximum=frequency_range[1] * self._optical_frequency_ratio,
            )

    @property
    def resource(self) -> DriverResource[MC2000B | VirtualMC2000B]:
        """Return the typed shared MC2000B resource.

        Returns
        -------
        DriverResource
            Shared resource containing the hardware or virtual chopper driver.
        """
        return cast(DriverResource["MC2000B | VirtualMC2000B"], super().resource)

    def _driver(self) -> MC2000B | VirtualMC2000B:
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
        if not self.resource.connected:
            raise RuntimeError("MC2000B resource is not connected")
        return self.resource.driver

    def _validate_frequency_mode(self, driver: MC2000B | VirtualMC2000B) -> None:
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
            or driver.reference_input_mode != self._expected_reference
            or driver.reference_output_mode != self._expected_reference_output
        ):
            raise RuntimeError(
                "MC2000B settings do not match expected blade/reference/output "
                f"({self._expected_blade.name}, {self._expected_reference.value}, "
                f"{self._expected_reference_output.value})"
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
            Requested optical modulation frequency in hertz. The mapped internal
            frequency must be accepted by the native driver. Conversion roundoff
            within two floating-point steps of an integer is normalized; other
            fractional values are left for the driver to reject.
        """
        driver = self._driver()
        self._validate_frequency_mode(driver)
        if value <= 0:
            raise ValueError("Optical modulation frequency must be positive")
        # The native setter validates integer Hz and blade-specific limits.
        # Keep optical units here and let native validation reject values that
        # cannot map to a supported internal frequency.
        internal_frequency = float(value) / self._optical_frequency_ratio
        if isfinite(internal_frequency):
            nearest = round(internal_frequency)
            if abs(internal_frequency - nearest) <= 2 * ulp(internal_frequency):
                internal_frequency = float(nearest)
        driver.frequency = internal_frequency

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
        """Preserve motor state for alignment without disconnecting the resource."""


def _create_driver() -> MC2000B:
    """Import the installed MC2000B driver and construct it without connecting.

    Returns
    -------
    object
        Disconnected native driver; its resource owns the connection lifecycle.
    """
    from thorlabs_mc2000b import MC2000B

    return MC2000B()


def _create_virtual_driver() -> VirtualMC2000B:
    """Import and construct the standalone virtual MC2000B driver.

    Returns
    -------
    object
        Disconnected virtual driver; its resource owns the connection lifecycle.
    """
    from thorlabs_mc2000b import VirtualMC2000B

    return VirtualMC2000B()


def _settings() -> Any:
    """Load public native setting enums without connecting to hardware.

    Returns
    -------
    object
        Namespace containing Blade and the semantic reference mode enums.
    """
    import thorlabs_mc2000b

    return thorlabs_mc2000b


def _enum_member(enum_type: Any, name: str, field: str) -> Any:
    """Resolve a configured enum value by its public semantic name.

    Parameters
    ----------
    enum_type : type
        Public native blade or reference-mode enum.
    name : str
        Blade member name or semantic reference-mode value from configuration.
    field : str
        Configuration field used to qualify errors.

    Returns
    -------
    Enum
        Validated member of the requested native enum.
    """
    if not isinstance(name, str):
        raise TypeError(f"{field} must be a string")
    try:
        return enum_type(name) if issubclass(enum_type, str) else enum_type[name]
    except (KeyError, ValueError) as error:
        raise ValueError(f"{field} has unknown value {name!r}") from error


class MC2000BResource(DriverResource["MC2000B"]):
    """Own the native MC2000B driver connection used by this module's adapter.

    Parameters
    ----------
    resource_name : str
        VISA resource address or alias.
    connect_options : mapping, optional
        Native connection keyword arguments; no settings are applied here.
    """

    driver_id = "thorlabs_mc2000b"

    def __init__(
        self, resource_name: str, *, connect_options: Mapping[str, Any] | None = None
    ):
        super().__init__(
            resource_name,
            driver_factory=_create_driver,
            connect_options=connect_options,
        )


class VirtualMC2000BResource(DriverResource["VirtualMC2000B"]):
    """Own a standalone virtual MC2000B driver with the native resource fields.

    Parameters
    ----------
    resource_name : str
        Resource name retained for compatibility with the native chopper role.
    connect_options : mapping, optional
        Connection keyword arguments; the virtual driver does not use them.
    """

    driver_id = "virtual_thorlabs_mc2000b"

    def __init__(
        self, resource_name: str, *, connect_options: Mapping[str, Any] | None = None
    ) -> None:
        """Store virtual driver factory and connection settings without I/O."""
        super().__init__(
            resource_name,
            driver_factory=_create_virtual_driver,
            connect_options=connect_options,
        )
