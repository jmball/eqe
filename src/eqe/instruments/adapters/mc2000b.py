"""Adapter for a Thorlabs MC2000B optical chopper."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from ..attributes import instrument_attribute
from ..config import Mode
from ..roles import Chopper
from .common import DriverResource

if TYPE_CHECKING:
    from thorlabs_mc2000b import (
        MC2000B,
        Blade,
        VirtualMC2000B,
    )


class MC2000BChopper(Chopper):
    """Expose an MC2000B chopper and its native settings through a shared resource.

    Constructors only retain the supplied resource. Optional native driver
    imports occur when a setting is accessed or a resource is constructed.

    Parameters
    ----------
    name : str
        Logical instrument name.
    resource : DriverResource
        Shared resource holding a hardware or virtual MC2000B driver.
    mode : Mode, optional
        Implementation mode, normally hardware.
    """

    def __init__(
        self,
        name: str,
        resource: DriverResource[MC2000B | VirtualMC2000B],
        *,
        mode: Mode = Mode.HARDWARE,
    ) -> None:
        """Store the borrowed resource without importing a driver or doing I/O."""
        if not isinstance(mode, Mode):
            raise TypeError("mode must be a Mode")
        super().__init__(name, mode, resource=resource)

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

    def _update_frequency_range(self, blade: Blade) -> None:
        """Refresh frequency metadata from the selected native blade.

        Parameters
        ----------
        blade : Blade
            Native blade whose documented range is expressed in internal Hz.
        """
        limits = blade.frequency_range
        self.update_attribute(
            "frequency",
            minimum=0 if limits is None else limits[0],
            maximum=None if limits is None else limits[1],
        )

    def initialize(self) -> None:
        """Refresh blade-dependent metadata after the resource connects."""
        driver = self._driver()
        self._update_frequency_range(driver.blade)
        settings = _settings()
        self.update_attribute(
            "blade", choices=tuple(blade.name for blade in settings.Blade)
        )
        self.update_attribute(
            "reference_input_mode",
            choices=tuple(mode.value for mode in settings.ReferenceInputMode),
        )
        self.update_attribute(
            "reference_output_mode",
            choices=tuple(mode.value for mode in settings.ReferenceOutputMode),
        )

    @instrument_attribute(str, optional=True)
    def blade(self) -> str:
        """Read the selected blade's public enum name.

        Returns
        -------
        str
            Native blade name, such as MC1F10HP.
        """
        return self._driver().blade.name

    @blade.setter
    def blade(self, value: str) -> None:
        """Select a blade by its native enum name.

        Parameters
        ----------
        value : str
            Public native Blade enum member name.
        """
        settings = _settings()
        member = _enum_member(settings.Blade, value, "blade")
        driver = self._driver()
        driver.blade = member
        self._update_frequency_range(member)

    @instrument_attribute(str, optional=True)
    def reference_input_mode(self) -> str:
        """Read the semantic reference input mode's native enum value.

        Returns
        -------
        str
            Semantic reference input name, such as internal_outer.
        """
        return self._driver().reference_input_mode.value

    @reference_input_mode.setter
    def reference_input_mode(self, value: str) -> None:
        """Set the semantic reference input mode explicitly.

        Parameters
        ----------
        value : str
            Native ReferenceInputMode enum value. The driver validates whether
            that mode is available for the selected blade.
        """
        settings = _settings()
        self._driver().reference_input_mode = _enum_member(
            settings.ReferenceInputMode, value, "reference_input_mode"
        )

    @instrument_attribute(str, optional=True)
    def reference_output_mode(self) -> str:
        """Read the semantic reference output mode's native enum value.

        Returns
        -------
        str
            Semantic reference output name, such as inner.
        """
        return self._driver().reference_output_mode.value

    @reference_output_mode.setter
    def reference_output_mode(self, value: str) -> None:
        """Set the semantic reference output mode explicitly.

        Parameters
        ----------
        value : str
            Native ReferenceOutputMode enum value. The driver validates whether
            that mode is available for the selected blade.
        """
        settings = _settings()
        self._driver().reference_output_mode = _enum_member(
            settings.ReferenceOutputMode, value, "reference_output_mode"
        )

    @instrument_attribute(float, unit="Hz", minimum=0, optional=True)
    def frequency(self) -> float:
        """Read the MC2000B internal reference frequency in hertz.

        Returns
        -------
        float
            Internal reference frequency in hertz.
        """
        return float(self._driver().frequency)

    @frequency.setter
    def frequency(self, value: float) -> None:
        """Set the internal reference frequency in hertz.

        Parameters
        ----------
        value : float
            Requested internal reference frequency. The native driver validates
            integer hertz and the selected blade's supported frequency range.
        """
        self._driver().frequency = value

    def validate_frequency(
        self, frequency: object, settings: Mapping[str, object] | None = None
    ) -> float:
        """Check a frequency with the native rules of the blade that will be used.

        The native Blade.validate_frequency supplies the whole-hertz rule and the
        blade's documented range, so this adapter does not repeat them. The blade
        is the one named in settings, or else the currently selected blade, which
        is read from the controller. Nothing is written.

        Parameters
        ----------
        frequency : object
            Requested internal reference frequency in hertz.
        settings : mapping or None, optional
            Setup settings that will be written before frequency. Only blade,
            given as a native Blade member name, affects the check.

        Returns
        -------
        float
            The validated frequency in hertz.

        Raises
        ------
        ValueError
            If frequency is negative or non-finite, the blade name is unknown, or
            the native check rejects it (fractional hertz or outside the range).
            A blade without a documented range applies no range check.
        TypeError
            If frequency is not a real number or blade is not a string.
        """
        # Apply this attribute's type contract and declared minimum, but not the
        # current blade's published range, which may not be the blade used.
        replace(self.attributes["frequency"], minimum=0, maximum=None).validate(
            frequency
        )
        blade_name = None if settings is None else settings.get("blade")
        blade = (
            self._driver().blade
            if blade_name is None
            else _enum_member(_settings().Blade, blade_name, "blade")
        )
        return float(blade.validate_frequency(cast(float, frequency)))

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
    """Load public native setting enums on demand, without connecting hardware.

    Returns
    -------
    object
        Namespace containing Blade and the semantic reference mode enums.
    """
    import thorlabs_mc2000b

    return thorlabs_mc2000b


def _enum_member(enum_type: Any, name: object, field: str) -> Any:
    """Resolve a string using a native enum's name or semantic value.

    Parameters
    ----------
    enum_type : type
        Public native blade or reference mode enum.
    name : object
        Blade member name or semantic reference mode value; non-strings raise
        TypeError.
    field : str
        Property name used to qualify errors.

    Returns
    -------
    Enum
        Matching native enum member.
    """
    if not isinstance(name, str):
        raise TypeError(f"{field} must be a string")
    try:
        return enum_type[name] if not issubclass(enum_type, str) else enum_type(name)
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
    ) -> None:
        """Store native driver factory and connection settings without I/O."""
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
