"""EQE monochromator adapter for the Acton SP-2150 driver."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING, Any, cast

from ..attributes import instrument_attribute
from ..config import Mode
from ..roles import Monochromator, wavelength_position
from .common import DriverResource

if TYPE_CHECKING:
    from sp2150 import sp2150
    from virtual_sp2150 import sp2150 as VirtualSP2150


def _validated_thresholds(
    name: str, thresholds: tuple[float, ...]
) -> tuple[float, ...]:
    """Validate and normalize one-based optical position boundaries.

    Parameters
    ----------
    name : str
        Boundary set name used in validation errors.
    thresholds : tuple of float
        Finite, nonnegative, strictly increasing boundaries in nm.

    Returns
    -------
    tuple of float
        Normalized immutable thresholds.
    """
    if not isinstance(thresholds, tuple):
        raise TypeError(f"{name} must be a tuple")
    normalized: list[float] = []
    for value in thresholds:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} values must be real numbers")
        boundary = float(value)
        if not isfinite(boundary) or boundary < 0:
            raise ValueError(f"{name} values must be finite and nonnegative")
        normalized.append(boundary)
    result = tuple(normalized)
    if any(left >= right for left, right in zip(result, result[1:])):
        raise ValueError(f"{name} must be strictly increasing")
    return result


class SP2150Monochromator(Monochromator):
    """Control SP-2150 wavelength, grating, and filter through a shared resource.

    Parameters
    ----------
    name : str
        Logical instrument name.
    resource : DriverResource
        Borrowed connected-resource wrapper containing an SP-2150 driver.
    mode : Mode, optional
        Hardware or virtual implementation mode. Defaults to hardware.
    grating_thresholds : tuple of float, optional
        Strictly increasing wavelength boundaries in nm; equality selects the
        lower grating position. Defaults to no boundaries.
    filter_thresholds : tuple of float, optional
        Strictly increasing wavelength boundaries in nm; equality selects the
        lower filter position. Defaults to no boundaries.
    alignment_wavelength : float, optional
        Wavelength in nm used after scans and for manual alignment. Default 550.

    Notes
    -----
    The SP-2150 driver blocks on its native command response. This adapter does
    not disconnect its borrowed resource or perform additional motion polling.
    """

    def __init__(
        self,
        name: str,
        resource: DriverResource[sp2150 | VirtualSP2150],
        *,
        mode: Mode = Mode.HARDWARE,
        grating_thresholds: tuple[float, ...] = (),
        filter_thresholds: tuple[float, ...] = (),
        alignment_wavelength: float = 550.0,
    ) -> None:
        """Validate installation boundaries without connecting or writing.

        Parameters
        ----------
        name : str
            Logical instrument name.
        resource : DriverResource
            Borrowed resource that owns the driver lifecycle.
        mode : Mode, optional
            Adapter implementation mode.
        grating_thresholds : tuple of float, optional
            Wavelength boundaries in nm for selecting grating positions.
        filter_thresholds : tuple of float, optional
            Wavelength boundaries in nm for selecting filter positions.
        alignment_wavelength : float, optional
            Alignment wavelength in nm.
        """
        self._grating_thresholds = _validated_thresholds(
            "grating_thresholds", grating_thresholds
        )
        self._filter_thresholds = _validated_thresholds(
            "filter_thresholds", filter_thresholds
        )
        super().__init__(
            name, mode, resource=resource, alignment_wavelength=alignment_wavelength
        )

    @property
    def resource(self) -> DriverResource[sp2150 | VirtualSP2150]:
        """Return the typed shared SP-2150 resource.

        Returns
        -------
        DriverResource
            Shared resource containing the native monochromator driver.
        """
        resource = super().resource
        return cast(DriverResource["sp2150 | VirtualSP2150"], resource)

    def _driver(self) -> sp2150 | VirtualSP2150:
        """Return the connected borrowed driver.

        Returns
        -------
        object
            Connected SP-2150 driver.

        Raises
        ------
        RuntimeError
            If the owning resource is disconnected.
        """
        if not self.resource.connected:
            raise RuntimeError("SP-2150 resource is not connected")
        return self.resource.driver

    def initialize(self) -> None:
        """Confirm the shared resource is connected without changing settings.

        Raises
        ------
        RuntimeError
            If the owning resource is disconnected.
        """
        self._driver()

    @instrument_attribute(float, unit="nm", minimum=0.0)
    def wavelength(self) -> float:
        """Read the current wavelength in nm.

        Returns
        -------
        float
            Current wavelength in nm.
        """
        return float(self._driver().wavelength)

    @wavelength.setter
    def wavelength(self, value: float) -> None:
        """Select optical positions and move to a wavelength in nm.

        Parameters
        ----------
        value : float
            Finite, nonnegative target wavelength in nm.
        """
        wavelength = float(value)
        grating = wavelength_position(wavelength, self._grating_thresholds)
        filter_position = wavelength_position(wavelength, self._filter_thresholds)
        driver = self._driver()
        driver.grating = grating
        driver.filter = filter_position
        driver.wavelength = wavelength

    @instrument_attribute(int, minimum=1)
    def grating(self) -> int:
        """Read the selected one-based grating position.

        Returns
        -------
        int
            Selected grating position.
        """
        return int(self._driver().grating)

    @grating.setter
    def grating(self, position: int) -> None:
        """Select a one-based grating position.

        Parameters
        ----------
        position : int
            Grating position supported by the installed turret.
        """
        self._driver().grating = position

    @instrument_attribute(int, minimum=1)
    def filter(self) -> int:
        """Read the selected one-based filter position.

        Returns
        -------
        int
            Selected filter position.
        """
        return int(self._driver().filter)

    @filter.setter
    def filter(self, position: int) -> None:
        """Select a one-based filter position.

        Parameters
        ----------
        position : int
            Filter position supported by the installed wheel.
        """
        self._driver().filter = position


__all__ = ["SP2150Monochromator", "SP2150Resource", "VirtualSP2150Resource"]


def _create_driver() -> sp2150:
    """Import the installed SP-2150 driver and construct it without connecting.

    Returns
    -------
    object
        Disconnected native driver; its resource owns the connection lifecycle.
    """
    from sp2150 import sp2150

    return sp2150()


class SP2150Resource(DriverResource["sp2150"]):
    """Own the native SP-2150 driver connection used by this module's adapter.

    Parameters
    ----------
    resource_name : str
        VISA resource address or alias.
    connect_options : mapping, optional
        Native connection keyword arguments; no settings are applied here.
    """

    driver_id = "acton_sp2150"

    def __init__(
        self, resource_name: str, *, connect_options: Mapping[str, Any] | None = None
    ):
        super().__init__(
            resource_name,
            driver_factory=_create_driver,
            connect_options=connect_options,
        )


def _create_virtual_driver() -> VirtualSP2150:
    """Import the existing virtual SP-2150 driver without opening hardware.

    Returns
    -------
    object
        Disconnected virtual driver from the same installed driver distribution.
    """
    from virtual_sp2150 import sp2150

    return sp2150()


class VirtualSP2150Resource(DriverResource["VirtualSP2150"]):
    """Own an existing virtual SP-2150 driver without coupling it to other devices.

    Parameters
    ----------
    resource_name : str
        Resource name passed to the virtual driver's connection interface.
    connect_options : mapping, optional
        Keyword arguments accepted by that virtual driver.
    """

    driver_id = "virtual_sp2150"

    def __init__(
        self, resource_name: str, *, connect_options: Mapping[str, Any] | None = None
    ):
        super().__init__(
            resource_name,
            driver_factory=_create_virtual_driver,
            connect_options=connect_options,
        )
