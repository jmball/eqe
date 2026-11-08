"""Named DUT routing through the standalone Snaith PCB TCP driver."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

from ..base import Resource
from ..config import Mode, validate_fields
from ..filters import positive_number
from ..roles import Multiplexor

if TYPE_CHECKING:
    from snaith_mux import SnaithMux
    from virtual_snaith_mux import SnaithMux as VirtualSnaithMux


def _pixel_masks() -> Mapping[int, int]:
    """Read the established pixel mapping from the installed native driver.

    Returns
    -------
    mapping of int to int
        Pixel numbers and relay masks, available without a hardware connection.
    """
    from snaith_mux import PIXEL_MASKS

    return PIXEL_MASKS


class SnaithMuxResource(Resource):
    """Own one native Snaith TCP connection without applying relay settings.

    Native communication failures close the connection. connected reflects that
    state rather than retaining an independent connection flag. The native reset
    sends a command and closes TCP without confirming completion, so this resource
    retains the unsupported Resource.reset() behavior. It never reconnects or
    resets automatically.

    Parameters
    ----------
    host : str
        Controller hostname or IP address, without a port or VISA syntax.
    port : int, optional
        TCP port from 1 through 65535; default 23.
    timeout : float, optional
        Positive communications timeout in seconds; default 5. Each native send
        and complete-response read receives a separate allowance.
    max_response_bytes : int, optional
        Maximum response length including the prompt, validated by the native
        constructor; default 2048. Construction performs no I/O.
    """

    driver_id = "snaith_mux"

    def __init__(
        self,
        host: str,
        *,
        port: int = 23,
        timeout: float = 5.0,
        max_response_bytes: int = 2048,
    ) -> None:
        if (
            not isinstance(host, str)
            or not host
            or any(character.isspace() or ord(character) < 32 for character in host)
        ):
            raise ValueError("host must be a nonempty hostname or IP address")
        if isinstance(port, bool) or not isinstance(port, int):
            raise TypeError("port must be an integer")
        if not 1 <= port <= 65535:
            raise ValueError("port must be in 1..65535")
        self._host = host
        self._port = port
        self._timeout = positive_number(timeout, "timeout")
        self._native = self._create_driver(max_response_bytes)

    def _create_driver(self, max_response_bytes: int) -> SnaithMux:
        """Construct the native driver without opening TCP.

        Parameters
        ----------
        max_response_bytes : int
            Native response-size limit.

        Returns
        -------
        SnaithMux
            Disconnected driver owned by this resource.
        """
        from snaith_mux import SnaithMux

        return SnaithMux(max_response_bytes=max_response_bytes)

    @property
    def native_driver(self) -> SnaithMux:
        """Return the owned native instance without requiring connection.

        Returns
        -------
        SnaithMux
            Borrowed driver; callers must not manage its connection directly.
        """
        return self._native

    @property
    def connected(self) -> bool:
        """Read native local connection state without probing the controller.

        Returns
        -------
        bool
            False also after the native driver closes on a communication failure.
        """
        return self._native.connected

    @property
    def driver(self) -> SnaithMux:
        """Return the connected native driver.

        Returns
        -------
        SnaithMux
            Driver borrowed by the adapter.

        Raises
        ------
        RuntimeError
            If no local connection exists.
        """
        if not self.connected:
            raise RuntimeError("Snaith mux resource is disconnected")
        return self._native

    def connect(self) -> None:
        """Open TCP and consume the welcome prompt without probing or switching."""
        self._native.connect(self._host, port=self._port, timeout=self._timeout)

    def disconnect(self) -> None:
        """Close TCP only; the native driver tolerates repeated calls."""
        self._native.disconnect()


class VirtualSnaithMuxResource(SnaithMuxResource):
    """Own the existing public virtual driver through the same resource interface.

    Parameters
    ----------
    host : str
        Host identifier accepted by the virtual connection validator.
    port : int, optional
        Valid TCP port; default 23. No socket is opened.
    timeout : float, optional
        Positive native timeout setting in seconds; default 5.
    max_response_bytes : int, optional
        Native response-size setting; default 2048.
    slots : sequence of str, optional
        Installed virtual slot letters, default ("A",). Native validation checks
        uniqueness and syntax. This is not a model of physical relay behavior.
    """

    driver_id = "virtual_snaith_mux"

    def __init__(
        self,
        host: str,
        *,
        port: int = 23,
        timeout: float = 5.0,
        max_response_bytes: int = 2048,
        slots: tuple[str, ...] | list[str] = ("A",),
    ) -> None:
        if not isinstance(slots, (tuple, list)):
            raise TypeError("slots must be a list or tuple of slot letters")
        self._slots = tuple(slots)
        super().__init__(
            host, port=port, timeout=timeout, max_response_bytes=max_response_bytes
        )

    def _create_driver(self, max_response_bytes: int) -> VirtualSnaithMux:
        """Construct the public virtual driver without network access.

        Parameters
        ----------
        max_response_bytes : int
            Native response-size limit.

        Returns
        -------
        VirtualSnaithMux
            Disconnected virtual driver configured with installation slots.
        """
        from virtual_snaith_mux import SnaithMux

        return SnaithMux(max_response_bytes=max_response_bytes, slots=self._slots)


class SnaithMuxMultiplexor(Multiplexor):
    """Select one named DUT using acknowledged Snaith slot/pixel commands.

    Each assignment acknowledges all-off before commanding the requested pixel.
    Returning means both commands were acknowledged; the driver provides no
    contact readback or proof of physical settling. The selection getter reports
    only a configured route matching the driver's last acknowledged command.
    Unknown, all-off, or unmapped state raises instead of returning a stale name.
    No presence probe is made because native presence probing can alter state.

    The experiment must set DUT bias to zero and disable illumination before
    switching or cleanup, including session exit. This adapter does not configure
    other instruments or close its resource.

    Parameters
    ----------
    name : str
        Logical instrument name.
    resource : SnaithMuxResource
        Borrowed physical or virtual controller resource.
    routes : mapping
        DUT names mapped to tables containing slot (uppercase A..Z) and pixel
        (a nonzero number from the driver's PIXEL_MASKS). Names and physical
        targets must be unique. Construction validates without I/O.
    mode : Mode, optional
        Hardware mode by default; the factory selects virtual mode explicitly.
    """

    def __init__(
        self,
        name: str,
        resource: SnaithMuxResource,
        *,
        routes: Mapping[str, Mapping[str, object]],
        mode: Mode = Mode.HARDWARE,
    ) -> None:
        if not isinstance(routes, Mapping) or not routes:
            raise ValueError("routes must be a nonempty mapping of DUT names")
        masks = _pixel_masks()
        self._targets: dict[str, tuple[str, int]] = {}
        self._names: dict[tuple[str, int], str] = {}
        for dut, route in routes.items():
            if not isinstance(dut, str) or not dut.strip():
                raise ValueError("route names must be nonempty strings")
            if not isinstance(route, Mapping):
                raise TypeError(f"routes.{dut} must be a table")
            validate_fields(route, {"slot": str, "pixel": int})
            slot = cast(str, route["slot"])
            pixel = cast(int, route["pixel"])
            if len(slot) != 1 or not "A" <= slot <= "Z":
                raise ValueError(f"routes.{dut}.slot must be uppercase A..Z")
            if pixel == 0 or pixel not in masks:
                raise ValueError(
                    f"routes.{dut}.pixel must be a supported nonzero pixel"
                )
            target = slot, masks[pixel]
            if target in self._names:
                raise ValueError(f"routes.{dut}: duplicate slot/pixel target")
            self._targets[dut] = slot, pixel
            self._names[target] = dut
        super().__init__(name, mode, resource=resource)
        self.update_attribute("selection", choices=tuple(self._targets))

    @property
    def resource(self) -> SnaithMuxResource:
        """Return the borrowed controller with its concrete connection interface.

        Returns
        -------
        SnaithMuxResource
            Resource owned by the session, not by this adapter.
        """
        return cast(SnaithMuxResource, super().resource)

    def initialize(self) -> None:
        """Require a connection without probing, resetting, or changing relays."""
        self.resource.driver

    @Multiplexor.selection.getter
    def selection(self) -> str:
        """Return the route matching the last acknowledged native selection.

        Returns
        -------
        str
            Commanded DUT name; this is not physical contact readback.

        Raises
        ------
        RuntimeError
            If disconnected, unknown, all-off, or not a configured target.
        """
        commanded = self.resource.driver.commanded_selection
        if commanded is None:
            raise RuntimeError("No configured DUT selection is known")
        slot, mask = commanded
        if slot is None or (slot, mask) not in self._names:
            raise RuntimeError("No configured DUT selection is known")
        return self._names[(slot, mask)]

    @selection.setter
    def selection(self, value: str) -> None:
        """Acknowledge all-off and then the named DUT selection.

        Parameters
        ----------
        value : str
            Configured DUT name. Unsupported names fail before any command.
        """
        driver = self.resource.driver
        slot, pixel = self._targets[value]
        driver.deselect_all()
        driver.select_pixel(slot, pixel)

    def cleanup(self) -> None:
        """Acknowledge all-off when connected, leaving TCP closure to the session."""
        if self.resource.connected:
            self.resource.driver.deselect_all()
