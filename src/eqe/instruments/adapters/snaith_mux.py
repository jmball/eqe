"""Named DUT routing through the standalone Snaith PCB TCP driver."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

from ..base import Resource
from ..config import Mode
from ..filters import positive_number
from ..roles import DeviceSelector

if TYPE_CHECKING:
    from snaith_mux import SnaithMux
    from virtual_snaith_mux import SnaithMux as VirtualSnaithMux


def _native_routes() -> tuple[tuple[str, ...], range]:
    """Read the controller's addressable slots and pixels from the native driver.

    Returns
    -------
    tuple
        Native slot letters (A..H) and pixel numbers, where pixel 0 deselects a
        slot. Available without a hardware connection.
    """
    from snaith_mux import PIXELS, SLOTS

    return tuple(SLOTS), PIXELS


class SnaithMuxResource(Resource):
    """Own one native Snaith TCP connection without applying relay settings.

    Native communication failures close the connection. connected reflects that
    state rather than retaining an independent connection flag. The firmware has
    no reset command, so this resource retains the unsupported Resource.reset()
    behavior. It never reconnects automatically.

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
        """End the session and close TCP without deselecting; repeats are safe."""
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
        Installed virtual slot letters A..H, default ("A",). Native validation
        checks uniqueness and syntax. Selecting a pixel in an absent slot fails as
        on the controller. This is not a model of physical relay behavior.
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


class SnaithMuxDeviceSelector(DeviceSelector):
    """Map mounted slot keys and device numbers to acknowledged Snaith routes.

    Each assignment acknowledges all-off before commanding its mapped pixel.
    Returning means both commands were acknowledged; the driver provides no
    contact readback or proof of physical settling. The selection getter reverse
    maps the driver's last acknowledged (slot, pixel) command. Unknown,
    all-off, or unmapped state raises instead of returning a stale value.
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
    mode : Mode, optional
        Hardware mode by default; the factory selects virtual mode explicitly.
    mapping : mapping
        Logical uppercase slot keys and one-based relative device numbers to
        physical mux slot/pixel pairs. A logical slot key names a location where
        a specimen is mounted; it is independent of the specimen's name. Device
        keys may be integers or decimal strings. Physical slots and pixels must
        be addressable by the native driver (slots A..H, pixels 1..8).
    """

    def __init__(
        self,
        name: str,
        resource: SnaithMuxResource,
        *,
        mode: Mode = Mode.HARDWARE,
        mapping: Mapping[object, object],
    ) -> None:
        self._mapping = self._validate_mapping(mapping)
        self._reverse_mapping = {
            target: (slot_key, device_number)
            for slot_key, devices in self._mapping.items()
            for device_number, target in devices.items()
        }
        super().__init__(name, mode, resource=resource)

    @staticmethod
    def _device_number(value: object, field: str) -> int:
        """Normalize a positive device number from Python or TOML.

        Parameters
        ----------
        value : object
            Positive integer or its decimal string representation.
        field : str
            Field name used in validation errors.

        Returns
        -------
        int
            Normalized positive number.

        Raises
        ------
        TypeError
            If the value is not an integer or decimal string, or is a boolean.
        ValueError
            If the value is less than one.
        """
        if isinstance(value, bool):
            raise TypeError(f"{field} must be a positive integer")
        if isinstance(value, int):
            index = value
        elif isinstance(value, str) and value.isdecimal():
            index = int(value)
        else:
            raise TypeError(f"{field} must be a positive integer")
        if index < 1:
            raise ValueError(f"{field} must be at least 1")
        return index

    @classmethod
    def _validate_mapping(
        cls, mapping: Mapping[object, object]
    ) -> Mapping[str, Mapping[int, tuple[str, int]]]:
        """Copy and validate logical routes without performing hardware I/O.

        Parameters
        ----------
        mapping : mapping
            Nested mounted-slot/device-number mapping to physical mux
            slot/pixel pairs.

        Returns
        -------
        mapping
            Immutable normalized mapping.

        Raises
        ------
        TypeError
            If indexes, nested mappings, or route pairs have invalid types.
        ValueError
            If indexes or physical targets conflict or are unsupported.
        """
        native_slots, native_pixels = _native_routes()
        source: Mapping[object, object]
        if isinstance(mapping, Mapping):
            source = mapping
        else:
            raise TypeError("mapping must be a nested mapping")
        normalized: dict[str, Mapping[int, tuple[str, int]]] = {}
        used_targets: set[tuple[str, int]] = set()
        seen_slots: set[str] = set()
        for raw_slot_key, raw_devices in source.items():
            if not isinstance(raw_slot_key, str):
                raise TypeError("mapping slot key must be an uppercase letter")
            if len(raw_slot_key) != 1 or not "A" <= raw_slot_key <= "Z":
                raise ValueError("mapping slot key must be an uppercase letter A..Z")
            slot_key = raw_slot_key
            if slot_key in seen_slots:
                raise ValueError(f"duplicate mapping slot key {slot_key}")
            seen_slots.add(slot_key)
            if not isinstance(raw_devices, Mapping):
                raise TypeError("each mapping slot key must contain a device mapping")
            devices: dict[int, tuple[str, int]] = {}
            for raw_device, raw_target in raw_devices.items():
                device_number = cls._device_number(raw_device, "mapping device number")
                if device_number in devices:
                    raise ValueError(
                        f"duplicate mapping device number {device_number} in slot {slot_key}"
                    )
                if not isinstance(raw_target, (tuple, list)) or len(raw_target) != 2:
                    raise TypeError("mapping target must be a (slot, pixel) pair")
                slot, pixel = raw_target
                if not isinstance(slot, str) or slot not in native_slots:
                    raise ValueError(
                        "mapping target slot must be one of " + ", ".join(native_slots)
                    )
                if isinstance(pixel, bool) or not isinstance(pixel, int):
                    raise TypeError("mapping target pixel must be an integer")
                # Native pixel 0 deselects a slot, so it is not a device route.
                if pixel < 1 or pixel not in native_pixels:
                    raise ValueError(
                        "mapping target pixel is unsupported by the Snaith mux"
                    )
                target = (slot, pixel)
                if target in used_targets:
                    raise ValueError(f"duplicate physical mapping target {target!r}")
                used_targets.add(target)
                devices[device_number] = target
            if not devices:
                raise ValueError(f"mapping slot key {slot_key} has no devices")
            normalized[slot_key] = MappingProxyType(devices)
        if not normalized:
            raise ValueError("mapping must contain at least one slot key")
        return MappingProxyType(normalized)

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

    @DeviceSelector.selection.getter
    def selection(self) -> tuple[str, int]:
        """Return logical indexes matching the last acknowledged physical command.

        Returns
        -------
        tuple of str and int
            Logical selection; this is not contact readback.

        Raises
        ------
        RuntimeError
            If disconnected, unknown, all-off, or the commanded pixel has no
            logical mapping.
        """
        commanded = self.resource.driver.commanded_selection
        if commanded is None:
            raise RuntimeError("No physical DUT selection is known")
        slot, pixel = commanded
        if slot is None or pixel == 0:
            raise RuntimeError("No physical DUT selection is known")
        physical = (slot, pixel)
        try:
            return self._reverse_mapping[physical]
        except KeyError as exc:
            raise RuntimeError("No logical DUT selection is known") from exc

    def validate_selection(self, value: object) -> tuple[str, int]:
        """Validate a logical selection against the installed route mapping.

        Parameters
        ----------
        value : object
            Slot key and relative device number tuple to validate.

        Returns
        -------
        tuple of str and int
            Validated logical selection.

        Raises
        ------
        TypeError
            If tuple fields have incompatible types.
        ValueError
            If the logical indexes have no configured physical route.
        """
        slot_key, device_number = super().validate_selection(value)
        if (
            slot_key not in self._mapping
            or device_number not in self._mapping[slot_key]
        ):
            raise ValueError("selection has no configured physical route")
        return slot_key, device_number

    @selection.setter
    def selection(self, value: tuple[str, int]) -> None:
        """Acknowledge all-off and then the mapped physical selection.

        Parameters
        ----------
        value : tuple of str and int
            Logical mounted slot key and relative device number. Unsupported
            selections fail before I/O.
        """
        slot_key, device_number = self.validate_selection(value)
        slot, pixel = self._mapping[slot_key][device_number]
        driver = self.resource.driver
        driver.deselect_all()
        driver.select_pixel(slot, pixel)

    def cleanup(self) -> None:
        """Acknowledge all-off when connected, leaving TCP closure to the session."""
        if self.resource.connected:
            self.resource.driver.deselect_all()
