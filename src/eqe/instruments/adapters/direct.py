"""Resource-free device selection for directly wired devices."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

from ..config import Mode
from ..roles import DeviceSelector


class DirectDeviceSelector(DeviceSelector):
    """Accept configured selections without switching any hardware.

    Use this selector when each measured device is wired directly to the
    instruments, so there is no multiplexer to switch. It keeps the same
    (slot, device_number) contract as switching selectors: selections are checked
    against the configured mapping, and the last accepted selection is recorded
    in memory for metadata and diagnostics. Assigning a selection performs no I/O
    and does not prove which device is physically connected; the operator is
    responsible for wiring the selected device.

    Parameters
    ----------
    name : str
        Logical instrument name.
    mode : Mode, optional
        Implementation mode; default hardware. The selector does not simulate
        anything, so either hardware or virtual mode behaves identically.
    mapping : mapping
        Uppercase mounting-slot keys A..Z, each with a nonempty array of unique
        positive device numbers available in that slot.
    """

    def __init__(
        self,
        name: str,
        *,
        mode: Mode = Mode.HARDWARE,
        mapping: Mapping[object, object],
    ) -> None:
        self._mapping = self._validate_mapping(mapping)
        self._selection: tuple[str, int] | None = None
        super().__init__(name, mode)

    @staticmethod
    def _validate_mapping(
        mapping: Mapping[object, object],
    ) -> Mapping[str, tuple[int, ...]]:
        """Copy and validate available slots and device numbers.

        Parameters
        ----------
        mapping : mapping
            Slot keys to arrays of device numbers.

        Returns
        -------
        mapping
            Immutable mapping of slot keys to sorted device-number tuples.

        Raises
        ------
        TypeError
            If the mapping, a slot key, a device array, or a number has the wrong
            type.
        ValueError
            If a slot key or device number is invalid, duplicated, or empty.
        """
        if not isinstance(mapping, Mapping):
            raise TypeError("mapping must be a table of slot keys")
        normalized: dict[str, tuple[int, ...]] = {}
        for slot, devices in mapping.items():
            if not isinstance(slot, str):
                raise TypeError("mapping slot key must be an uppercase letter")
            if len(slot) != 1 or not "A" <= slot <= "Z":
                raise ValueError("mapping slot key must be an uppercase letter A..Z")
            if isinstance(devices, (str, bytes)) or not isinstance(devices, Sequence):
                raise TypeError(f"mapping slot {slot} must be an array of devices")
            numbers: list[int] = []
            for number in devices:
                if isinstance(number, bool) or not isinstance(number, int):
                    raise TypeError("mapping device numbers must be integers")
                if number < 1:
                    raise ValueError("mapping device numbers must be at least 1")
                if number in numbers:
                    raise ValueError(
                        f"duplicate mapping device number {number} in slot {slot}"
                    )
                numbers.append(number)
            if not numbers:
                raise ValueError(f"mapping slot key {slot} has no devices")
            normalized[slot] = tuple(sorted(numbers))
        if not normalized:
            raise ValueError("mapping must contain at least one slot key")
        return MappingProxyType(normalized)

    def initialize(self) -> None:
        """Forget any earlier selection; there is no hardware to prepare."""
        self._selection = None

    def validate_selection(self, value: object) -> tuple[str, int]:
        """Validate a logical selection against the configured mapping.

        Parameters
        ----------
        value : object
            Slot key and device number tuple.

        Returns
        -------
        tuple of str and int
            Validated selection.

        Raises
        ------
        TypeError
            If the tuple fields have incompatible types.
        ValueError
            If the slot or device number is not configured.
        """
        slot, device_number = super().validate_selection(value)
        if device_number not in self._mapping.get(slot, ()):
            raise ValueError("selection is not in the configured mapping")
        return slot, device_number

    @DeviceSelector.selection.getter
    def selection(self) -> tuple[str, int]:
        """Return the last accepted selection.

        Returns
        -------
        tuple of str and int
            Slot key and device number most recently assigned.

        Raises
        ------
        RuntimeError
            If no selection has been assigned since initialization.
        """
        if self._selection is None:
            raise RuntimeError("No DUT selection has been made")
        return self._selection

    @selection.setter
    def selection(self, value: tuple[str, int]) -> None:
        """Record a configured selection without any I/O.

        Parameters
        ----------
        value : tuple of str and int
            Slot key and device number to select.
        """
        self._selection = self.validate_selection(value)

    def cleanup(self) -> None:
        """Forget the recorded selection."""
        self._selection = None
