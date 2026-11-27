"""Resolve named roles and LED selections without performing hardware I/O."""

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import cast

from .base import Instrument, Resource
from .config import InstrumentConfig, Mode, SystemConfig
from .factories import (
    create_chopper,
    create_current_to_voltage_converter,
    create_device_selector,
    create_led_driver,
    create_lock_in_amplifier,
    create_monochromator,
)
from .roles import (
    Chopper,
    CurrentToVoltageConverter,
    DeviceSelector,
    LEDDriver,
    LockInAmplifier,
    Monochromator,
)


class Instruments:
    """Collect the adapters, shared resources, and reset choices for a run.

    build_instruments() normally creates this collection from configuration and
    explicit driver dispatch. Callers access singular roles through properties such
    as lock_in_amplifier and monochromator, and iterate over the named outputs in led_drivers.
    Unassigned singular roles return None.

    The collection also exposes adapters and resources by name, resources selected
    for reset, and implementation modes for recording run provenance.

    Creating a collection performs no connection or measurement. An
    InstrumentSession manages its resources and adapters through a connection
    cycle; the collection remains the caller's access point during that session.
    """

    def __init__(
        self,
        adapters: Mapping[str, Instrument],
        resources: Mapping[str, Resource],
        roles: Mapping[str, str],
        led_drivers: Mapping[str, LEDDriver],
        reset_resources: tuple[str, ...] = (),
    ):
        """Store assembled adapters and reset choices without I/O.

        Parameters
        ----------
        adapters : Mapping[str, Instrument]
            Constructed adapters keyed by logical instrument name.
        resources : Mapping[str, Resource]
            Shared resources borrowed by adapters.
        roles : Mapping[str, str]
            Singular role names mapped to logical instrument names.
        led_drivers : Mapping[str, LEDDriver]
            Selected LED outputs keyed by logical instrument name.
        reset_resources : tuple of str, optional
            Constructed resource names to reset explicitly during session startup.
        """
        self.adapters = MappingProxyType(dict(adapters))
        self.resources = MappingProxyType(dict(resources))
        self.roles = MappingProxyType(dict(roles))
        self.led_drivers = MappingProxyType(dict(led_drivers))
        if len(reset_resources) != len(set(reset_resources)):
            raise ValueError("Duplicate reset resource names")
        unknown = set(reset_resources) - self.resources.keys()
        if unknown:
            raise ValueError(f"Unknown reset resources: {sorted(unknown)}")
        self.reset_resources = tuple(reset_resources)

    @property
    def lock_in_amplifier(self) -> LockInAmplifier | None:
        """Selected lock-in adapter, or None when that role is unassigned.

        Returns
        -------
        LockInAmplifier or None
            Adapter assigned to the lock-in role.
        """
        return cast(LockInAmplifier | None, self._role("lock_in_amplifier"))

    @property
    def monochromator(self) -> Monochromator | None:
        """Selected monochromator adapter, or None when unassigned.

        Returns
        -------
        Monochromator or None
            Adapter assigned to the monochromator role.
        """
        return cast(Monochromator | None, self._role("monochromator"))

    @property
    def current_to_voltage_converter(self) -> CurrentToVoltageConverter | None:
        """Selected current-to-voltage converter, or None when unassigned.

        Returns
        -------
        CurrentToVoltageConverter or None
            Adapter assigned to the current-to-voltage converter role.
        """
        return cast(
            CurrentToVoltageConverter | None, self._role("current_to_voltage_converter")
        )

    @property
    def chopper(self) -> Chopper | None:
        """Selected chopper adapter, or None when that role is unassigned.

        Returns
        -------
        Chopper or None
            Adapter assigned to the chopper role.
        """
        return cast(Chopper | None, self._role("chopper"))

    @property
    def device_selector(self) -> DeviceSelector | None:
        """Selected device selector adapter, or None when unassigned.

        Returns
        -------
        DeviceSelector or None
            Adapter assigned to the device_selector role.
        """
        return cast(DeviceSelector | None, self._role("device_selector"))

    def _role(self, name: str) -> Instrument | None:
        """Look up a singular role's adapter.

        Parameters
        ----------
        name : str
            Role key to resolve.

        Returns
        -------
        Instrument or None
            Mapped adapter, or None if the role is absent.
        """
        selected = self.roles.get(name)
        return self.adapters[selected] if selected is not None else None

    @property
    def modes(self) -> Mapping[str, Mode]:
        """Inspect named modes for provenance; disabled is distinct from simulated.

        Returns
        -------
        Mapping[str, Mode]
            Read-only mapping from each selected adapter's name to its mode.
        """
        return MappingProxyType(
            {name: item.mode for name, item in self.adapters.items()}
        )

    @property
    def contains_simulation(self) -> bool:
        """Whether any selected adapter is in virtual mode.

        Returns
        -------
        bool
            True if at least one adapter has Mode.VIRTUAL.
        """
        return Mode.VIRTUAL in self.modes.values()


def build_instruments(
    config: SystemConfig,
    *,
    led_driver_names: Iterable[str] | None = None,
) -> Instruments:
    """Assemble selected roles and LEDs using the explicit per-role factories.

    Only resources referenced by selected adapters are constructed, once per
    resource name. Construction validates installation properties without I/O.

    Parameters
    ----------
    config : SystemConfig
        Parsed resources, instruments, and singular role selections.
    led_driver_names : iterable of str or None, optional
        LED output names selected in addition to singular roles. None uses the
        names in config; an explicit empty iterable selects no LED outputs.
    Returns
    -------
        Instruments
        Disconnected adapters, shared resources, and configured reset choices.

    Raises
    ------
    ValueError
        If selections, drivers, modes, or installation values are invalid.
    TypeError
        If resource types or construction properties are incompatible.
    """
    names = list(
        config.led_driver_names if led_driver_names is None else led_driver_names
    )
    if len(names) != len(set(names)):
        raise ValueError("Duplicate LED selections")
    selected: dict[str, str] = {}
    for role, name in config.roles.items():
        if role not in {
            "lock_in_amplifier",
            "monochromator",
            "current_to_voltage_converter",
            "chopper",
            "device_selector",
        }:
            raise ValueError(f"Unknown role: {role}")
        if name in selected:
            raise ValueError(f"Instrument {name!r} assigned to multiple roles")
        selected[name] = role
    for name in names:
        if name in selected:
            raise ValueError(f"LED {name!r} also assigned to a singular role")
        selected[name] = "led_driver"
    configs: dict[str, InstrumentConfig] = {}
    for name in selected:
        if name not in config.instruments:
            raise ValueError(f"Unknown selected instrument: {name}")
        configs[name] = config.instruments[name]

    resources: dict[str, Resource] = {}
    adapters: dict[str, Instrument] = {}
    channels: set[tuple[str, object]] = set()
    for name, role in selected.items():
        item = configs[name]
        resource_config = None
        if item.resource is not None:
            if item.resource not in config.resources:
                raise ValueError(f"{name}: unknown resource {item.resource!r}")
            resource_config = config.resources[item.resource]

        if role == "lock_in_amplifier":
            adapter = create_lock_in_amplifier(
                name, item, resource_config, resources=resources
            )
        elif role == "monochromator":
            adapter = create_monochromator(
                name, item, resource_config, resources=resources
            )
        elif role == "current_to_voltage_converter":
            adapter = create_current_to_voltage_converter(
                name, item, resource_config, resources=resources
            )
        elif role == "chopper":
            adapter = create_chopper(name, item, resource_config, resources=resources)
        elif role == "device_selector":
            adapter = create_device_selector(
                name, item, resource_config, resources=resources
            )
        else:
            adapter = create_led_driver(
                name, item, resource_config, resources=resources
            )
            # The LED factory validates the channel before duplicate detection.
            if item.resource is not None:
                key = item.resource, item.properties["channel"]
                if key in channels:
                    raise ValueError(
                        f"{name}: duplicate LED channel on {item.resource!r}"
                    )
                channels.add(key)
        adapters[name] = adapter
    return Instruments(
        adapters,
        resources,
        config.roles,
        {name: cast(LEDDriver, adapters[name]) for name in names},
        tuple(name for name in resources if config.resources[name].reset),
    )
