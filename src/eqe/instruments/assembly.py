"""Resolve named roles and LED selections without performing hardware I/O."""

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any, cast

from .base import Instrument, Resource
from .config import InstrumentConfig, Mode, SystemConfig
from .factories import Driver, Registries, Registry
from .roles import (
    Chopper,
    CurrentToVoltageConverter,
    LEDDriver,
    LockInAmplifier,
    Monochromator,
    Multiplexor,
)


class Instruments:
    """Collect the adapters, shared resources, and settings selected for a run.

    build_instruments() normally creates this collection from configuration and
    registered drivers. Callers access singular roles through properties such
    as lock_in_amplifier and monochromator, and iterate over the named outputs in led_drivers.
    Unassigned singular roles return None.

    The collection also exposes adapters and resources by name, resolved setting
    inputs, and implementation modes for recording run provenance. Defaults and
    overrides remain ordinary input data; validation happens on property assignment.
    The caller controls application and ordering.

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
        requested: Mapping[str, Mapping[str, object]],
    ):
        """Store assembled adapters and ordinary configuration inputs without I/O.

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
        requested : Mapping[str, Mapping[str, object]]
            Defaults and overrides for explicit application by the caller. These values
            are not validated against adapter capabilities or applied here.
        """
        self.adapters = MappingProxyType(dict(adapters))
        self.resources = MappingProxyType(dict(resources))
        self.roles = MappingProxyType(dict(roles))
        self.led_drivers = MappingProxyType(dict(led_drivers))
        self._settings = MappingProxyType(
            {name: MappingProxyType(dict(values)) for name, values in requested.items()}
        )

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
    def multiplexor(self) -> Multiplexor | None:
        """Selected multiplexor adapter, or None when unassigned.

        Returns
        -------
        Multiplexor or None
            Adapter assigned to the multiplexor role.
        """
        return cast(Multiplexor | None, self._role("multiplexor"))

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
    def settings(self) -> Mapping[str, Mapping[str, object]]:
        """Unapplied configuration inputs keyed by logical instrument name.

        Returns
        -------
        Mapping[str, Mapping[str, object]]
            Read-only mapping of raw defaults merged with overrides. Values are not
            instrument state and are not checked against hardware until assigned.
        """
        return self._settings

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
    registries: Registries,
    *,
    led_driver_names: Iterable[str] = (),
    overrides: Mapping[str, Mapping[str, object]] | None = None,
) -> Instruments:
    """Assemble selected roles/LEDs, sharing only their required resources.

    Overrides are keyed by logical instrument name, not role or controller name.
    Unselected entries need not have installed driver dependencies. No settings
    are applied, even when a setting is writable or enables an output.

    Parameters
    ----------
    config : SystemConfig
        Parsed configuration containing resources, instruments, and role map.
    registries : Registries
        Driver registries used for the selected instruments and resources.
    led_driver_names : Iterable[str], optional
        Logical names of LED outputs to include in addition to singular roles.
    overrides : Mapping[str, Mapping[str, object]] or None, optional
        Per-instrument input overrides, keyed by logical instrument name.
        Values are checked only when callers assign instrument properties.

    Returns
    -------
    Instruments
        Disconnected adapters/resources and unapplied configuration inputs.

    Raises
    ------
    ValueError
        If selections conflict, a selected name is unknown, resource/channel
        constraints fail, or settings/configuration are invalid.
    TypeError
        If a driver callback returns an object or value of an invalid type.
    ImportError
        If a selected driver requires an unavailable optional dependency.
    """
    names = list(led_driver_names)
    if len(names) != len(set(names)):
        raise ValueError("Duplicate LED selections")
    selected: dict[str, Registry[Any]] = {}
    for role, name in config.roles.items():
        if role not in {
            "lock_in_amplifier",
            "monochromator",
            "current_to_voltage_converter",
            "chopper",
            "multiplexor",
        }:
            raise ValueError(f"Unknown role: {role}")
        if name in selected:
            raise ValueError(f"Instrument {name!r} assigned to multiple roles")
        selected[name] = getattr(registries, role)
    for name in names:
        if name in selected:
            raise ValueError(f"LED {name!r} also assigned to a singular role")
        selected[name] = registries.led_drivers
    if unknown := (overrides or {}).keys() - selected.keys():
        raise ValueError(
            f"Overrides reference unselected instruments: {sorted(unknown)}"
        )

    prepared: dict[str, tuple[Driver[Any], Any]] = {}
    configs: dict[str, InstrumentConfig] = {}
    channels: set[tuple[str, object]] = set()
    for name, registry in selected.items():
        if name not in config.instruments:
            raise ValueError(f"Unknown selected instrument: {name}")
        item = config.instruments[name]
        configs[name] = item
        driver, properties = registry.prepare(name, item)
        prepared[name] = driver, properties
        if name in names and item.resource is not None:
            if driver.channel is None:
                raise ValueError(f"{name}: LED resource driver lacks channel identity")
            key = item.resource, driver.channel(properties)
            if key in channels:
                raise ValueError(f"{name}: duplicate LED channel on {item.resource!r}")
            channels.add(key)

    resources: dict[str, Resource] = {}
    for name in selected:
        resource_name = configs[name].resource
        if resource_name is not None and resource_name not in resources:
            if resource_name not in config.resources:
                raise ValueError(f"{name}: unknown resource {resource_name!r}")
            resources[resource_name] = registries.resources.create(
                resource_name, config.resources[resource_name]
            )

    adapters: dict[str, Instrument] = {}
    requested: dict[str, Mapping[str, object]] = {}
    for name, registry in selected.items():
        item = configs[name]
        driver, properties = prepared[name]
        adapter = registry.construct(
            name,
            item,
            driver,
            properties,
            resources[item.resource] if item.resource is not None else None,
        )
        adapters[name] = adapter
        requested[name] = {**item.defaults, **(overrides or {}).get(name, {})}

    return Instruments(
        adapters,
        resources,
        config.roles,
        {name: cast(LEDDriver, adapters[name]) for name in names},
        requested,
    )
