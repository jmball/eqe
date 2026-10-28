"""Resolve named roles and LED selections without performing hardware I/O."""

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any, cast

from .base import Instrument, Resource
from .config import InstrumentConfig, Mode, SystemConfig
from .factories import Driver, Registries, Registry
from .roles import TIA, Chopper, LEDOutput, LockIn, Monochromator, Multiplexor


class Instruments:
    """Collect the adapters, shared resources, and settings selected for a run.

    build_instruments() normally creates this collection from configuration and
    registered drivers. Callers access singular roles through properties such
    as lockin and monochromator, and iterate over the named outputs in leds.
    Unassigned singular roles return None.

    The collection also exposes adapters and resources by name, resolved setting
    requirements, and implementation modes for recording run provenance. It
    validates settings but leaves their application and ordering to the caller.

    Creating a collection performs no connection or measurement. An
    InstrumentSession manages its resources and adapters through a connection
    cycle; the collection remains the caller's access point during that session.
    """

    def __init__(
        self,
        adapters: Mapping[str, Instrument],
        resources: Mapping[str, Resource],
        roles: Mapping[str, str],
        leds: Mapping[str, LEDOutput],
        requested: Mapping[str, Mapping[str, object]],
    ):
        """Store assembled adapters and validate their requested settings.

        Parameters
        ----------
        adapters : Mapping[str, Instrument]
            Constructed adapters keyed by logical instrument name.
        resources : Mapping[str, Resource]
            Shared resources borrowed by adapters.
        roles : Mapping[str, str]
            Singular role names mapped to logical instrument names.
        leds : Mapping[str, LEDOutput]
            Selected LED outputs keyed by logical instrument name.
        requested : Mapping[str, Mapping[str, object]]
            Defaults and overrides to validate for each selected adapter.

        Raises
        ------
        ValueError
            If an adapter rejects its requested settings. No settings are
            applied and no connection is opened.
        """
        self.adapters = MappingProxyType(dict(adapters))
        self.resources = MappingProxyType(dict(resources))
        self.roles = MappingProxyType(dict(roles))
        self.leds = MappingProxyType(dict(leds))
        self._requested = {name: dict(values) for name, values in requested.items()}
        self._settings: dict[str, Mapping[str, object]] = {}
        self.validate_settings()

    @property
    def lockin(self) -> LockIn | None:
        """Selected lock-in adapter, or None when that role is unassigned.

        Returns
        -------
        LockIn or None
            Adapter assigned to the lock-in role.
        """
        return cast(LockIn | None, self._role("lockin"))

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
    def tia(self) -> TIA | None:
        """Selected transimpedance amplifier, or None when unassigned.

        Returns
        -------
        TIA or None
            Adapter assigned to the TIA role.
        """
        return cast(TIA | None, self._role("tia"))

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
        """Validated requested settings keyed by logical instrument name.

        Returns
        -------
        Mapping[str, Mapping[str, object]]
            Read-only mapping of settings. Values are validated but unapplied.
        """
        return MappingProxyType(self._settings)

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

    def validate_settings(self, *, connected: bool = False) -> None:
        """Validate requested settings without applying them to instruments.

        Parameters
        ----------
        connected : bool, optional
            Whether connected-state validation rules should be used. Sessions
            repeat validation after resource discovery.

        Raises
        ------
        ValueError
            If a requested setting is unsupported or invalid.
        TypeError
            If a requested setting has an invalid type.
        """
        checked: dict[str, Mapping[str, object]] = {
            name: MappingProxyType(
                adapter.validate_settings(self._requested[name], connected=connected)
            )
            for name, adapter in self.adapters.items()
        }
        self._settings = checked


def build_instruments(
    config: SystemConfig,
    registries: Registries,
    *,
    led_names: Iterable[str] = (),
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
    led_names : Iterable[str], optional
        Logical names of LED outputs to include in addition to singular roles.
    overrides : Mapping[str, Mapping[str, object]] or None, optional
        Per-instrument setting overrides, keyed by logical instrument name.

    Returns
    -------
    Instruments
        Disconnected adapters and resources with requested settings validated.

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
    names = list(led_names)
    if len(names) != len(set(names)):
        raise ValueError("Duplicate LED selections")
    selected: dict[str, Registry[Any]] = {}
    for role, name in config.roles.items():
        if role not in {"lockin", "monochromator", "tia", "chopper", "multiplexor"}:
            raise ValueError(f"Unknown role: {role}")
        if name in selected:
            raise ValueError(f"Instrument {name!r} assigned to multiple roles")
        selected[name] = getattr(registries, role)
    for name in names:
        if name in selected:
            raise ValueError(f"LED {name!r} also assigned to a singular role")
        selected[name] = registries.leds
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
        {name: cast(LEDOutput, adapters[name]) for name in names},
        requested,
    )
