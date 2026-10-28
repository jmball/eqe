"""Resolve named roles and LED selections without performing hardware I/O."""

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any, cast

from .base import Instrument, Resource
from .config import InstrumentConfig, Mode, SystemConfig
from .factories import Driver, Registries, Registry
from .roles import TIA, Chopper, LEDOutput, LockIn, Monochromator, Multiplexor


class Instruments:
    """Disconnected setup plus validated settings, which callers apply explicitly."""

    def __init__(
        self,
        adapters: Mapping[str, Instrument],
        resources: Mapping[str, Resource],
        roles: Mapping[str, str],
        leds: Mapping[str, LEDOutput],
        requested: Mapping[str, Mapping[str, object]],
    ):
        self.adapters = MappingProxyType(dict(adapters))
        self.resources = MappingProxyType(dict(resources))
        self.roles = MappingProxyType(dict(roles))
        self.leds = MappingProxyType(dict(leds))
        self._requested = {name: dict(values) for name, values in requested.items()}
        self._settings: dict[str, Mapping[str, object]] = {}
        self.validate_settings()

    @property
    def lockin(self) -> LockIn | None:
        return cast(LockIn | None, self._role("lockin"))

    @property
    def monochromator(self) -> Monochromator | None:
        return cast(Monochromator | None, self._role("monochromator"))

    @property
    def tia(self) -> TIA | None:
        return cast(TIA | None, self._role("tia"))

    @property
    def chopper(self) -> Chopper | None:
        return cast(Chopper | None, self._role("chopper"))

    @property
    def multiplexor(self) -> Multiplexor | None:
        return cast(Multiplexor | None, self._role("multiplexor"))

    def _role(self, name: str) -> Instrument | None:
        selected = self.roles.get(name)
        return self.adapters[selected] if selected is not None else None

    @property
    def settings(self) -> Mapping[str, Mapping[str, object]]:
        return MappingProxyType(self._settings)

    @property
    def modes(self) -> Mapping[str, Mode]:
        """Named modes for provenance; disabled is distinct from simulated."""
        return MappingProxyType(
            {name: item.mode for name, item in self.adapters.items()}
        )

    @property
    def contains_simulation(self) -> bool:
        return Mode.VIRTUAL in self.modes.values()

    def validate_settings(self, *, connected: bool = False) -> None:
        """Validate without applying settings; session repeats after discovery."""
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
