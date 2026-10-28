"""Configuration models and validation for instrument assemblies."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any


class Mode(str, Enum):
    """Instrument implementation mode."""

    HARDWARE = "hardware"
    VIRTUAL = "virtual"
    DISABLED = "disabled"


@dataclass(frozen=True)
class ResourceConfig:
    """Configuration for a shared physical resource."""

    driver: str
    properties: Mapping[str, object]


@dataclass(frozen=True)
class InstrumentConfig:
    """Configuration for one logical instrument."""

    driver: str
    mode: Mode
    properties: Mapping[str, object]
    defaults: Mapping[str, object]
    resource: str | None = None


@dataclass(frozen=True)
class SystemConfig:
    """Validated configuration for resources, instruments, and selected roles."""

    resources: Mapping[str, ResourceConfig]
    instruments: Mapping[str, InstrumentConfig]
    roles: Mapping[str, str]


def validate_fields(
    mapping: Mapping[str, object],
    required: Mapping[str, type],
    optional: Mapping[str, type] | None = None,
) -> None:
    """Check required/optional field names and value types.

    ``bool`` is rejected for integer fields despite being an ``int`` subclass.
    """
    optional = optional or {}
    allowed = required.keys() | optional.keys()
    unknown = mapping.keys() - allowed
    missing = required.keys() - mapping.keys()
    if unknown:
        raise ValueError(f"unknown fields: {', '.join(sorted(unknown))}")
    if missing:
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
    for key, value in mapping.items():
        expected = required.get(key, optional.get(key))
        if expected is not None and (
            not isinstance(value, expected)
            or (expected is int and isinstance(value, bool))
        ):
            raise TypeError(f"field {key!r} must be {expected.__name__}")


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a table/mapping")
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} keys must be strings")
    return value


def _table_fields(value: object, name: str, allowed: set[str]) -> Mapping[str, object]:
    table = _mapping(value, name)
    unknown = table.keys() - allowed
    if unknown:
        raise ValueError(f"unknown keys in {name}: {', '.join(sorted(unknown))}")
    return table


def _properties(value: object, name: str) -> Mapping[str, object]:
    table = _mapping(value, name)
    return MappingProxyType(dict(table))


def parse_config(data: Mapping[str, object]) -> SystemConfig:
    """Validate a decoded configuration mapping and return immutable models."""
    root = _table_fields(data, "configuration", {"resources", "instruments", "roles"})
    resource_table = _mapping(root.get("resources", {}), "resources")
    instrument_table = _mapping(root.get("instruments", {}), "instruments")
    role_table = _mapping(root.get("roles", {}), "roles")

    resources: dict[str, ResourceConfig] = {}
    for name, raw in resource_table.items():
        entry = _table_fields(raw, f"resources.{name}", {"driver", "properties"})
        if "driver" not in entry:
            raise ValueError(f"resources.{name} is missing required key 'driver'")
        if not isinstance(entry["driver"], str):
            raise TypeError(f"resources.{name}.driver must be str")
        props = _properties(entry.get("properties", {}), f"resources.{name}.properties")
        resources[name] = ResourceConfig(entry["driver"], props)

    instruments: dict[str, InstrumentConfig] = {}
    for name, raw in instrument_table.items():
        entry = _table_fields(
            raw,
            f"instruments.{name}",
            {"driver", "mode", "properties", "defaults", "resource"},
        )
        for required in ("driver", "mode"):
            if required not in entry:
                raise ValueError(
                    f"instruments.{name} is missing required key {required!r}"
                )
        driver, mode_value = entry["driver"], entry["mode"]
        if not isinstance(driver, str):
            raise TypeError(f"instruments.{name}.driver must be str")
        if not isinstance(mode_value, str):
            raise TypeError(f"instruments.{name}.mode must be str")
        try:
            mode = Mode(mode_value)
        except ValueError as exc:
            raise ValueError(
                f"instruments.{name}.mode must be hardware, virtual, or disabled"
            ) from exc
        resource = entry.get("resource")
        if resource is not None and not isinstance(resource, str):
            raise TypeError(f"instruments.{name}.resource must be str")
        instruments[name] = InstrumentConfig(
            driver,
            mode,
            _properties(entry.get("properties", {}), f"instruments.{name}.properties"),
            _properties(entry.get("defaults", {}), f"instruments.{name}.defaults"),
            resource,
        )

    roles: dict[str, str] = {}
    allowed_roles = {"lockin", "monochromator", "tia", "chopper", "multiplexor"}
    for role, instrument in role_table.items():
        if role not in allowed_roles:
            raise ValueError(
                f"unknown role {role!r}; expected one of {', '.join(sorted(allowed_roles))}"
            )
        if not isinstance(instrument, str):
            raise TypeError(f"roles.{role} must be an instrument name string")
        roles[role] = instrument

    for name, config in instruments.items():
        if config.resource is not None and config.resource not in resources:
            raise ValueError(
                f"instruments.{name} references unknown resource {config.resource!r}"
            )
    for role, name in roles.items():
        if name not in instruments:
            raise ValueError(f"roles.{role} references unknown instrument {name!r}")

    return SystemConfig(
        MappingProxyType(resources),
        MappingProxyType(instruments),
        MappingProxyType(roles),
    )


def load_config(path: str | Path) -> SystemConfig:
    """Load and validate a TOML configuration file."""
    with Path(path).open("rb") as file:
        data: Any = tomllib.load(file)
    return parse_config(data)
