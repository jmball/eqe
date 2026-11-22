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
    """Instrument implementation mode: hardware, virtual, or disabled."""

    HARDWARE = "hardware"
    VIRTUAL = "virtual"
    DISABLED = "disabled"


@dataclass(frozen=True)
class ResourceConfig:
    """Configuration for a shared physical resource.

    Parameters
    ----------
    driver : str
        Name of the registered resource driver.
    properties : Mapping[str, object]
        Driver-specific properties. Parsed mappings are read-only snapshots.
    """

    driver: str
    properties: Mapping[str, object]


@dataclass(frozen=True)
class InstrumentConfig:
    """Configuration for one logical instrument.

    Parameters
    ----------
    driver : str
        Name of the registered instrument driver. When omitted, the parser
        uses the referenced resource's driver; a driver is required when no
        resource is configured. An explicit driver may select an adapter
        different from the resource driver.
    mode : Mode
        Implementation mode expected from the driver.
    properties : Mapping[str, object]
        Driver-specific construction properties.
    defaults : Mapping[str, object]
        Ordinary initial-setting inputs for explicit application by callers.
        Hardware support and limits are checked only on property assignment.
    resource : str or None, optional
        Name of the shared resource borrowed by this instrument, if any.
    """

    driver: str
    mode: Mode
    properties: Mapping[str, object]
    defaults: Mapping[str, object]
    resource: str | None = None


@dataclass(frozen=True)
class SystemConfig:
    """Validated configuration for resources, instruments, and selected roles.

    Parameters
    ----------
    resources : Mapping[str, ResourceConfig]
        Shared resource configurations keyed by name.
    instruments : Mapping[str, InstrumentConfig]
        Instrument configurations keyed by logical name.
    roles : Mapping[str, str]
        Singular role names mapped to configured instrument names.
    led_driver_names : tuple of str, optional
        Instrument names selected for the plural LED driver role.
    """

    resources: Mapping[str, ResourceConfig]
    instruments: Mapping[str, InstrumentConfig]
    roles: Mapping[str, str]
    led_driver_names: tuple[str, ...] = ()


def validate_fields(
    mapping: Mapping[str, object],
    required: Mapping[str, type],
    optional: Mapping[str, type] | None = None,
) -> None:
    """Check required/optional field names and value types.

    bool is rejected for integer fields despite being an int subclass.

    Parameters
    ----------
    mapping : Mapping[str, object]
        Fields and values to check.
    required : Mapping[str, type]
        Required field names mapped to accepted Python types.
    optional : Mapping[str, type] or None, optional
        Optional field names mapped to accepted Python types.

    Raises
    ------
    ValueError
        If required fields are missing or unknown fields are present.
    TypeError
        If a value does not match its declared type. bool is rejected for
        fields whose expected type is int.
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
    """Require a string-keyed mapping.

    Parameters
    ----------
    value : object
        Value to inspect.
    name : str
        Context name used in error messages.

    Returns
    -------
    Mapping[str, object]
        The original mapping.

    Raises
    ------
    TypeError
        If the value is not a mapping or contains a non-string key.
    """
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a table/mapping")
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} keys must be strings")
    return value


def _table_fields(value: object, name: str, allowed: set[str]) -> Mapping[str, object]:
    """Require a mapping whose keys are within an allowed set.

    Parameters
    ----------
    value : object
        Candidate table.
    name : str
        Context name used in error messages.
    allowed : set[str]
        Permitted keys.

    Returns
    -------
    Mapping[str, object]
        The validated mapping.

    Raises
    ------
    TypeError
        If value is not a string-keyed mapping.
    ValueError
        If any key is not allowed.
    """
    table = _mapping(value, name)
    unknown = table.keys() - allowed
    if unknown:
        raise ValueError(f"unknown keys in {name}: {', '.join(sorted(unknown))}")
    return table


def _properties(value: object, name: str) -> Mapping[str, object]:
    """Copy a properties table into an immutable mapping.

    Parameters
    ----------
    value : object
        Candidate properties table.
    name : str
        Context name used in type errors.

    Returns
    -------
    Mapping[str, object]
        Read-only shallow copy of the table.

    Raises
    ------
    TypeError
        If the value is not a string-keyed mapping.
    """
    table = _mapping(value, name)
    return MappingProxyType(dict(table))


def parse_config(data: Mapping[str, object]) -> SystemConfig:
    """Validate a decoded configuration mapping and return immutable models.

    Instrument property and default tables are structurally checked here.
    Selected factories validate installation properties during construction.
    Default setting values are ordinary inputs; adapters check hardware support
    and limits only when callers explicitly assign their properties.

    Parameters
    ----------
    data : Mapping[str, object]
        Decoded configuration with optional resources, instruments,
        and roles tables.

    Returns
    -------
    SystemConfig
        Configuration models with read-only top-level tables and properties.

    Raises
    ------
    TypeError
        If tables, keys, or required scalar fields have invalid types.
    ValueError
        If keys or mode values are unknown, required keys are missing, or role
        and resource references do not resolve.
    """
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
        if "mode" not in entry:
            raise ValueError(f"instruments.{name} is missing required key 'mode'")
        mode_value = entry["mode"]
        explicit_driver = entry.get("driver")
        if explicit_driver is not None and not isinstance(explicit_driver, str):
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
        if resource is not None and resource not in resources:
            raise ValueError(
                f"instruments.{name} references unknown resource {resource!r}"
            )
        if explicit_driver is None:
            if resource is None:
                raise ValueError(
                    f"instruments.{name} is missing required key 'driver'; "
                    "driver can be inferred only from a configured resource"
                )
            driver = resources[resource].driver
        else:
            driver = explicit_driver
        instruments[name] = InstrumentConfig(
            driver,
            mode,
            _properties(entry.get("properties", {}), f"instruments.{name}.properties"),
            _properties(entry.get("defaults", {}), f"instruments.{name}.defaults"),
            resource,
        )

    roles: dict[str, str] = {}
    led_driver_names: tuple[str, ...] = ()
    allowed_roles = {
        "lock_in_amplifier",
        "monochromator",
        "current_to_voltage_converter",
        "chopper",
        "multiplexor",
    }
    for role, instrument in role_table.items():
        if role == "led_drivers":
            if not isinstance(instrument, list):
                raise TypeError("roles.led_drivers must be a list of instrument names")
            if any(not isinstance(name, str) for name in instrument):
                raise TypeError("roles.led_drivers entries must be instrument names")
            if len(instrument) != len(set(instrument)):
                raise ValueError(
                    "roles.led_drivers must contain unique instrument names"
                )
            led_driver_names = tuple(instrument)
            continue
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
    for name in led_driver_names:
        if name not in instruments:
            raise ValueError(
                f"roles.led_drivers references unknown instrument {name!r}"
            )

    return SystemConfig(
        MappingProxyType(resources),
        MappingProxyType(instruments),
        MappingProxyType(roles),
        led_driver_names,
    )


def load_config(path: str | Path) -> SystemConfig:
    """Load and validate a TOML configuration file.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a UTF-8 TOML configuration file.

    Returns
    -------
    SystemConfig
        Parsed configuration with immutable mapping snapshots.

    Raises
    ------
    OSError
        If the file cannot be opened or read.
    tomllib.TOMLDecodeError
        If the file is not valid TOML.
    TypeError
        If decoded configuration fields have invalid types.
    ValueError
        If decoded configuration structure or references are invalid.
    """
    with Path(path).open("rb") as file:
        data: Any = tomllib.load(file)
    return parse_config(data)
