"""Explicit per-role dispatch from TOML driver identifiers to concrete adapters.

Factories validate construction inputs without opening hardware. Adapter modules
own their native imports; resources import and instantiate drivers on connect.
Each role factory selects its adapter and resource together in one branch.
"""

from collections.abc import MutableMapping
from typing import Any, TypeVar

from .adapters.common import DriverResource
from .base import Resource
from .config import InstrumentConfig, Mode, ResourceConfig, validate_fields
from .roles import (
    Chopper,
    CurrentToVoltageConverter,
    LEDDriver,
    LockInAmplifier,
    Monochromator,
    Multiplexor,
)

ResourceT = TypeVar("ResourceT", bound=DriverResource)


def _shared_resource(
    name: str,
    config: InstrumentConfig,
    resource_config: ResourceConfig | None,
    resources: MutableMapping[str, Resource] | None,
    resource_type: type[ResourceT],
    mode: Mode,
) -> ResourceT:
    """Create or reuse the resource class already selected by a role factory.

    This helper contains no hardware dispatch. The factory branch supplies the
    concrete class; the cache preserves one connection per TOML resource name.

    Parameters
    ----------
    name : str
        Logical instrument name used to qualify errors.
    config : InstrumentConfig
        Selected adapter, implementation mode, and resource reference.
    resource_config : ResourceConfig or None
        Referenced resource's driver identifier and connection properties.
    resources : mutable mapping or None
        Named resource cache owned by assembly or a standalone caller. None
        creates an unshared resource for this factory call.
    resource_type : type
        Concrete resource selected alongside the adapter in its factory branch.
    mode : Mode
        Mode provided by the selected implementation.

    Returns
    -------
    DriverResource
        Compatible cached resource or a new disconnected instance.

    Raises
    ------
    ValueError
        If mode, resource reference, driver, or connection fields are invalid.
    TypeError
        If connection fields or the cached resource type are incompatible.
    """
    if config.mode is not mode:
        raise ValueError(
            f"{name}: driver {config.driver!r} requires mode {mode.value!r}"
        )
    if config.resource is None:
        raise ValueError(
            f"{name}: driver {config.driver!r} requires a resource reference"
        )
    if resource_config is None:
        raise ValueError(
            f"{name}: missing configuration for resource {config.resource!r}"
        )
    if resource_config.driver != config.driver:
        raise ValueError(
            f"{name}: configured resource driver {resource_config.driver!r}; "
            f"expected {config.driver!r}"
        )
    validate_fields(
        resource_config.properties, {"resource_name": str}, {"connect_options": dict}
    )
    properties: dict[str, Any] = dict(resource_config.properties)
    if not properties["resource_name"].strip():
        raise ValueError(f"{name}: resource_name must be nonempty")
    if "resource_name" in properties.get("connect_options", {}):
        raise ValueError(f"{name}: connect_options must not override resource_name")
    cache = resources if resources is not None else {}
    if config.resource in cache:
        resource = cache[config.resource]
        if not isinstance(resource, resource_type):
            raise TypeError(f"{name}: expected resource {resource_type.__name__}")
        return resource
    resource = resource_type(**properties)
    cache[config.resource] = resource
    return resource


def create_lock_in_amplifier(
    name: str,
    config: InstrumentConfig,
    resource_config: ResourceConfig | None = None,
    *,
    resources: MutableMapping[str, Resource] | None = None,
) -> LockInAmplifier:
    """Select and construct a disconnected LockInAmplifier from configuration.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Implementation, mode, resource reference, and construction properties.
        Defaults remain ordinary inputs and are not applied here.
    resource_config : ResourceConfig or None, optional
        Referenced resource's driver identifier and connection properties.
        Required by resource-backed implementations.
    resources : mutable mapping or None, optional
        Shared resources keyed by their TOML names. The selected resource is
        created once and cached here; None creates an unshared resource.

    Returns
    -------
    LockInAmplifier
        Adapter selected by the explicit driver branch, without hardware I/O.

    Raises
    ------
    ValueError
        If the driver, mode, or installation properties are invalid.
    TypeError
        If the resource or construction properties are incompatible.
    """
    properties: dict[str, Any] = dict(config.properties)
    if config.driver == "srs_sr830":
        from .adapters.sr830 import SR830LockInAmplifier, SR830Resource

        connection = _shared_resource(
            name, config, resource_config, resources, SR830Resource, Mode.HARDWARE
        )
        return SR830LockInAmplifier(name, connection, mode=config.mode, **properties)
    if config.driver == "virtual_sr830":
        from .adapters.sr830 import SR830LockInAmplifier, VirtualSR830Resource

        connection = _shared_resource(
            name, config, resource_config, resources, VirtualSR830Resource, Mode.VIRTUAL
        )
        return SR830LockInAmplifier(name, connection, mode=config.mode, **properties)
    raise ValueError(f"{name}: unknown LockInAmplifier driver {config.driver!r}")


def create_monochromator(
    name: str,
    config: InstrumentConfig,
    resource_config: ResourceConfig | None = None,
    *,
    resources: MutableMapping[str, Resource] | None = None,
) -> Monochromator:
    """Select and construct a disconnected Monochromator from configuration.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Implementation, mode, resource reference, and construction properties.
        Defaults remain ordinary inputs and are not applied here.
    resource_config : ResourceConfig or None, optional
        Referenced resource's driver identifier and connection properties.
        Required by resource-backed implementations.
    resources : mutable mapping or None, optional
        Shared resources keyed by their TOML names. The selected resource is
        created once and cached here; None creates an unshared resource.

    Returns
    -------
    Monochromator
        Adapter selected by the explicit driver branch, without hardware I/O.

    Raises
    ------
    ValueError
        If the driver, mode, or installation properties are invalid.
    TypeError
        If the resource or construction properties are incompatible.
    """
    properties: dict[str, Any] = dict(config.properties)
    for key in ("grating_thresholds", "filter_thresholds"):
        if key in properties:
            if not isinstance(properties[key], (list, tuple)):
                raise TypeError(f"{name}: {key} must be a list or tuple")
            properties[key] = tuple(properties[key])
    if config.driver == "acton_sp2150":
        from .adapters.sp2150 import SP2150Monochromator, SP2150Resource

        connection = _shared_resource(
            name, config, resource_config, resources, SP2150Resource, Mode.HARDWARE
        )
        return SP2150Monochromator(name, connection, mode=config.mode, **properties)
    if config.driver == "virtual_sp2150":
        from .adapters.sp2150 import SP2150Monochromator, VirtualSP2150Resource

        connection = _shared_resource(
            name,
            config,
            resource_config,
            resources,
            VirtualSP2150Resource,
            Mode.VIRTUAL,
        )
        return SP2150Monochromator(name, connection, mode=config.mode, **properties)
    raise ValueError(f"{name}: unknown Monochromator driver {config.driver!r}")


def create_led_driver(
    name: str,
    config: InstrumentConfig,
    resource_config: ResourceConfig | None = None,
    *,
    resources: MutableMapping[str, Resource] | None = None,
) -> LEDDriver:
    """Select and construct a disconnected LEDDriver from configuration.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Implementation, mode, resource reference, and construction properties.
        Defaults remain ordinary inputs and are not applied here.
    resource_config : ResourceConfig or None, optional
        Referenced resource's driver identifier and connection properties.
        Required by resource-backed implementations.
    resources : mutable mapping or None, optional
        Shared resources keyed by their TOML names. The selected resource is
        created once and cached here; None creates an unshared resource.

    Returns
    -------
    LEDDriver
        Adapter selected by the explicit driver branch, without hardware I/O.

    Raises
    ------
    ValueError
        If the driver, mode, or installation properties are invalid.
    TypeError
        If the resource or construction properties are incompatible.
    """
    properties: dict[str, Any] = dict(config.properties)
    if config.driver == "rigol_dp800":
        from .adapters.dp800 import DP800LEDDriver, DP800Resource

        connection = _shared_resource(
            name, config, resource_config, resources, DP800Resource, Mode.HARDWARE
        )
        return DP800LEDDriver(name, connection, mode=config.mode, **properties)
    if config.driver == "virtual_dp800":
        from .adapters.dp800 import DP800LEDDriver, VirtualDP800Resource

        connection = _shared_resource(
            name, config, resource_config, resources, VirtualDP800Resource, Mode.VIRTUAL
        )
        return DP800LEDDriver(name, connection, mode=config.mode, **properties)
    raise ValueError(f"{name}: unknown LEDDriver driver {config.driver!r}")


def create_current_to_voltage_converter(
    name: str,
    config: InstrumentConfig,
    resource_config: ResourceConfig | None = None,
    *,
    resources: MutableMapping[str, Resource] | None = None,
) -> CurrentToVoltageConverter:
    """Select and construct a disconnected CurrentToVoltageConverter from configuration.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Implementation, mode, resource reference, and construction properties.
        Defaults remain ordinary inputs and are not applied here.
    resource_config : ResourceConfig or None, optional
        Referenced resource's driver identifier and connection properties.
        Required by resource-backed implementations.
    resources : mutable mapping or None, optional
        Shared resources keyed by their TOML names. The selected resource is
        created once and cached here; None creates an unshared resource.

    Returns
    -------
    CurrentToVoltageConverter
        Adapter selected by the explicit driver branch, without hardware I/O.

    Raises
    ------
    ValueError
        If the driver, mode, or installation properties are invalid.
    TypeError
        If the resource or construction properties are incompatible.
    """
    properties: dict[str, Any] = dict(config.properties)
    if config.driver == "keithley_2400":
        from .adapters.keithley2400 import Keithley2400Converter, Keithley2400Resource

        connection = _shared_resource(
            name,
            config,
            resource_config,
            resources,
            Keithley2400Resource,
            Mode.HARDWARE,
        )
        return Keithley2400Converter(name, connection, mode=config.mode, **properties)
    raise ValueError(
        f"{name}: unknown CurrentToVoltageConverter driver {config.driver!r}"
    )


def create_chopper(
    name: str,
    config: InstrumentConfig,
    resource_config: ResourceConfig | None = None,
    *,
    resources: MutableMapping[str, Resource] | None = None,
) -> Chopper:
    """Select and construct a disconnected Chopper from configuration.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Implementation, mode, resource reference, and construction properties.
        Defaults remain ordinary inputs and are not applied here.
    resource_config : ResourceConfig or None, optional
        Referenced resource's driver identifier and connection properties.
        Required by resource-backed implementations.
    resources : mutable mapping or None, optional
        Shared resources keyed by their TOML names. The selected resource is
        created once and cached here; None creates an unshared resource.

    Returns
    -------
    Chopper
        Adapter selected by the explicit driver branch, without hardware I/O.

    Raises
    ------
    ValueError
        If the driver, mode, or installation properties are invalid.
    TypeError
        If the resource or construction properties are incompatible.
    """
    properties: dict[str, Any] = dict(config.properties)
    if config.driver == "thorlabs_mc2000b":
        from .adapters.mc2000b import MC2000BChopper, MC2000BResource

        connection = _shared_resource(
            name, config, resource_config, resources, MC2000BResource, Mode.HARDWARE
        )
        return MC2000BChopper(name, connection, mode=config.mode, **properties)
    raise ValueError(f"{name}: unknown Chopper driver {config.driver!r}")


def create_multiplexor(
    name: str,
    config: InstrumentConfig,
    resource_config: ResourceConfig | None = None,
    *,
    resources: MutableMapping[str, Resource] | None = None,
) -> Multiplexor:
    """Select and construct a disconnected Multiplexor from configuration.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Implementation, mode, resource reference, and construction properties.
        Defaults remain ordinary inputs and are not applied here.
    resource_config : ResourceConfig or None, optional
        Referenced resource's driver identifier and connection properties.
        Required by resource-backed implementations.
    resources : mutable mapping or None, optional
        Shared resources keyed by their TOML names. The selected resource is
        created once and cached here; None creates an unshared resource.

    Returns
    -------
    Multiplexor
        Adapter selected by the explicit driver branch, without hardware I/O.

    Raises
    ------
    ValueError
        If the driver, mode, or installation properties are invalid.
    TypeError
        If the resource or construction properties are incompatible.
    """
    raise ValueError(f"{name}: unknown Multiplexor driver {config.driver!r}")
