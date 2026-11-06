"""Explicit per-role dispatch from TOML driver identifiers to concrete adapters.

Factories validate construction inputs without opening hardware. Adapter modules
own their native imports; resources import and instantiate drivers on connect.
Adding an implementation means adding a branch to its role and resource factory.
"""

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

ResourceT = TypeVar("ResourceT", bound=Resource)


def _require_resource(
    name: str,
    config: InstrumentConfig,
    resource: Resource | None,
    resource_type: type[ResourceT],
    mode: Mode,
) -> ResourceT:
    """Check the selected implementation's mode and borrowed connection type.

    Parameters
    ----------
    name : str
        Logical name used to qualify errors.
    config : InstrumentConfig
        Selected implementation and resource reference.
    resource : Resource or None
        Disconnected resource already constructed by assembly or the caller.
    resource_type : type
        Concrete resource required by this dispatch branch.
    mode : Mode
        Mode provided by the selected implementation.

    Returns
    -------
    Resource
        Compatible resource borrowed by the adapter.
    """
    if config.mode is not mode:
        raise ValueError(
            f"{name}: driver {config.driver!r} requires mode {mode.value!r}"
        )
    if config.resource is None:
        raise ValueError(
            f"{name}: driver {config.driver!r} requires a resource reference"
        )
    if not isinstance(resource, resource_type):
        raise TypeError(f"{name}: expected resource {resource_type.__name__}")
    return resource


def create_resource(name: str, config: ResourceConfig) -> Resource:
    """Select a concrete shared connection from its configured driver identifier.

    Parameters
    ----------
    name : str
        Logical resource name used in errors.
    config : ResourceConfig
        Driver identifier and installation connection properties. Each supported
        resource accepts resource_name and an optional connect_options table.

    Returns
    -------
    Resource
        Disconnected resource. No native driver is imported or constructed yet.

    Raises
    ------
    ValueError
        If the driver identifier or connection properties are invalid.
    TypeError
        If a connection property has the wrong type.
    """
    resource_type: type[DriverResource]
    if config.driver == "srs_sr830":
        from .adapters.sr830 import SR830Resource

        resource_type = SR830Resource
    elif config.driver == "virtual_sr830":
        from .adapters.sr830 import VirtualSR830Resource

        resource_type = VirtualSR830Resource
    elif config.driver == "acton_sp2150":
        from .adapters.sp2150 import SP2150Resource

        resource_type = SP2150Resource
    elif config.driver == "virtual_sp2150":
        from .adapters.sp2150 import VirtualSP2150Resource

        resource_type = VirtualSP2150Resource
    elif config.driver == "rigol_dp800":
        from .adapters.dp800 import DP800Resource

        resource_type = DP800Resource
    elif config.driver == "virtual_dp800":
        from .adapters.dp800 import VirtualDP800Resource

        resource_type = VirtualDP800Resource
    elif config.driver == "thorlabs_mc2000b":
        from .adapters.mc2000b import MC2000BResource

        resource_type = MC2000BResource
    elif config.driver == "keithley_2400":
        from .adapters.keithley2400 import Keithley2400Resource

        resource_type = Keithley2400Resource
    else:
        raise ValueError(f"{name}: unknown resource driver {config.driver!r}")
    validate_fields(
        config.properties, {"resource_name": str}, {"connect_options": dict}
    )
    properties: dict[str, Any] = dict(config.properties)
    if "resource_name" in properties.get("connect_options", {}):
        raise ValueError(f"{name}: connect_options must not override resource_name")
    return resource_type(**properties)


def create_lock_in_amplifier(
    name: str, config: InstrumentConfig, resource: Resource | None = None
) -> LockInAmplifier:
    """Select and construct a disconnected LockInAmplifier from configuration.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Implementation, mode, resource reference, and construction properties.
        Defaults remain ordinary inputs and are not applied here.
    resource : Resource or None, optional
        Shared resource borrowed by the selected adapter.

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

        connection = _require_resource(
            name, config, resource, SR830Resource, Mode.HARDWARE
        )
        return SR830LockInAmplifier(name, connection, mode=config.mode, **properties)
    if config.driver == "virtual_sr830":
        from .adapters.sr830 import SR830LockInAmplifier, VirtualSR830Resource

        connection = _require_resource(
            name, config, resource, VirtualSR830Resource, Mode.VIRTUAL
        )
        return SR830LockInAmplifier(name, connection, mode=config.mode, **properties)
    raise ValueError(f"{name}: unknown LockInAmplifier driver {config.driver!r}")


def create_monochromator(
    name: str, config: InstrumentConfig, resource: Resource | None = None
) -> Monochromator:
    """Select and construct a disconnected Monochromator from configuration.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Implementation, mode, resource reference, and construction properties.
        Defaults remain ordinary inputs and are not applied here.
    resource : Resource or None, optional
        Shared resource borrowed by the selected adapter.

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

        connection = _require_resource(
            name, config, resource, SP2150Resource, Mode.HARDWARE
        )
        return SP2150Monochromator(name, connection, mode=config.mode, **properties)
    if config.driver == "virtual_sp2150":
        from .adapters.sp2150 import SP2150Monochromator, VirtualSP2150Resource

        connection = _require_resource(
            name, config, resource, VirtualSP2150Resource, Mode.VIRTUAL
        )
        return SP2150Monochromator(name, connection, mode=config.mode, **properties)
    raise ValueError(f"{name}: unknown Monochromator driver {config.driver!r}")


def create_led_driver(
    name: str, config: InstrumentConfig, resource: Resource | None = None
) -> LEDDriver:
    """Select and construct a disconnected LEDDriver from configuration.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Implementation, mode, resource reference, and construction properties.
        Defaults remain ordinary inputs and are not applied here.
    resource : Resource or None, optional
        Shared resource borrowed by the selected adapter.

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

        connection = _require_resource(
            name, config, resource, DP800Resource, Mode.HARDWARE
        )
        return DP800LEDDriver(name, connection, mode=config.mode, **properties)
    if config.driver == "virtual_dp800":
        from .adapters.dp800 import DP800LEDDriver, VirtualDP800Resource

        connection = _require_resource(
            name, config, resource, VirtualDP800Resource, Mode.VIRTUAL
        )
        return DP800LEDDriver(name, connection, mode=config.mode, **properties)
    raise ValueError(f"{name}: unknown LEDDriver driver {config.driver!r}")


def create_current_to_voltage_converter(
    name: str, config: InstrumentConfig, resource: Resource | None = None
) -> CurrentToVoltageConverter:
    """Select and construct a disconnected CurrentToVoltageConverter from configuration.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Implementation, mode, resource reference, and construction properties.
        Defaults remain ordinary inputs and are not applied here.
    resource : Resource or None, optional
        Shared resource borrowed by the selected adapter.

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

        connection = _require_resource(
            name, config, resource, Keithley2400Resource, Mode.HARDWARE
        )
        return Keithley2400Converter(name, connection, mode=config.mode, **properties)
    raise ValueError(
        f"{name}: unknown CurrentToVoltageConverter driver {config.driver!r}"
    )


def create_chopper(
    name: str, config: InstrumentConfig, resource: Resource | None = None
) -> Chopper:
    """Select and construct a disconnected Chopper from configuration.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Implementation, mode, resource reference, and construction properties.
        Defaults remain ordinary inputs and are not applied here.
    resource : Resource or None, optional
        Shared resource borrowed by the selected adapter.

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

        connection = _require_resource(
            name, config, resource, MC2000BResource, Mode.HARDWARE
        )
        return MC2000BChopper(name, connection, mode=config.mode, **properties)
    raise ValueError(f"{name}: unknown Chopper driver {config.driver!r}")


def create_multiplexor(
    name: str, config: InstrumentConfig, resource: Resource | None = None
) -> Multiplexor:
    """Select and construct a disconnected Multiplexor from configuration.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Implementation, mode, resource reference, and construction properties.
        Defaults remain ordinary inputs and are not applied here.
    resource : Resource or None, optional
        Shared resource borrowed by the selected adapter.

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
