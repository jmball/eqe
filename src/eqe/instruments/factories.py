"""Explicit per-role registries and disconnected factories.

Driver callbacks are the extension boundary: validators return driver-specific
configuration dataclasses, constructors receive them plus a borrowed resource.
Optional dependency imports belong inside those callbacks, never at registration.
"""

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from .base import Instrument, Resource
from .config import InstrumentConfig, Mode, ResourceConfig
from .roles import (
    Chopper,
    CurrentToVoltageConverter,
    LEDDriver,
    LockInAmplifier,
    Monochromator,
    Multiplexor,
)

AdapterT = TypeVar("AdapterT", bound=Instrument)
C = TypeVar("C")


def _dependency_error(driver: str, error: ImportError) -> ImportError:
    """Wrap an optional dependency import failure with driver context.

    Parameters
    ----------
    driver : str
        Registered driver name.
    error : ImportError
        Import failure raised by the driver callback.

    Returns
    -------
    ImportError
        A user-facing error identifying the unavailable driver dependency.
    """
    return ImportError(
        f"Driver {driver!r} requires an unavailable dependency "
        f"({error.name or error}); install that driver's optional packages"
    )


@dataclass(frozen=True)
class Driver(Generic[AdapterT]):
    """Callbacks and constraints for constructing one instrument adapter.

    Parameters
    ----------
    mode : Mode
        Mode the driver constructs.
    validate : Callable
        Validate configured properties and return driver-specific settings.
    create : Callable
        Construct an adapter from its identity, mode, validated properties,
        and optional borrowed resource.
    resource_type : type[Resource] or None
        Required resource class, or None when no resource is accepted.
    channel : Callable or None
        Return a hashable channel identity for shared LED resources.
    """

    mode: Mode
    validate: Callable[[Mapping[str, object]], Any]
    create: Callable[[str, Mode, Any, Resource | None], AdapterT]
    resource_type: type[Resource] | None
    channel: Callable[[Any], Hashable] | None


class Registry(Generic[AdapterT]):
    """Map driver names to validators and adapter constructors for one role.

    Register implementations explicitly in Python. Each entry declares its mode,
    accepted resource type, property validator, and adapter constructor. A role
    factory uses this mapping to select the implementation named in configuration
    and check that the result fulfils the expected role, such as Monochromator.

    Registering an entry does not construct or connect an instrument. Creating an
    adapter validates its installation properties. Defaults remain ordinary input
    data; connection and setting assignments belong to the caller or session.
    """

    def __init__(self, instrument_type: type[AdapterT]):
        """Create an empty registry for one adapter role.

        Parameters
        ----------
        instrument_type : type
            Adapter base class that constructors registered here must return.
        """
        self.instrument_type = instrument_type
        self._drivers: dict[str, Driver[AdapterT]] = {}

    def register(
        self,
        name: str,
        *,
        mode: Mode,
        validate: Callable[[Mapping[str, object]], C],
        create: Callable[[str, Mode, C, Resource | None], AdapterT],
        resource_type: type[Resource] | None = None,
        channel: Callable[[C], Hashable] | None = None,
    ) -> None:
        """Register callbacks without constructing an adapter or opening I/O.

        Parameters
        ----------
        name : str
            Unique, non-empty driver name.
        mode : Mode
            Mode provided by this driver.
        validate : Callable
            Validate properties and return the driver's configuration object.
        create : Callable
            Construct an adapter using the name, mode, validated properties,
            and optional borrowed resource.
        resource_type : type[Resource] or None, optional
            Resource class required by this driver, if any.
        channel : Callable or None, optional
            For an LED driver with a resource, return the identity used to detect
            duplicate channels on that resource.

        Raises
        ------
        ValueError
            If the name is empty or duplicated, or a resource-backed LED driver
            has no channel callback.
        TypeError
            If mode is not a Mode.
        """
        if not name or name in self._drivers:
            raise ValueError(f"Empty or duplicate driver name: {name!r}")
        if not isinstance(mode, Mode):
            raise TypeError("Driver mode must be a Mode enum")
        if (
            issubclass(self.instrument_type, LEDDriver)
            and resource_type
            and channel is None
        ):
            raise ValueError(
                "LED resource drivers must declare a channel identity callback"
            )
        self._drivers[name] = Driver(mode, validate, create, resource_type, channel)

    def prepare(
        self, name: str, config: InstrumentConfig
    ) -> tuple[Driver[AdapterT], Any]:
        """Resolve a driver and validate its properties without creating hardware.

        Parameters
        ----------
        name : str
            Logical instrument name, used to qualify validation errors.
        config : InstrumentConfig
            Driver, mode, resource reference, and properties to validate.

        Returns
        -------
        tuple[Driver[AdapterT], Any]
            The selected driver and its validated driver-specific properties.

        Raises
        ------
        ValueError
            If the driver is unknown, mode differs, or resource requirements do
            not match the configuration.
        TypeError
            If property validation rejects a value's type.
        ImportError
            If an optional dependency required by the driver is unavailable.
        """
        if config.driver not in self._drivers:
            raise ValueError(
                f"{name}: unknown {self.instrument_type.__name__} driver {config.driver!r}"
            )
        driver = self._drivers[config.driver]
        if config.mode is not driver.mode:
            raise ValueError(
                f"{name}: configured mode differs from driver mode {driver.mode.value}"
            )
        if (config.resource is None) != (driver.resource_type is None):
            raise ValueError(
                f"{name}: resource reference does not match driver requirements"
            )
        try:
            properties = driver.validate(config.properties)
        except ImportError as error:
            raise _dependency_error(config.driver, error) from error
        except (TypeError, ValueError) as error:
            raise type(error)(f"{name}.properties: {error}") from error
        return driver, properties

    def create(
        self, name: str, config: InstrumentConfig, resource: Resource | None = None
    ) -> AdapterT:
        """Validate configuration and construct a disconnected adapter.

        Parameters
        ----------
        name : str
            Logical instrument name.
        config : InstrumentConfig
            Instrument configuration to validate and construct.
        resource : Resource or None, optional
            Already-created resource borrowed by the adapter.

        Returns
        -------
        AdapterT
            Validated adapter; construction does not connect it or apply settings.

        Raises
        ------
        ValueError
            If driver selection or configuration validation fails.
        TypeError
            If the resource or returned adapter has the wrong type.
        ImportError
            If a driver dependency is unavailable.
        """
        driver, properties = self.prepare(name, config)
        return self.construct(name, config, driver, properties, resource)

    def construct(
        self,
        name: str,
        config: InstrumentConfig,
        driver: Driver[AdapterT],
        properties: Any,
        resource: Resource | None,
    ) -> AdapterT:
        """Construct an adapter from previously prepared driver properties.

        Parameters
        ----------
        name : str
            Logical instrument name.
        config : InstrumentConfig
            Source configuration; its mode and defaults are checked.
        driver : Driver[AdapterT]
            Selected driver callbacks and resource constraints.
        properties : Any
            Result returned by the driver's validator.
        resource : Resource or None
            Resource borrowed by the adapter, when required.

        Returns
        -------
        AdapterT
            Disconnected adapter with validated installation properties. Defaults
            are ordinary inputs, neither checked against hardware nor applied.

        Raises
        ------
        TypeError
            If resource type or adapter type is invalid.
        ValueError
            If the returned adapter identity or mode is inconsistent.
        ImportError
            If an optional driver dependency is unavailable.
        """
        if driver.resource_type is None:
            if resource is not None:
                raise TypeError(f"{name}: driver does not accept a resource")
        elif not isinstance(resource, driver.resource_type):
            raise TypeError(
                f"{name}: expected resource {driver.resource_type.__name__}"
            )
        try:
            adapter = driver.create(name, config.mode, properties, resource)
        except ImportError as error:
            raise _dependency_error(config.driver, error) from error
        if not isinstance(adapter, self.instrument_type):
            raise TypeError(
                f"{name}: constructor did not return {self.instrument_type.__name__}"
            )
        if adapter.name != name or adapter.mode is not config.mode:
            raise ValueError(
                f"{name}: constructor returned inconsistent identity or mode"
            )
        return adapter


@dataclass(frozen=True)
class ResourceDriver:
    """Callbacks for validating and constructing one shared resource.

    Parameters
    ----------
    validate : Callable
        Validate resource properties and return driver-specific settings.
    create : Callable
        Create a resource from validated settings.
    """

    validate: Callable[[Mapping[str, object]], Any]
    create: Callable[[Any], Resource]


class ResourceRegistry:
    """Map resource driver names to validators and resource constructors.

    Assembly uses this registry to create the physical instrument or controller
    wrappers referenced by logical adapters. Each registered validator converts
    installation properties into driver-specific configuration, which its
    constructor uses to create a disconnected Resource.

    This registry does not open connections or track sharing. Assembly creates
    each selected named resource once, and the session manages its connection.
    """

    def __init__(self):
        """Create an empty resource registry."""
        self._drivers: dict[str, ResourceDriver] = {}

    def register(
        self,
        name: str,
        *,
        validate: Callable[[Mapping[str, object]], C],
        create: Callable[[C], Resource],
    ) -> None:
        """Register resource validation and construction callbacks.

        Parameters
        ----------
        name : str
            Unique, non-empty resource driver name.
        validate : Callable
            Validate configuration properties.
        create : Callable
            Construct the resource from validated properties.

        Raises
        ------
        ValueError
            If name is empty or already registered.
        """
        if not name or name in self._drivers:
            raise ValueError(f"Empty or duplicate resource driver: {name!r}")
        self._drivers[name] = ResourceDriver(validate, create)

    def create(self, name: str, config: ResourceConfig) -> Resource:
        """Validate and construct a shared resource.

        Parameters
        ----------
        name : str
            Logical resource name, used in errors.
        config : ResourceConfig
            Driver name and properties.

        Returns
        -------
        Resource
            Resource returned by the driver. Connection is managed separately.

        Raises
        ------
        ValueError
            If the driver is unknown or properties are invalid.
        TypeError
            If properties or the returned object have invalid types.
        ImportError
            If an optional dependency required by the driver is unavailable.
        """
        if config.driver not in self._drivers:
            raise ValueError(f"{name}: unknown resource driver {config.driver!r}")
        driver = self._drivers[config.driver]
        try:
            properties = driver.validate(config.properties)
            resource = driver.create(properties)
        except ImportError as error:
            raise _dependency_error(config.driver, error) from error
        except (TypeError, ValueError) as error:
            raise type(error)(f"{name}.properties: {error}") from error
        if not isinstance(resource, Resource):
            raise TypeError(f"{name}: constructor did not return Resource")
        return resource


@dataclass
class Registries:
    """Group the separate driver registries used to assemble an instrument setup.

    Each field holds the registry for one role or for shared physical resources.
    Populate these explicitly in Python before passing the collection to
    build_instruments(). A new collection has empty registries; it does not
    automatically register or import hardware, virtual, or disabled drivers.

    Parameters
    ----------
    resources : ResourceRegistry, optional
        Registry for shared resources.
    lock_in_amplifier : Registry, optional
        Lock-in adapter registry.
    monochromator : Registry, optional
        Monochromator adapter registry.
    current_to_voltage_converter : Registry, optional
        Current-to-voltage converter adapter registry.
    chopper : Registry, optional
        Chopper adapter registry.
    multiplexor : Registry, optional
        Multiplexor adapter registry.
    led_drivers : Registry, optional
        LED output adapter registry.
    """

    resources: ResourceRegistry = field(default_factory=ResourceRegistry)
    lock_in_amplifier: Registry[LockInAmplifier] = field(
        default_factory=lambda: Registry(LockInAmplifier)
    )
    monochromator: Registry[Monochromator] = field(
        default_factory=lambda: Registry(Monochromator)
    )
    current_to_voltage_converter: Registry[CurrentToVoltageConverter] = field(
        default_factory=lambda: Registry(CurrentToVoltageConverter)
    )
    chopper: Registry[Chopper] = field(default_factory=lambda: Registry(Chopper))
    multiplexor: Registry[Multiplexor] = field(
        default_factory=lambda: Registry(Multiplexor)
    )
    led_drivers: Registry[LEDDriver] = field(
        default_factory=lambda: Registry(LEDDriver)
    )


def create_lock_in_amplifier(
    name: str,
    config: InstrumentConfig,
    registry: Registry[LockInAmplifier],
    resource: Resource | None = None,
) -> LockInAmplifier:
    """Create a lock-in adapter through its role registry.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Instrument driver configuration.
    registry : Registry[LockInAmplifier]
        Registry containing the configured driver.
    resource : Resource or None, optional
        Borrowed resource required by the driver, if any.

    Returns
    -------
    LockInAmplifier
        Disconnected adapter with validated installation properties; defaults are unapplied inputs.
    """
    return registry.create(name, config, resource)


def create_monochromator(
    name: str,
    config: InstrumentConfig,
    registry: Registry[Monochromator],
    resource: Resource | None = None,
) -> Monochromator:
    """Create a monochromator adapter through its role registry.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Instrument driver configuration.
    registry : Registry[Monochromator]
        Registry containing the configured driver.
    resource : Resource or None, optional
        Borrowed resource required by the driver, if any.

    Returns
    -------
    Monochromator
        Disconnected adapter with validated installation properties; defaults are unapplied inputs.
    """
    return registry.create(name, config, resource)


def create_current_to_voltage_converter(
    name: str,
    config: InstrumentConfig,
    registry: Registry[CurrentToVoltageConverter],
    resource: Resource | None = None,
) -> CurrentToVoltageConverter:
    """Create a current-to-voltage converter adapter through its role registry.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Instrument driver configuration.
    registry : Registry[CurrentToVoltageConverter]
        Registry containing the configured driver.
    resource : Resource or None, optional
        Borrowed resource required by the driver, if any.

    Returns
    -------
    CurrentToVoltageConverter
        Disconnected adapter with validated installation properties; defaults are unapplied inputs.
    """
    return registry.create(name, config, resource)


def create_chopper(
    name: str,
    config: InstrumentConfig,
    registry: Registry[Chopper],
    resource: Resource | None = None,
) -> Chopper:
    """Create a chopper adapter through its role registry.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Instrument driver configuration.
    registry : Registry[Chopper]
        Registry containing the configured driver.
    resource : Resource or None, optional
        Borrowed resource required by the driver, if any.

    Returns
    -------
    Chopper
        Disconnected adapter with validated installation properties; defaults are unapplied inputs.
    """
    return registry.create(name, config, resource)


def create_led_driver(
    name: str,
    config: InstrumentConfig,
    registry: Registry[LEDDriver],
    resource: Resource | None = None,
) -> LEDDriver:
    """Create an LED output adapter through its role registry.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Instrument driver configuration.
    registry : Registry[LEDDriver]
        Registry containing the configured driver.
    resource : Resource or None, optional
        Borrowed resource required by the driver, if any.

    Returns
    -------
    LEDDriver
        Disconnected adapter with validated installation properties; defaults are unapplied inputs.
    """
    return registry.create(name, config, resource)


def create_multiplexor(
    name: str,
    config: InstrumentConfig,
    registry: Registry[Multiplexor],
    resource: Resource | None = None,
) -> Multiplexor:
    """Create a multiplexor adapter through its role registry.

    Parameters
    ----------
    name : str
        Logical instrument name.
    config : InstrumentConfig
        Instrument driver configuration.
    registry : Registry[Multiplexor]
        Registry containing the configured driver.
    resource : Resource or None, optional
        Borrowed resource required by the driver, if any.

    Returns
    -------
    Multiplexor
        Disconnected adapter with validated installation properties; defaults are unapplied inputs.
    """
    return registry.create(name, config, resource)
