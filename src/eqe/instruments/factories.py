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
from .roles import TIA, Chopper, LEDOutput, LockIn, Monochromator, Multiplexor

AdapterT = TypeVar("AdapterT", bound=Instrument)
C = TypeVar("C")


def _dependency_error(driver: str, error: ImportError) -> ImportError:
    return ImportError(
        f"Driver {driver!r} requires an unavailable dependency "
        f"({error.name or error}); install that driver's optional packages"
    )


@dataclass(frozen=True)
class Driver(Generic[AdapterT]):
    mode: Mode
    validate: Callable[[Mapping[str, object]], Any]
    create: Callable[[str, Mode, Any, Resource | None], AdapterT]
    resource_type: type[Resource] | None
    channel: Callable[[Any], Hashable] | None


class Registry(Generic[AdapterT]):
    """Registry restricted to one instrument role; registration performs no AdapterT/O."""

    def __init__(self, instrument_type: type[AdapterT]):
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
        """Register callbacks. LED drivers sharing resources must identify channels."""
        if not name or name in self._drivers:
            raise ValueError(f"Empty or duplicate driver name: {name!r}")
        if not isinstance(mode, Mode):
            raise TypeError("Driver mode must be a Mode enum")
        if (
            issubclass(self.instrument_type, LEDOutput)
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
        """Validate properties without constructing or connecting anything."""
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
        adapter.validate_settings(config.defaults)
        return adapter


@dataclass(frozen=True)
class ResourceDriver:
    validate: Callable[[Mapping[str, object]], Any]
    create: Callable[[Any], Resource]


class ResourceRegistry:
    def __init__(self):
        self._drivers: dict[str, ResourceDriver] = {}

    def register(
        self,
        name: str,
        *,
        validate: Callable[[Mapping[str, object]], C],
        create: Callable[[C], Resource],
    ) -> None:
        if not name or name in self._drivers:
            raise ValueError(f"Empty or duplicate resource driver: {name!r}")
        self._drivers[name] = ResourceDriver(validate, create)

    def create(self, name: str, config: ResourceConfig) -> Resource:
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
    resources: ResourceRegistry = field(default_factory=ResourceRegistry)
    lockin: Registry[LockIn] = field(default_factory=lambda: Registry(LockIn))
    monochromator: Registry[Monochromator] = field(
        default_factory=lambda: Registry(Monochromator)
    )
    tia: Registry[TIA] = field(default_factory=lambda: Registry(TIA))
    chopper: Registry[Chopper] = field(default_factory=lambda: Registry(Chopper))
    multiplexor: Registry[Multiplexor] = field(
        default_factory=lambda: Registry(Multiplexor)
    )
    leds: Registry[LEDOutput] = field(default_factory=lambda: Registry(LEDOutput))


def create_lockin(
    name: str,
    config: InstrumentConfig,
    registry: Registry[LockIn],
    resource: Resource | None = None,
) -> LockIn:
    return registry.create(name, config, resource)


def create_monochromator(
    name: str,
    config: InstrumentConfig,
    registry: Registry[Monochromator],
    resource: Resource | None = None,
) -> Monochromator:
    return registry.create(name, config, resource)


def create_tia(
    name: str,
    config: InstrumentConfig,
    registry: Registry[TIA],
    resource: Resource | None = None,
) -> TIA:
    return registry.create(name, config, resource)


def create_chopper(
    name: str,
    config: InstrumentConfig,
    registry: Registry[Chopper],
    resource: Resource | None = None,
) -> Chopper:
    return registry.create(name, config, resource)


def create_led_output(
    name: str,
    config: InstrumentConfig,
    registry: Registry[LEDOutput],
    resource: Resource | None = None,
) -> LEDOutput:
    return registry.create(name, config, resource)


def create_multiplexor(
    name: str,
    config: InstrumentConfig,
    registry: Registry[Multiplexor],
    resource: Resource | None = None,
) -> Multiplexor:
    return registry.create(name, config, resource)
