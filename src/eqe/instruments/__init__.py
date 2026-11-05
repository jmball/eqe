"""Configuration-driven instrument interfaces, independent of concrete drivers."""

from .acquisition import LockInAcquisition
from .assembly import Instruments, build_instruments
from .attributes import AttributeInfo, instrument_attribute
from .base import Instrument, Resource
from .config import (
    InstrumentConfig,
    Mode,
    ResourceConfig,
    SystemConfig,
    load_config,
    parse_config,
    validate_fields,
)
from .factories import (
    Registries,
    Registry,
    ResourceRegistry,
    create_chopper,
    create_led_output,
    create_lockin,
    create_monochromator,
    create_multiplexor,
    create_tia,
)
from .filters import RCFilter
from .roles import (
    TIA,
    Chopper,
    Coupling,
    InputGrounding,
    InputMode,
    LEDOutput,
    LockIn,
    Monochromator,
    Multiplexor,
    ReferenceSource,
    wavelength_position,
)
from .session import InstrumentSession

__all__ = [
    "AttributeInfo",
    "Instrument",
    "Resource",
    "instrument_attribute",
    "InstrumentConfig",
    "ResourceConfig",
    "SystemConfig",
    "Mode",
    "load_config",
    "parse_config",
    "validate_fields",
    "Registries",
    "Registry",
    "ResourceRegistry",
    "create_chopper",
    "create_led_output",
    "create_lockin",
    "create_monochromator",
    "create_multiplexor",
    "create_tia",
    "LEDOutput",
    "Chopper",
    "Coupling",
    "InputMode",
    "InputGrounding",
    "LockIn",
    "LockInAcquisition",
    "RCFilter",
    "Monochromator",
    "Multiplexor",
    "ReferenceSource",
    "TIA",
    "wavelength_position",
    "Instruments",
    "build_instruments",
    "InstrumentSession",
]
