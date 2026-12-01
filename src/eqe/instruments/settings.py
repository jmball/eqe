"""Validate and apply named settings through adapter attribute metadata.

Both the experiment and stand-alone commands, such as chopper alignment, use
these helpers, so a configured setting is checked and written the same way
wherever it is applied.
"""

from collections.abc import Mapping
from enum import Enum

from .base import Instrument


def validate_setting(instrument: Instrument, name: str, value: object) -> object:
    """Validate one setting against the adapter's metadata without writing it.

    Parameters
    ----------
    instrument : Instrument
        Adapter whose published attribute metadata describes the setting.
    name : str
        Attribute name.
    value : object
        Requested value; strings are converted for enum-typed attributes.

    Returns
    -------
    object
        The validated value, converted to the attribute's type where needed.

    Raises
    ------
    ValueError
        If the adapter does not support the setting, the value is invalid, or
        the attribute is read-only and currently holds a different value.
    TypeError
        If the value has the wrong type.
    """
    if name not in instrument.attributes:
        raise ValueError(f"{instrument.name} does not support {name}")
    info = instrument.attributes[name]
    if issubclass(info.dtype, Enum) and isinstance(value, str):
        value = info.dtype(value)
    info.validate(value)
    if not info.writable and getattr(instrument, name) != value:
        raise ValueError(f"{instrument.name}.{name} is fixed and differs from {value}")
    return value


def validate_settings(instrument: Instrument, settings: Mapping[str, object]) -> None:
    """Validate several settings without writing any of them.

    Parameters
    ----------
    instrument : Instrument
        Adapter that would receive the settings.
    settings : mapping
        Settings by attribute name.
    """
    for name, value in settings.items():
        validate_setting(instrument, name, value)


def apply_setting(instrument: Instrument, name: str, value: object) -> None:
    """Validate and write one setting, accepting an equal read-only value.

    Parameters
    ----------
    instrument : Instrument
        Connected adapter.
    name : str
        Attribute name.
    value : object
        Requested value in the attribute's documented unit.
    """
    value = validate_setting(instrument, name, value)
    if instrument.attributes[name].writable:
        setattr(instrument, name, value)


def apply_settings(instrument: Instrument, settings: Mapping[str, object]) -> None:
    """Validate and write several settings in the order given.

    Parameters
    ----------
    instrument : Instrument
        Connected adapter.
    settings : mapping
        Settings by attribute name, written in iteration order.
    """
    for name, value in settings.items():
        apply_setting(instrument, name, value)
