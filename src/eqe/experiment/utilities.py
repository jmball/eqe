"""Stand-alone instrument utilities and the rest state restored after scans.

Utilities are small actions used while setting up an experiment, such as moving
the monochromator for optical alignment or running the chopper. Their inputs are
configured under the optional top-level utilities table, one table per field
with a default plus limits or choices, for example:

    [utilities.monochromator.wavelength]
    default = 550.0
    minimum = 300.0
    maximum = 1500.0

Utility defaults are also the rest state that every scan restores during
cleanup, including after failures. Fields that are not configured use safe
fallbacks: the monochromator moves to 550 nm, the chopper motor is stopped, and
the chopper frequency is left unchanged.

Callers own the instrument session. Each utility validates every value before
writing anything and applies the instrument's fixed installation settings.
"""

from collections.abc import Mapping
from math import isclose

from ..instruments.assembly import Instruments
from ..instruments.roles import Chopper, Monochromator
from ..instruments.settings import apply_settings, validate_setting, validate_settings
from .config import UTILITY_FIELDS, ExperimentConfig, _validate_value

FALLBACK_WAVELENGTH_NM = 550.0
"""Rest wavelength in nm when utilities.monochromator.wavelength is omitted."""

FALLBACK_CHOPPER_ENABLED = False
"""Rest motor state when utilities.chopper.enabled is omitted: stopped."""


def rest_wavelength(config: ExperimentConfig) -> float:
    """Return the wavelength restored after scans.

    Parameters
    ----------
    config : ExperimentConfig
        Configuration with optional utilities.

    Returns
    -------
    float
        utilities.monochromator.wavelength default in nm, or 550 nm.
    """
    setting = config.utilities.get("monochromator", {}).get("wavelength")
    return FALLBACK_WAVELENGTH_NM if setting is None else float(setting.default or 0)


def rest_chopper(config: ExperimentConfig) -> tuple[float | None, bool]:
    """Return the chopper state restored after scans.

    Parameters
    ----------
    config : ExperimentConfig
        Configuration with optional utilities.

    Returns
    -------
    tuple
        Frequency default in Hz, or None to leave the frequency unchanged, and
        whether the motor runs (default stopped).
    """
    fields = config.utilities.get("chopper", {})
    frequency = fields.get("frequency")
    enabled = fields.get("enabled")
    return (
        None if frequency is None else float(frequency.default or 0),
        FALLBACK_CHOPPER_ENABLED if enabled is None else bool(enabled.default),
    )


def resolve_utility(
    config: ExperimentConfig, name: str, values: Mapping[str, object]
) -> dict[str, object]:
    """Validate a utility's values against its configured limits.

    Omitted fields use their configured defaults, so the result always holds
    every configured field. Fields that are not configured cannot be set.

    Parameters
    ----------
    config : ExperimentConfig
        Configuration with utilities.
    name : str
        Utility name, such as monochromator or chopper.
    values : mapping
        Requested values by field name.

    Returns
    -------
    dict
        Validated values for every configured field, in configured order.

    Raises
    ------
    ValueError
        If the utility or a field is not configured, or a value violates its
        limits or choices.
    TypeError
        If a value has the wrong type.
    """
    if name not in UTILITY_FIELDS:
        raise ValueError(f"unknown utility {name!r}")
    fields = config.utilities.get(name)
    if not fields:
        raise ValueError(f"utility {name!r} is not configured")
    unknown = values.keys() - fields.keys()
    if unknown:
        raise ValueError(
            f"utility {name!r} has no configured field(s): {', '.join(sorted(unknown))}"
        )
    return {
        field_name: _validate_value(
            setting,
            values.get(field_name, setting.default),
            f"utilities.{name}.{field_name}",
        )
        for field_name, setting in fields.items()
    }


def move_monochromator(
    monochromator: Monochromator, config: ExperimentConfig, wavelength: float
) -> float:
    """Apply fixed monochromator settings and move to a wavelength.

    Parameters
    ----------
    monochromator : Monochromator
        Connected adapter.
    config : ExperimentConfig
        Configuration holding the monochromator's fixed settings.
    wavelength : float
        Requested wavelength in nm.

    Returns
    -------
    float
        Wavelength read back after the move, in nm.

    Raises
    ------
    RuntimeError
        If the read-back wavelength differs from the request.
    """
    fixed = config.instrument_settings("monochromator")
    validate_settings(monochromator, fixed)
    validate_setting(monochromator, "wavelength", wavelength)
    apply_settings(monochromator, fixed)
    monochromator.wavelength = wavelength
    actual = monochromator.wavelength
    if not isclose(actual, wavelength, rel_tol=0, abs_tol=1e-6):
        raise RuntimeError(
            f"Monochromator returned {actual} nm, requested {wavelength} nm"
        )
    return actual


def set_chopper(
    chopper: Chopper,
    config: ExperimentConfig,
    frequency: float | None,
    enabled: bool | None,
) -> None:
    """Set the chopper frequency and motor state, validating first.

    Starting the motor stops it, writes the fixed installation settings (blade
    and reference modes change only while stopped), sets the frequency, and then
    starts it, so a running chopper briefly stops. Stopping disables the motor,
    writes the fixed settings, and then sets any frequency, so the frequency is
    always checked and written for the configured blade. With enabled None, only
    the frequency is set, checked against the chopper's current settings, and
    the motor state and fixed settings are left unchanged.

    Parameters
    ----------
    chopper : Chopper
        Connected adapter.
    config : ExperimentConfig
        Configuration holding the chopper's fixed settings.
    frequency : float or None
        Frequency in Hz, or None to leave it unchanged.
    enabled : bool or None
        Run or stop the motor, or None to leave it unchanged.

    Raises
    ------
    ValueError
        If the adapter cannot start and stop the motor, or the frequency is
        outside the limits of the configured blade.
    """
    fixed = config.instrument_settings("chopper")
    info = chopper.attributes.get("enabled")
    if enabled is not None and (info is None or not info.writable):
        raise ValueError(f"{chopper.name} does not support start/stop")
    if frequency is not None:
        chopper.validate_frequency(frequency, None if enabled is None else fixed)
    if enabled is not None:
        validate_settings(chopper, fixed)
        chopper.enabled = False
        apply_settings(chopper, fixed)
    if frequency is not None and chopper.attributes["frequency"].writable:
        chopper.frequency = frequency
    if enabled:
        chopper.enabled = True


def _number(value: object, name: str) -> float:
    """Return a resolved numeric utility value as a float.

    Parameters
    ----------
    value : object
        Value from resolve_utility, which has already checked its type.
    name : str
        Field name for the error message.

    Returns
    -------
    float
        The value.

    Raises
    ------
    TypeError
        If the value is not a number, which resolve_utility prevents.
    """
    if isinstance(value, bool) or not isinstance(value, float | int):
        raise TypeError(f"internal error: utility field {name} is not a number")
    return float(value)


def run_utility(
    instruments: Instruments,
    config: ExperimentConfig,
    name: str,
    values: Mapping[str, object],
) -> dict[str, object]:
    """Validate and apply one utility to connected instruments.

    Parameters
    ----------
    instruments : Instruments
        Connected adapters including the utility's role.
    config : ExperimentConfig
        Configuration with utilities and fixed instrument settings.
    name : str
        Utility name, such as monochromator or chopper.
    values : mapping
        Requested values by field name; omitted fields use their defaults.

    Returns
    -------
    dict
        Applied values; the monochromator reports its read-back wavelength.

    Raises
    ------
    ValueError
        If the utility, its role, or a value is invalid.
    """
    resolved = resolve_utility(config, name, values)
    if name == "monochromator":
        monochromator = instruments.monochromator
        if monochromator is None:
            raise ValueError("No monochromator role is configured")
        resolved["wavelength"] = move_monochromator(
            monochromator, config, _number(resolved["wavelength"], "wavelength")
        )
        return resolved
    chopper = instruments.chopper
    if chopper is None:
        raise ValueError("No chopper role is configured")
    frequency = resolved.get("frequency")
    enabled = resolved.get("enabled")
    if enabled is not None and not isinstance(enabled, bool):
        raise TypeError("internal error: utility field enabled is not a boolean")
    set_chopper(
        chopper,
        config,
        None if frequency is None else _number(frequency, "frequency"),
        enabled,
    )
    return resolved
