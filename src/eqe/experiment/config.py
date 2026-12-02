"""Experiment configuration and request validation models."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

from eqe.configuration import load_toml
from eqe.instruments.config import Mode, SystemConfig, parse_config
from eqe.instruments.lock import InstrumentLock, default_lock_path

INSTRUMENT_LOCK_VARIABLE = "EQE_INSTRUMENT_LOCK"
"""Environment variable overriding the default instrument lock file."""


@dataclass(frozen=True)
class FieldDescriptor:
    """Describe one configurable runtime field for parsing and user interfaces.

    Parameters
    ----------
    key : str
        Request key used by ScanRequest.settings and RequestCheck errors, or
        the field name for utilities.
    label : str
        Short human-readable name.
    unit : str, optional
        Unit of values, such as s, Hz, V, A, or nm; empty when unitless.
    kind : type, optional
        Value type: float (default), int, or bool.
    required : bool, optional
        Whether configuration must provide the field; default True.
    """

    key: str
    label: str
    unit: str = ""
    kind: type = float
    required: bool = True


# Accepted experiment.settings groups and fields, in display order. The parser
# accepts exactly these, and user interfaces are generated from them. LED
# drivers are a separate group of per-instrument current settings.
SETTING_GROUPS: Mapping[str, str] = MappingProxyType(
    {
        "lock_in_amplifier": "Lock-in amplifier",
        "current_to_voltage_converter": "Current-to-voltage converter",
        "monochromator": "Monochromator",
        "chopper": "Chopper",
        "led_drivers": "LED drivers",
    }
)
SETTING_FIELDS: Mapping[str, Mapping[str, FieldDescriptor]] = MappingProxyType(
    {
        "lock_in_amplifier": MappingProxyType(
            {
                "time_constant": FieldDescriptor("time_constant", "Time constant", "s"),
                "filter_order": FieldDescriptor(
                    "filter_order", "Filter order", kind=int
                ),
                "sample_rate": FieldDescriptor("sample_rate", "Sample rate", "Hz"),
                "duration": FieldDescriptor("duration", "Record duration", "s"),
                "auto_settle": FieldDescriptor(
                    "auto_settle", "Automatic settling", kind=bool, required=False
                ),
                "settling_time_constants": FieldDescriptor(
                    "settling_time_constants",
                    "Manual settling",
                    "time constants",
                    required=False,
                ),
            }
        ),
        "current_to_voltage_converter": MappingProxyType(
            {
                "bias": FieldDescriptor("bias", "Bias", "V"),
                "current_compliance": FieldDescriptor(
                    "current_compliance", "Current compliance", "A", required=False
                ),
            }
        ),
        "monochromator": MappingProxyType(
            {
                "start_nm": FieldDescriptor("start_nm", "Start wavelength", "nm"),
                "stop_nm": FieldDescriptor("stop_nm", "Stop wavelength", "nm"),
                "step_nm": FieldDescriptor("step_nm", "Wavelength step", "nm"),
            }
        ),
        "chopper": MappingProxyType(
            {"frequency": FieldDescriptor("chopper_frequency", "Frequency", "Hz")}
        ),
    }
)
LED_CURRENT_FIELD = FieldDescriptor("current", "Current", "A")
"""Descriptor of each experiment.settings.led_drivers.NAME.current field."""

# Utilities and their fields, in display order. A utility name is the role it
# controls; utilities.NAME.FIELD tables hold a default plus limits or choices.
UTILITY_GROUPS: Mapping[str, str] = MappingProxyType(
    {"monochromator": "Monochromator", "chopper": "Chopper"}
)
UTILITY_FIELDS: Mapping[str, Mapping[str, FieldDescriptor]] = MappingProxyType(
    {
        "monochromator": MappingProxyType(
            {"wavelength": FieldDescriptor("wavelength", "Wavelength", "nm")}
        ),
        "chopper": MappingProxyType(
            {
                "frequency": FieldDescriptor("frequency", "Frequency", "Hz"),
                "enabled": FieldDescriptor("enabled", "Motor running", kind=bool),
            }
        ),
    }
)

# Names that become path components: sample names, user names, and experiment
# IDs. Portable across operating systems, without spaces or hidden names.
_NAME_PATTERN = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,63}")
NAME_PATTERN = _NAME_PATTERN.pattern
"""Regular expression a whole sample, user, or experiment name must match."""


@dataclass(frozen=True)
class Setting:
    """Allowed runtime values and default for one numeric or boolean setting.

    Parameters
    ----------
    default : float, int, or bool
        Value used when a request does not provide an override.
    minimum, maximum : float, int, or None, optional
        Inclusive numeric limits. Both are omitted for boolean settings.
    choices : tuple of object, optional
        Additional allowed values, applied after numeric bounds.
    """

    default: float | int | bool | None
    minimum: float | int | None = None
    maximum: float | int | None = None
    choices: tuple[object, ...] = ()


@dataclass(frozen=True)
class ReferenceDetector:
    """Identify a calibrated reference device independently of its mounting slot.

    Parameters
    ----------
    sample_name : str
        Name of the physical sample containing the reference device.
    device_number : int
        One-based device number within that sample.
    calibration_file : pathlib.Path
        Resolved fractional EQE calibration CSV.
    """

    sample_name: str
    device_number: int
    calibration_file: Path


@dataclass(frozen=True)
class ReferenceInterval:
    """Inclusive wavelength range assigned to a reference detector.

    Parameters
    ----------
    start_nm, stop_nm : float
        Inclusive lower and upper wavelengths in nanometres.
    reference_detector : str
        Name of a configured reference detector.
    """

    start_nm: float
    stop_nm: float
    reference_detector: str


@dataclass(frozen=True)
class LEDDriverSettings:
    """Runtime current setting for one LED.

    Fixed voltage and protection limits are installation settings of the LED
    instrument itself (instruments.NAME.settings).

    Parameters
    ----------
    current : Setting
        Default and allowed current range in amperes.
    """

    current: Setting


@dataclass(frozen=True)
class ExperimentConfig:
    """Installation configuration and runtime defaults for experiments.

    Parameters
    ----------
    system : SystemConfig
        Instrument resources, instruments, and role selections.
    source : pathlib.Path
        Resolved source TOML file path.
    output_directories : tuple of pathlib.Path
        Resolved save locations in priority order; the first is the primary.
        Every scan is mirrored beneath ROOT/USER_NAME/EXPERIMENT_ID at each
        reachable location, and EQE scans use reference scans only from their
        own experiment directory at those locations.
    reference_detectors : Mapping[str, ReferenceDetector]
        Named detector calibration files.
    intervals : tuple of ReferenceInterval
        Ordered wavelength intervals used to select detectors.
    limits : Mapping[str, Setting]
        Runtime defaults, ranges, and choices, including the optional converter
        current_compliance in amperes.
    led_drivers : Mapping[str, LEDDriverSettings]
        LED runtime current settings by instrument name.
    device_slots : Mapping[str, tuple of int]
        Mounting-slot keys and the device numbers available in each, from the
        required device selector's mapping, in configured slot order.
    write_timeout : float, optional
        Seconds to wait for a save location to answer a probe, read, or write
        before it is dropped for the rest of the scan; default 10.
    utilities : Mapping[str, Mapping[str, Setting]], optional
        Configured utility inputs by utility and field name, in TOML order, from
        the optional top-level utilities table. Defaults also define the state
        restored after every scan; see eqe.experiment.utilities for fallbacks.
    resolved_configuration : Mapping[str, object], optional
        Snapshot of the merged TOML data used for this run.
    configuration_text : Mapping[Path, str], optional
        Original source text, including base configurations, captured during load.
    instrument_lock : pathlib.Path or None, optional
        Lock file from experiment.instrument_lock; None uses the
        EQE_INSTRUMENT_LOCK environment variable or the machine-wide default.

    Notes
    -----
    Every experiment setting can vary between runs. Fixed installation settings
    belong to instruments (system.instruments[NAME].settings) and fixed
    installation properties to adapters. Utility defaults, such as the
    monochromator wavelength used for alignment, belong to utilities.
    """

    system: SystemConfig
    source: Path
    output_directories: tuple[Path, ...]
    reference_detectors: Mapping[str, ReferenceDetector]
    intervals: tuple[ReferenceInterval, ...]
    limits: Mapping[str, Setting]
    led_drivers: Mapping[str, LEDDriverSettings]
    device_slots: Mapping[str, tuple[int, ...]]
    write_timeout: float = 10.0
    utilities: Mapping[str, Mapping[str, Setting]] = field(default_factory=dict)
    resolved_configuration: Mapping[str, object] = field(default_factory=dict)
    configuration_text: Mapping[Path, str] = field(default_factory=dict)
    instrument_lock: Path | None = None

    @property
    def uses_hardware(self) -> bool:
        """Report whether any instrument is configured in hardware mode.

        Returns
        -------
        bool
            True when the configuration can drive physical instruments.
        """
        return any(
            instrument.mode is Mode.HARDWARE
            for instrument in self.system.instruments.values()
        )

    def lock_path(self) -> Path:
        """Return the instrument lock file for this installation.

        Returns
        -------
        pathlib.Path
            experiment.instrument_lock, else the EQE_INSTRUMENT_LOCK
            environment variable, else the machine-wide default.
        """
        if self.instrument_lock is not None:
            return self.instrument_lock
        override = os.environ.get(INSTRUMENT_LOCK_VARIABLE)
        return Path(override) if override else default_lock_path()

    def lock(self, program: str, url: str | None = None) -> InstrumentLock | None:
        """Return the lock to hold while using this installation's instruments.

        Parameters
        ----------
        program : str
            Name recorded for other users, such as eqe-server.
        url : str or None, optional
            Address recorded for other users.

        Returns
        -------
        InstrumentLock or None
            An unacquired lock, or None for an all-virtual configuration,
            which cannot interfere with physical instruments.
        """
        if not self.uses_hardware:
            return None
        return InstrumentLock(self.lock_path(), program=program, url=url)

    def instrument_settings(self, role: str) -> Mapping[str, object]:
        """Return the fixed settings of the instrument assigned to a role.

        Parameters
        ----------
        role : str
            Singular role name, such as chopper, or an LED instrument name.

        Returns
        -------
        Mapping[str, object]
            Configured settings in application order; empty when the role is
            unassigned or its instrument configures none.
        """
        name = self.system.roles.get(role, role)
        instrument = self.system.instruments.get(name)
        return MappingProxyType({}) if instrument is None else instrument.settings


@dataclass(frozen=True)
class Device:
    """Identify one device on a named sample and its location for this measurement.

    Parameters
    ----------
    sample_name : str
        Physical sample name, shared by all devices on that sample.
    device_number : int
        One-based number relative to that sample.
    slot : str
        Mounting slot A..Z. Every installation has a device selector mapping,
        including directly wired ones, so every device names its slot.
    """

    sample_name: str
    device_number: int
    slot: str

    @property
    def identity(self) -> tuple[str, int]:
        """Read the device identity without its temporary mounting location.

        Returns
        -------
        tuple of str and int
            Sample name and relative device number.
        """
        return self.sample_name, self.device_number

    @property
    def identifier(self) -> str:
        """Read the filename component distinguishing devices on the same sample.

        Returns
        -------
        str
            Sample name followed by device_N, where N is the relative number.
        """
        return f"{self.sample_name}_device_{self.device_number}"


@dataclass(frozen=True)
class ScanRequest:
    """Ordered devices and optional overrides for one experiment invocation.

    Parameters
    ----------
    devices : tuple of Device
        Devices in scan order.
    user_name : str
        Operator name. Recorded in metadata and used as the first path
        component beneath each configured save location.
    experiment_id : str
        Experiment identifier beneath the user's directory. EQE scans use only
        reference scans saved in the same user/experiment directory.
    settings : Mapping[str, object], optional
        Runtime setting overrides; omitted values use configuration defaults.
    led_currents : Mapping[str, float], optional
        LED current overrides in amperes.
    """

    devices: tuple[Device, ...]
    user_name: str
    experiment_id: str
    settings: Mapping[str, object] = field(default_factory=dict)
    led_currents: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedRequest:
    """Validated values ready for a scan, with no instrument operations.

    Parameters
    ----------
    devices : tuple of Device
        Validated ordered devices.
    experiment_path : pathlib.Path
        Relative USER_NAME/EXPERIMENT_ID path beneath every save location. Each
        scan is saved in its own subdirectory, and references are found only
        here.
    settings : Mapping[str, float, int, or bool]
        Resolved runtime setting values.
    led_currents : Mapping[str, float]
        Resolved LED currents in amperes.
    wavelengths : tuple of float
        Increasing scan wavelengths in nanometres.
    """

    devices: tuple[Device, ...]
    experiment_path: Path
    settings: Mapping[str, float | int | bool | None]
    led_currents: Mapping[str, float]
    wavelengths: tuple[float, ...]


def validate_name(value: object, field_name: str = "name") -> str:
    """Validate a name used as a saved path component.

    Sample names, user names, and experiment IDs all become directory or file
    name components. They must be 1 to 64 characters from A-Z, a-z, 0-9, ".",
    "_", and "-", and must not start with ".". This set is portable across
    operating systems and excludes spaces, separators, and hidden names.

    Parameters
    ----------
    value : object
        Requested name.
    field_name : str, optional
        Field label included in errors.

    Returns
    -------
    str
        The validated name, unchanged.

    Raises
    ------
    TypeError
        If value is not a string.
    ValueError
        If value is empty, too long, starts with ".", or has other characters.
    """
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if _NAME_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"invalid {field_name} {value!r}: use 1-64 characters from A-Z, a-z, "
            "0-9, '.', '_', and '-', not starting with '.'"
        )
    return value


def _sample_name(value: object) -> str:
    """Validate a physical sample name used in saved device filenames.

    Parameters
    ----------
    value : object
        Requested sample name.

    Returns
    -------
    str
        Validated sample name; see validate_name for the allowed characters.
    """
    return validate_name(value, "sample_name")


def _device_number(value: object) -> int:
    """Validate a one-based device number relative to a physical sample.

    Parameters
    ----------
    value : object
        Requested device number.

    Returns
    -------
    int
        Positive integer; booleans are rejected.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("device_number must be a positive integer")
    return value


def _table(value: object, name: str) -> Mapping[str, object]:
    """Validate a string-keyed table.

    Parameters
    ----------
    value : object
        Candidate parsed TOML value.
    name : str
        Field label included in errors.

    Returns
    -------
    Mapping[str, object]
        Validated mapping.
    """
    if not isinstance(value, Mapping) or any(not isinstance(k, str) for k in value):
        raise TypeError(f"{name} must be a string-keyed table")
    return value


def _finite(value: object, name: str) -> float:
    """Convert a numeric scalar to a finite float.

    Parameters
    ----------
    value : object
        Candidate scalar; booleans are rejected.
    name : str
        Field label included in errors.

    Returns
    -------
    float
        Finite converted value.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _path(base: Path, value: object, name: str) -> Path:
    """Resolve a configured path against its TOML directory.

    Parameters
    ----------
    base : pathlib.Path
        Parent directory for relative paths.
    value : object
        Nonempty path string.
    name : str
        Field label included in errors.

    Returns
    -------
    pathlib.Path
        Absolute normalized path.
    """
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a nonempty path string")
    path = Path(value)
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _setting(raw: object, name: str, *, allow_default: bool = False) -> Setting:
    """Parse a setting table and validate its default against its limits.

    Parameters
    ----------
    raw : object
        Table with default, optional bounds, and optional choices.
    name : str
        Setting name used in validation errors.
    allow_default : bool, optional
        Allow an omitted default: zero for LED current, or None for settling
        to represent the adapter recommendation.

    Returns
    -------
    Setting
        Validated setting model.
    """
    table = _table(raw, name)
    allowed = {"default", "minimum", "maximum", "choices"}
    if table.keys() - allowed or ("default" not in table and not allow_default):
        raise ValueError(
            f"{name} requires default and accepts minimum, maximum, choices"
        )
    default = table.get(
        "default", None if name.endswith("settling_time_constants") else 0
    )
    minimum = (
        _finite(table["minimum"], f"{name}.minimum") if "minimum" in table else None
    )
    maximum = (
        _finite(table["maximum"], f"{name}.maximum") if "maximum" in table else None
    )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(f"{name}.minimum exceeds maximum")
    choices_raw = table.get("choices", ())
    if not isinstance(choices_raw, list | tuple):
        raise TypeError(f"{name}.choices must be an array")
    choices = tuple(choices_raw)
    for choice in choices:
        if name == "settings.auto_settle":
            if not isinstance(choice, bool):
                raise TypeError(f"{name}.choices must contain booleans")
        else:
            _finite(choice, f"{name}.choices")
    if default is None and allow_default:
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(f"{name}.minimum exceeds maximum")
        return Setting(None, minimum, maximum, choices)
    if isinstance(default, bool):
        if name != "settings.auto_settle":
            raise TypeError(f"{name}.default must be numeric, not boolean")
        if minimum is not None or maximum is not None:
            raise TypeError(f"{name} boolean setting cannot have numeric bounds")
    else:
        if name == "settings.auto_settle":
            raise TypeError("settings.auto_settle.default must be a boolean")
        if name == "settings.filter_order" and (
            isinstance(default, bool) or not isinstance(default, int)
        ):
            raise TypeError("settings.filter_order.default must be an integer")
        default = _finite(default, f"{name}.default")
        if name == "settings.filter_order":
            default = int(default)
    setting = Setting(default, minimum, maximum, choices)
    _validate_value(setting, default, name)
    return setting


def _validate_value(setting: Setting, value: object, name: str) -> float | int | bool:
    """Check one request value against its setting model.

    Parameters
    ----------
    setting : Setting
        Default and constraints to apply.
    value : object
        Candidate request value.
    name : str
        Setting name used in errors; filter_order must be an integer.

    Returns
    -------
    float, int, or bool
        Normalized validated value.
    """
    if isinstance(setting.default, bool):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be bool")
        normalized: float | int | bool = value
    else:
        normalized = _finite(value, name)
        if name == "filter_order":
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError("filter_order must be an integer")
            normalized = value
    if setting.minimum is not None and normalized < setting.minimum:
        raise ValueError(f"{name} is below minimum {setting.minimum}")
    if setting.maximum is not None and normalized > setting.maximum:
        raise ValueError(f"{name} is above maximum {setting.maximum}")
    if setting.choices and normalized not in setting.choices:
        raise ValueError(f"{name} must be one of {setting.choices}")
    return normalized


def _utilities(
    value: object, system: SystemConfig
) -> Mapping[str, Mapping[str, Setting]]:
    """Parse optional utility inputs, each with a default and limits.

    Parameters
    ----------
    value : object
        The top-level utilities table, or an empty table when omitted.
    system : SystemConfig
        Parsed instruments, used to require the role each utility controls.

    Returns
    -------
    Mapping
        Immutable settings by utility name and field name, in TOML order.

    Raises
    ------
    ValueError
        If a utility or field is unknown, its role is not configured, or a
        default lies outside its limits.
    TypeError
        If a value has the wrong type.
    """
    utilities: dict[str, Mapping[str, Setting]] = {}
    for name, raw in _table(value, "utilities").items():
        if name not in UTILITY_FIELDS:
            raise ValueError(
                f"unknown utility {name!r}; supported: {', '.join(UTILITY_FIELDS)}"
            )
        if name not in system.roles:
            raise ValueError(f"utilities.{name} requires a configured {name}")
        fields: dict[str, Setting] = {}
        for field_name, entry in _table(raw, f"utilities.{name}").items():
            descriptor = UTILITY_FIELDS[name].get(field_name)
            label = f"utilities.{name}.{field_name}"
            if descriptor is None:
                raise ValueError(
                    f"unknown {label}; supported: " + ", ".join(UTILITY_FIELDS[name])
                )
            if descriptor.kind is bool:
                table = _table(entry, label)
                if table.keys() != {"default"} or not isinstance(
                    table["default"], bool
                ):
                    raise TypeError(f"{label} requires only a boolean default")
                fields[field_name] = Setting(table["default"], choices=(True, False))
            else:
                fields[field_name] = _setting(entry, label)
        utilities[name] = MappingProxyType(fields)
    return MappingProxyType(utilities)


def _output_directories(base: Path, value: object) -> tuple[Path, ...]:
    """Resolve the ordered save locations.

    Parameters
    ----------
    base : pathlib.Path
        Directory of the leaf TOML file, for relative paths.
    value : object
        Nonempty array of path strings, primary location first.

    Returns
    -------
    tuple of pathlib.Path
        Absolute, normalized locations in configured order.

    Raises
    ------
    TypeError
        If value is not an array of strings.
    ValueError
        If the array is empty, or a location repeats or contains another.
        Nested locations would make reference lookup find one scan twice.
    """
    name = "experiment.output_directories"
    if not isinstance(value, list) or not value:
        raise TypeError(f"{name} must be a nonempty array of path strings")
    roots = tuple(_path(base, item, name) for item in value)
    for index, root in enumerate(roots):
        for other in roots[index + 1 :]:
            if root == other or root in other.parents or other in root.parents:
                raise ValueError(
                    f"{name} entries must be distinct and not nested: "
                    f"{root} and {other}"
                )
    return roots


def _device_slots(system: SystemConfig) -> Mapping[str, tuple[int, ...]]:
    """Read available mounting slots and device numbers from the selector mapping.

    Every experiment installation needs a device selector. Directly wired
    installations use the resource-free "direct" selector, whose mapping lists
    device numbers per slot; switching selectors map each device number to a
    physical route. Only slot keys and device numbers are read here; adapters
    validate their own route formats when constructed.

    Parameters
    ----------
    system : SystemConfig
        Parsed instruments and derived roles.

    Returns
    -------
    Mapping[str, tuple of int]
        Slot keys, in configured order, to sorted device numbers.

    Raises
    ------
    ValueError
        If no device selector is configured or its mapping is invalid.
    TypeError
        If the mapping has the wrong structure.
    """
    name = system.roles.get("device_selector")
    if name is None:
        raise ValueError(
            'a device selector is required; use driver = "direct" with a '
            "mapping of slots to device numbers for directly wired devices"
        )
    mapping = _table(
        system.instruments[name].properties.get("mapping"),
        f"instruments.{name}.properties.mapping",
    )
    slots: dict[str, tuple[int, ...]] = {}
    for slot, devices in mapping.items():
        if len(slot) != 1 or not "A" <= slot <= "Z":
            raise ValueError("device selector slot keys must be uppercase A..Z")
        if isinstance(devices, Mapping):
            raw: list[object] = list(devices)
        elif isinstance(devices, list | tuple):
            raw = list(devices)
        else:
            raise TypeError(
                f"device selector mapping slot {slot} must be a table or array"
            )
        numbers: set[int] = set()
        for number in raw:
            if isinstance(number, str) and number.isdecimal():
                number = int(number)
            numbers.add(_device_number(number))
        if not numbers:
            raise ValueError(f"device selector mapping slot {slot} has no devices")
        slots[slot] = tuple(sorted(numbers))
    if not slots:
        raise ValueError("device selector mapping must contain at least one slot")
    return MappingProxyType(slots)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Resolve TOML inheritance and validate experiment and instrument settings.

    Parameters
    ----------
    path : str or pathlib.Path
        Leaf TOML file; optional extends chains must stay in its directory.
        Relative calibration and output paths use that same directory.

    Returns
    -------
    ExperimentConfig
        Validated immutable configuration.
    """
    source = Path(path).resolve()
    loaded = load_toml(source)
    root = _table(loaded.data, "configuration")
    exp = _table(root.get("experiment"), "experiment")
    system_data = {
        key: value
        for key, value in root.items()
        if key not in {"experiment", "utilities"}
    }
    system = parse_config(system_data)
    allowed = {
        "output_directories",
        "write_timeout",
        "instrument_lock",
        "reference_detectors",
        "intervals",
        "settings",
    }
    if exp.keys() - allowed:
        raise ValueError(
            f"unknown experiment fields: {', '.join(sorted(exp.keys() - allowed))}"
        )
    output = _output_directories(source.parent, exp.get("output_directories"))
    write_timeout = 10.0
    if "write_timeout" in exp:
        write_timeout = _finite(exp["write_timeout"], "experiment.write_timeout")
        if write_timeout <= 0:
            raise ValueError("experiment.write_timeout must be positive")
    instrument_lock = None
    if "instrument_lock" in exp:
        instrument_lock = _path(
            source.parent, exp["instrument_lock"], "experiment.instrument_lock"
        )
    device_slots = _device_slots(system)
    reference_detectors: dict[str, ReferenceDetector] = {}
    for name, value in _table(
        exp.get("reference_detectors", {}), "experiment.reference_detectors"
    ).items():
        entry = _table(value, f"experiment.reference_detectors.{name}")
        if entry.keys() != {"sample_name", "device_number", "calibration_file"}:
            raise ValueError(
                f"reference detector {name!r} requires sample_name, device_number, calibration_file"
            )
        sample_name = _sample_name(entry["sample_name"])
        device_number = _device_number(entry["device_number"])
        if any(
            (detector.sample_name, detector.device_number)
            == (sample_name, device_number)
            for detector in reference_detectors.values()
        ):
            raise ValueError(
                f"duplicate reference device {sample_name!r}, device {device_number}"
            )
        reference_detectors[name] = ReferenceDetector(
            sample_name,
            device_number,
            _path(
                source.parent,
                entry["calibration_file"],
                f"reference_detectors.{name}.calibration_file",
            ),
        )
    intervals: list[ReferenceInterval] = []
    ranges = exp.get("intervals", [])
    if not isinstance(ranges, list):
        raise TypeError("experiment.intervals must be an array of tables")
    for i, value in enumerate(ranges):
        entry = _table(value, f"experiment.intervals[{i}]")
        if entry.keys() != {"start_nm", "stop_nm", "reference_detector"}:
            raise ValueError(
                f"experiment.intervals[{i}] requires start_nm, stop_nm, reference_detector"
            )
        start, stop = (
            _finite(entry["start_nm"], "interval.start_nm"),
            _finite(entry["stop_nm"], "interval.stop_nm"),
        )
        if (
            start > stop
            or not isinstance(entry["reference_detector"], str)
            or entry["reference_detector"] not in reference_detectors
        ):
            raise ValueError(f"invalid reference interval {i}")
        intervals.append(ReferenceInterval(start, stop, entry["reference_detector"]))
    settings_raw = _table(exp.get("settings", {}), "experiment.settings")
    if settings_raw.keys() - SETTING_GROUPS.keys():
        raise ValueError(
            "unknown settings groups: "
            + ", ".join(sorted(settings_raw.keys() - SETTING_GROUPS.keys()))
        )
    limits: dict[str, Setting] = {}
    for group_name, fields in SETTING_FIELDS.items():
        raw_group = _table(settings_raw.get(group_name, {}), f"settings.{group_name}")
        if raw_group.keys() - fields.keys():
            raise ValueError(
                f"unknown settings.{group_name} fields: "
                f"{', '.join(sorted(raw_group.keys() - fields.keys()))}; "
                "experiment settings are runtime values with defaults and limits, "
                "and fixed values belong under instruments.NAME.settings"
            )
        for field_name, descriptor in fields.items():
            if field_name in raw_group:
                limits[descriptor.key] = _setting(
                    raw_group[field_name],
                    f"settings.{descriptor.key}",
                    allow_default=descriptor.key == "settling_time_constants",
                )
            elif descriptor.required:
                raise ValueError(f"missing required setting {descriptor.key!r}")
    limits.setdefault("auto_settle", Setting(True, choices=(True, False)))
    if not isinstance(limits["auto_settle"].default, bool):
        raise ValueError("auto_settle must be boolean")
    if "settling_time_constants" not in limits:
        limits["settling_time_constants"] = Setting(None, minimum=0)
    if "bias" in limits and limits["bias"].default is None:
        limits["bias"] = Setting(0)
    led_drivers: dict[str, LEDDriverSettings] = {}
    for name, value in _table(
        settings_raw.get("led_drivers", {}), "settings.led_drivers"
    ).items():
        entry = _table(value, f"settings.led_drivers.{name}")
        if entry.keys() != {"current"}:
            raise ValueError(
                f"settings.led_drivers.{name} requires only a current table; "
                f"fixed limits belong under instruments.{name}.settings"
            )
        current = _setting(
            entry["current"], f"led_drivers.{name}.current", allow_default=True
        )
        if current.minimum is None or current.minimum < 0:
            current = Setting(current.default, 0, current.maximum, current.choices)
        led_drivers[name] = LEDDriverSettings(current)

    return ExperimentConfig(
        system,
        source,
        output,
        MappingProxyType(reference_detectors),
        tuple(intervals),
        MappingProxyType(limits),
        MappingProxyType(led_drivers),
        device_slots,
        write_timeout,
        _utilities(root.get("utilities", {}), system),
        MappingProxyType(deepcopy(loaded.data)),
        MappingProxyType(dict(loaded.source_text)),
        instrument_lock,
    )


REQUEST_ERROR_KEY = "request"
"""Error key for problems involving several fields, such as start_nm > stop_nm."""


@dataclass(frozen=True)
class RequestCheck:
    """Every problem found in a scan request, without stopping at the first.

    Parameters
    ----------
    resolved : ResolvedRequest or None
        The resolved request when there are no errors, otherwise None.
    errors : tuple of (str, Exception)
        Errors in discovery order, each keyed by what it concerns: a setting's
        request key (such as start_nm or chopper_frequency),
        led_currents.NAME, devices, user_name, experiment_id, or "request"
        for problems involving several fields.
    inactive : frozenset of str
        Request keys whose values are ignored with the other values given,
        such as settling_time_constants while auto_settle is true.
    """

    resolved: ResolvedRequest | None
    errors: tuple[tuple[str, Exception], ...]
    inactive: frozenset[str]

    @property
    def ok(self) -> bool:
        """Report whether the request can be run.

        Returns
        -------
        bool
            True when no errors were found.
        """
        return not self.errors

    def messages(self) -> dict[str, list[str]]:
        """Group error messages by key.

        Returns
        -------
        dict of str to list of str
            Messages for each key, in discovery order.
        """
        grouped: dict[str, list[str]] = {}
        for key, error in self.errors:
            grouped.setdefault(key, []).append(str(error))
        return grouped


def check_request(
    config: ExperimentConfig,
    request: ScanRequest,
    *,
    record_capacity: int | None = None,
) -> RequestCheck:
    """Validate a scan request and report every problem without instrument I/O.

    This is the single source of request validation: resolve_request() raises
    its first error, and interactive forms use the full report to mark fields.

    Parameters
    ----------
    config : ExperimentConfig
        Validated installation configuration.
    request : ScanRequest
        Ordered devices, user name, experiment ID, and runtime overrides.
    record_capacity : int or None, optional
        Maximum X/Y pairs per lock-in record, normally the buffer_capacity of a
        constructed (not necessarily connected) lock-in adapter: the smaller of
        its hardware capacity and any configured max_record_samples. None skips
        this check; the runner always checks the connected adapter before
        enabling outputs.

    Returns
    -------
    RequestCheck
        Resolved request when valid, all errors keyed by field, and settings
        that are inactive with the given values.
    """
    errors: list[tuple[str, Exception]] = []

    def attempt[T](key: str, check: Callable[[], T]) -> T | None:
        """Run one validation step, recording a TypeError or ValueError.

        Parameters
        ----------
        key : str
            Error key for this step.
        check : callable
            Validation returning a value or raising.

        Returns
        -------
        object or None
            The check's result, or None when it failed.
        """
        try:
            return check()
        except (TypeError, ValueError) as error:
            errors.append((key, error))
            return None

    def check_devices() -> None:
        """Validate device identities, slots, and slot occupancy."""
        if not request.devices:
            raise ValueError("request must include at least one device")
        identities: set[tuple[str, int]] = set()
        sample_slots: dict[str, str] = {}
        occupants: dict[str, str] = {}
        for device in request.devices:
            _sample_name(device.sample_name)
            _device_number(device.device_number)
            if (
                not isinstance(device.slot, str)
                or len(device.slot) != 1
                or not "A" <= device.slot <= "Z"
            ):
                raise ValueError("slot must be an uppercase letter A..Z")
            if device.device_number not in config.device_slots.get(device.slot, ()):
                available = ", ".join(
                    f"{slot}: {', '.join(map(str, numbers))}"
                    for slot, numbers in config.device_slots.items()
                )
                raise ValueError(
                    f"slot {device.slot} device {device.device_number} is not in "
                    f"the device selector mapping ({available})"
                )
            if device.identity in identities:
                raise ValueError(f"duplicate device {device.identity!r}")
            identities.add(device.identity)
            if (
                device.sample_name in sample_slots
                and sample_slots[device.sample_name] != device.slot
            ):
                raise ValueError(
                    f"sample {device.sample_name!r} must occupy one slot per run"
                )
            sample_slots[device.sample_name] = device.slot
            occupant = occupants.setdefault(device.slot, device.sample_name)
            if occupant != device.sample_name:
                raise ValueError(
                    f"slot {device.slot} cannot contain samples {occupant!r} and "
                    f"{device.sample_name!r} in one run"
                )

    attempt("devices", check_devices)
    user_name = attempt(
        "user_name", lambda: validate_name(request.user_name, "user_name")
    )
    experiment_id = attempt(
        "experiment_id",
        lambda: validate_name(request.experiment_id, "experiment_id"),
    )
    values: dict[str, float | int | bool | None] = {}
    overrides = dict(request.settings)
    unknown = overrides.keys() - config.limits.keys()
    if unknown:
        errors.append(
            (
                REQUEST_ERROR_KEY,
                ValueError(f"unknown setting overrides: {', '.join(sorted(unknown))}"),
            )
        )
    auto_setting = config.limits["auto_settle"]
    auto_settle = attempt(
        "auto_settle",
        lambda: _validate_value(
            auto_setting,
            overrides.get("auto_settle", auto_setting.default),
            "auto_settle",
        ),
    )
    inactive: set[str] = set()
    settling = config.limits["settling_time_constants"]
    if auto_settle is not None:
        values["auto_settle"] = auto_settle
        if auto_settle:
            # Manual settling is ignored, so its override is not validated.
            inactive.add("settling_time_constants")
            values["settling_time_constants"] = settling.default
        elif "settling_time_constants" not in overrides and settling.default is None:
            errors.append(
                (
                    "settling_time_constants",
                    ValueError(
                        "settling_time_constants is required when auto_settle is false"
                    ),
                )
            )
    for name, setting in config.limits.items():
        if name in {"auto_settle", "settling_time_constants"}:
            continue
        value = attempt(
            name,
            lambda name=name, setting=setting: _validate_value(
                setting, overrides.get(name, setting.default), name
            ),
        )
        if value is not None:
            values[name] = value
    if auto_settle is False and (
        "settling_time_constants" in overrides or settling.default is not None
    ):
        value = attempt(
            "settling_time_constants",
            lambda: _validate_value(
                settling,
                overrides.get("settling_time_constants", settling.default),
                "settling_time_constants",
            ),
        )
        if value is not None:
            values["settling_time_constants"] = value

    def numeric(name: str) -> float | int | None:
        """Return a resolved numeric value, or None when it is invalid.

        Parameters
        ----------
        name : str
            Request key of a physical setting.

        Returns
        -------
        float, int, or None
            Numeric value, excluding booleans and omitted defaults.
        """
        value = values.get(name)
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            return None
        return value

    for name in ("sample_rate", "time_constant", "chopper_frequency", "filter_order"):
        value = numeric(name)
        if value is not None and value <= 0:
            errors.append((name, ValueError(f"{name} must be positive")))
    duration = numeric("duration")
    if duration is not None and duration < 0:
        errors.append(("duration", ValueError("duration must be nonnegative")))
    rate = numeric("sample_rate")
    capacity = record_capacity
    if duration and rate and capacity is not None and duration * rate > capacity:
        errors.append(
            (
                "duration",
                ValueError(
                    f"duration {duration:g} s at {rate:g} samples/s exceeds the "
                    f"{capacity}-pair record limit; maximum duration is "
                    f"{capacity / rate:g} s"
                ),
            )
        )
    start, stop, step = numeric("start_nm"), numeric("stop_nm"), numeric("step_nm")
    for name, value in (("start_nm", start), ("stop_nm", stop)):
        if value is not None and value < 0:
            errors.append((name, ValueError("wavelengths must be nonnegative")))
    if step is not None and step <= 0:
        errors.append(("step_nm", ValueError("step_nm must be positive")))
    if start is not None and stop is not None and start > stop:
        errors.append(
            (
                REQUEST_ERROR_KEY,
                ValueError(
                    "wavelength scan requires positive step_nm and start_nm <= stop_nm"
                ),
            )
        )
    led_currents: dict[str, float] = {}
    if request.led_currents.keys() - config.led_drivers.keys():
        errors.append((REQUEST_ERROR_KEY, ValueError("unknown LED current override")))
    for name, led in config.led_drivers.items():
        current = attempt(
            f"led_currents.{name}",
            lambda name=name, led=led: _validate_value(
                led.current,
                request.led_currents.get(name, led.current.default),
                f"led_currents.{name}",
            ),
        )
        if current is not None:
            led_currents[name] = float(current)
    if errors:
        return RequestCheck(None, tuple(errors), frozenset(inactive))
    if (
        start is None
        or stop is None
        or step is None
        or user_name is None
        or experiment_id is None
    ):
        # Each of these is None only when its check recorded an error.
        raise RuntimeError("internal error: a valid request is missing a value")
    wavelengths = []
    current_nm, stop_nm, step_nm = (
        Decimal(str(value)) for value in (start, stop, step)
    )
    while current_nm <= stop_nm:
        wavelengths.append(float(current_nm))
        current_nm += step_nm
    resolved = ResolvedRequest(
        request.devices,
        # Validated names contain no separators and cannot be "." or "..".
        Path(user_name, experiment_id),
        MappingProxyType(values),
        MappingProxyType(led_currents),
        tuple(wavelengths),
    )
    return RequestCheck(resolved, (), frozenset(inactive))


def resolve_request(config: ExperimentConfig, request: ScanRequest) -> ResolvedRequest:
    """Apply defaults, validate overrides, and generate scan wavelengths.

    Parameters
    ----------
    config : ExperimentConfig
        Validated installation configuration.
    request : ScanRequest
        Ordered devices, user name, experiment ID, and runtime overrides.

    Returns
    -------
    ResolvedRequest
        Immutable validated request ready for a measurement layer.

    Raises
    ------
    TypeError
        If a request value has the wrong type.
    ValueError
        If a value is unsafe, outside its limits, or yields an invalid scan.
        Only the first problem is raised; check_request reports them all.
    """
    check = check_request(config, request)
    if check.errors:
        raise check.errors[0][1]
    if check.resolved is None:
        raise RuntimeError("internal error: a request without errors did not resolve")
    return check.resolved
