"""Experiment configuration and request validation models."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

from eqe.configuration import load_toml
from eqe.instruments.config import SystemConfig, parse_config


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
    """Fixed voltage limit and allowed current setting for one LED.

    Parameters
    ----------
    voltage_limit : float
        Fixed output voltage limit in volts.
    current : Setting
        Default and allowed current range in amperes.
    overvoltage_limit, overcurrent_limit : float or None, optional
        Hardware trip thresholds in volts and amperes. When provided, setup
        assigns the corresponding adapter property and enables that protection.
    """

    voltage_limit: float
    current: Setting
    overvoltage_limit: float | None = None
    overcurrent_limit: float | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    """Installation configuration and runtime defaults for experiments.

    Parameters
    ----------
    system : SystemConfig
        Instrument resources, instruments, and role selections.
    source : pathlib.Path
        Resolved source TOML file path.
    output_directory, reference_measurement_directory : pathlib.Path
        Resolved output and recorded-reference parent directories.
    reference_detectors : Mapping[str, ReferenceDetector]
        Named detector calibration files.
    intervals : tuple of ReferenceInterval
        Ordered wavelength intervals used to select detectors.
    limits : Mapping[str, Setting]
        Runtime defaults, ranges, and choices.
    led_drivers : Mapping[str, LEDDriverSettings]
        LED voltage and current settings by logical name.
    lock_in_amplifier_settings, current_to_voltage_converter_settings : Mapping[str, object]
        Explicit instrument setup values from TOML.
    chopper_settings : Mapping[str, str]
        Chopper properties explicitly applied after connecting, from TOML.
    resolved_configuration : Mapping[str, object], optional
        Snapshot of the merged TOML data used for this run.
    configuration_text : Mapping[Path, str], optional
        Original source text, including base configurations, captured during load.
    default_wavelength : float, optional
        Return wavelength in nanometres, defaulting to 550.
    """

    system: SystemConfig
    source: Path
    output_directory: Path
    reference_measurement_directory: Path
    reference_detectors: Mapping[str, ReferenceDetector]
    intervals: tuple[ReferenceInterval, ...]
    limits: Mapping[str, Setting]
    led_drivers: Mapping[str, LEDDriverSettings]
    lock_in_amplifier_settings: Mapping[str, object]
    current_to_voltage_converter_settings: Mapping[str, object]
    default_wavelength: float = 550.0
    chopper_settings: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )
    resolved_configuration: Mapping[str, object] = field(default_factory=dict)
    configuration_text: Mapping[Path, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Device:
    """Identify one device on a named sample and its location for this measurement.

    Parameters
    ----------
    sample_name : str
        Physical sample name, shared by all devices on that sample.
    device_number : int
        One-based number relative to that sample.
    slot : str or None, optional
        Mounting slot A..Z for a device selector, or None for direct wiring.
    """

    sample_name: str
    device_number: int
    slot: str | None = None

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

    def check_slot(self, has_device_selector: bool) -> None:
        """Require a mounting slot exactly when a device selector routes devices.

        A device selector maps (slot, device_number) to a physical connection, so
        it needs the slot. Without a selector the device is wired directly and a
        slot would be ignored, so one is rejected rather than silently dropped.

        Parameters
        ----------
        has_device_selector : bool
            Whether a device_selector role routes this measurement.

        Raises
        ------
        ValueError
            If the slot is missing with a selector, or supplied without one.
        """
        sample = f"{self.sample_name}:{self.device_number}"
        if has_device_selector and self.slot is None:
            raise ValueError(
                f"device {sample} needs a mounting slot (SAMPLE_NAME:"
                "DEVICE_NUMBER:SLOT) because a device selector is configured"
            )
        if not has_device_selector and self.slot is not None:
            raise ValueError(
                f"device {sample}:{self.slot} has a slot, but no device selector "
                "is configured; directly wired devices take no slot"
            )


@dataclass(frozen=True)
class ScanRequest:
    """Ordered devices and optional overrides for one experiment invocation.

    Parameters
    ----------
    devices : tuple of Device
        Devices in scan order.
    experiment_folder : str
        Relative output folder beneath the configured output directory.
    settings : Mapping[str, object], optional
        Runtime setting overrides; omitted values use configuration defaults.
    led_currents : Mapping[str, float], optional
        LED current overrides in amperes.
    """

    devices: tuple[Device, ...]
    experiment_folder: str
    settings: Mapping[str, object] = field(default_factory=dict)
    led_currents: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedRequest:
    """Validated values ready for a scan, with no instrument operations.

    Parameters
    ----------
    devices : tuple of Device
        Validated ordered devices.
    experiment_folder : pathlib.Path
        Resolved output path contained by the configured output directory.
    settings : Mapping[str, float, int, or bool]
        Resolved runtime setting values.
    led_currents : Mapping[str, float]
        Resolved LED currents in amperes.
    wavelengths : tuple of float
        Increasing scan wavelengths in nanometres.
    """

    devices: tuple[Device, ...]
    experiment_folder: Path
    settings: Mapping[str, float | int | bool | None]
    led_currents: Mapping[str, float]
    wavelengths: tuple[float, ...]


def _sample_name(value: object) -> str:
    """Validate a physical sample name used in saved device filenames.

    Parameters
    ----------
    value : object
        Requested sample name.

    Returns
    -------
    str
        Nonempty safe filename component.
    """
    if not isinstance(value, str):
        raise TypeError("sample_name must be a string")
    if (
        not value
        or value in {".", ".."}
        or any(c in value for c in "/\\")
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError(f"unsafe sample name {value!r}")
    return value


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
    system_data = {key: value for key, value in root.items() if key != "experiment"}
    system = parse_config(system_data)
    allowed = {
        "output_directory",
        "reference_measurement_directory",
        "reference_detectors",
        "intervals",
        "settings",
    }
    if exp.keys() - allowed:
        raise ValueError(
            f"unknown experiment fields: {', '.join(sorted(exp.keys() - allowed))}"
        )
    output = _path(
        source.parent, exp.get("output_directory"), "experiment.output_directory"
    )
    refdir = _path(
        source.parent,
        exp.get("reference_measurement_directory"),
        "experiment.reference_measurement_directory",
    )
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
    allowed_groups = {
        "lock_in_amplifier",
        "current_to_voltage_converter",
        "monochromator",
        "chopper",
        "led_drivers",
    }
    if settings_raw.keys() - allowed_groups:
        raise ValueError(
            f"unknown settings groups: {', '.join(sorted(settings_raw.keys() - allowed_groups))}"
        )

    def group(name: str, allowed_fields: set[str]) -> Mapping[str, object]:
        """Return a settings group after rejecting unsupported fields."""
        raw_group = _table(settings_raw.get(name, {}), f"settings.{name}")
        if raw_group.keys() - allowed_fields:
            raise ValueError(
                f"unknown settings.{name} fields: "
                f"{', '.join(sorted(raw_group.keys() - allowed_fields))}"
            )
        return raw_group

    limits: dict[str, Setting] = {}

    def add_setting(
        raw_group: Mapping[str, object],
        field_name: str,
        canonical: str,
        *,
        allow_default: bool = False,
    ) -> None:
        """Parse a grouped runtime setting into its request parameter."""
        if field_name in raw_group:
            limits[canonical] = _setting(
                raw_group[field_name],
                f"settings.{canonical}",
                allow_default=allow_default,
            )

    lock_in_amplifier_raw = group(
        "lock_in_amplifier",
        {
            "input_mode",
            "input_coupling",
            "input_grounding",
            "reference_source",
            "reference_trigger",
            "line_notch_filter",
            "auto_range_mode",
            "harmonic",
            "synchronous_filter_enabled",
            "time_constant",
            "filter_order",
            "sample_rate",
            "duration",
            "auto_settle",
            "settling_time_constants",
        },
    )
    for field_name in (
        "time_constant",
        "filter_order",
        "sample_rate",
        "duration",
        "auto_settle",
        "settling_time_constants",
    ):
        add_setting(
            lock_in_amplifier_raw,
            field_name,
            field_name,
            allow_default=field_name == "settling_time_constants",
        )
    current_to_voltage_converter_raw = group(
        "current_to_voltage_converter",
        {"coupling", "remote_sense", "current_range", "current_compliance", "bias"},
    )
    add_setting(current_to_voltage_converter_raw, "bias", "bias")
    mono_raw = group(
        "monochromator", {"default_wavelength", "start_nm", "stop_nm", "step_nm"}
    )
    for field_name in ("start_nm", "stop_nm", "step_nm"):
        add_setting(mono_raw, field_name, field_name)
    chopper_raw = group(
        "chopper",
        {
            "frequency",
            "blade",
            "reference_input_mode",
            "reference_output_mode",
        },
    )
    add_setting(chopper_raw, "frequency", "chopper_frequency")
    chopper_fixed: dict[str, str] = {}
    for field_name in ("blade", "reference_input_mode", "reference_output_mode"):
        if field_name in chopper_raw:
            value = chopper_raw[field_name]
            if not isinstance(value, str) or not value:
                raise TypeError(
                    f"settings.chopper.{field_name} must be a nonempty string"
                )
            chopper_fixed[field_name] = value
    for name in {
        "bias",
        "start_nm",
        "stop_nm",
        "step_nm",
        "time_constant",
        "filter_order",
        "sample_rate",
        "duration",
        "chopper_frequency",
    } - limits.keys():
        raise ValueError(f"missing required setting {name!r}")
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
        required = {"voltage_limit", "current"}
        if not required.issubset(entry) or entry.keys() - required - {
            "overvoltage_limit",
            "overcurrent_limit",
        }:
            raise ValueError(
                f"LED driver {name} requires voltage_limit and current; optional protections are overvoltage_limit and overcurrent_limit"
            )
        voltage_limit = _finite(
            entry["voltage_limit"], f"led_drivers.{name}.voltage_limit"
        )
        if voltage_limit < 0:
            raise ValueError(f"led_drivers.{name}.voltage_limit must be nonnegative")
        current = _setting(
            entry["current"], f"led_drivers.{name}.current", allow_default=True
        )
        if current.minimum is None or current.minimum < 0:
            current = Setting(current.default, 0, current.maximum, current.choices)
        protections: dict[str, float] = {}
        for protection in ("overvoltage_limit", "overcurrent_limit"):
            if protection in entry:
                value = _finite(entry[protection], f"led_drivers.{name}.{protection}")
                if value <= 0:
                    raise ValueError(
                        f"led_drivers.{name}.{protection} must be positive"
                    )
                protections[protection] = value
        led_drivers[name] = LEDDriverSettings(voltage_limit, current, **protections)

    lock_in_amplifier_fixed = {
        key: lock_in_amplifier_raw[key]
        for key in (
            "input_mode",
            "input_coupling",
            "input_grounding",
            "reference_source",
            "reference_trigger",
            "line_notch_filter",
            "auto_range_mode",
            "harmonic",
            "synchronous_filter_enabled",
        )
        if key in lock_in_amplifier_raw
    }
    current_to_voltage_converter_settings = MappingProxyType(
        {
            key: current_to_voltage_converter_raw[key]
            for key in (
                "coupling",
                "remote_sense",
                "current_compliance",
                "current_range",
            )
            if key in current_to_voltage_converter_raw
        }
    )
    lock_in_amplifier_settings = MappingProxyType(lock_in_amplifier_fixed)
    default_wave = _finite(
        mono_raw.get("default_wavelength", 550),
        "settings.monochromator.default_wavelength",
    )
    return ExperimentConfig(
        system,
        source,
        output,
        refdir,
        MappingProxyType(reference_detectors),
        tuple(intervals),
        MappingProxyType(limits),
        MappingProxyType(led_drivers),
        lock_in_amplifier_settings,
        current_to_voltage_converter_settings,
        default_wave,
        MappingProxyType(chopper_fixed),
        MappingProxyType(deepcopy(loaded.data)),
        MappingProxyType(dict(loaded.source_text)),
    )


def resolve_request(config: ExperimentConfig, request: ScanRequest) -> ResolvedRequest:
    """Apply defaults, validate overrides, and generate scan wavelengths.

    Parameters
    ----------
    config : ExperimentConfig
        Validated installation configuration.
    request : ScanRequest
        Ordered devices, output folder, and runtime overrides.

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
    """
    if not request.devices:
        raise ValueError("request must include at least one device")
    identities: set[tuple[str, int]] = set()
    sample_slots: dict[str, str | None] = {}
    occupants: dict[str, str] = {}
    for device in request.devices:
        _sample_name(device.sample_name)
        _device_number(device.device_number)
        if device.slot is not None and (
            not isinstance(device.slot, str)
            or len(device.slot) != 1
            or not "A" <= device.slot <= "Z"
        ):
            raise ValueError("slot must be an uppercase letter A..Z")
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
        if device.slot is not None:
            occupant = occupants.setdefault(device.slot, device.sample_name)
            if occupant != device.sample_name:
                raise ValueError(
                    f"slot {device.slot} cannot contain samples {occupant!r} and {device.sample_name!r} in one run"
                )
    folder = Path(request.experiment_folder)
    if folder.is_absolute():
        raise ValueError("experiment_folder must be relative")
    base = config.output_directory.resolve()
    resolved = (base / folder).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError("experiment_folder escapes output_directory")
    values: dict[str, float | int | bool | None] = {}
    overrides = dict(request.settings)
    if overrides.keys() - config.limits.keys():
        raise ValueError(
            f"unknown setting overrides: {', '.join(sorted(overrides.keys() - config.limits.keys()))}"
        )
    auto_setting = config.limits["auto_settle"]
    auto_settle = _validate_value(
        auto_setting, overrides.get("auto_settle", auto_setting.default), "auto_settle"
    )
    values["auto_settle"] = auto_settle
    settling = config.limits["settling_time_constants"]
    if auto_settle:
        values["settling_time_constants"] = settling.default
    elif "settling_time_constants" not in overrides and (settling.default is None):
        raise ValueError(
            "settling_time_constants is required when auto_settle is false"
        )
    for name, setting in config.limits.items():
        if name in {"auto_settle", "settling_time_constants"}:
            continue
        candidate = overrides.get(name, setting.default)
        values[name] = _validate_value(setting, candidate, name)
    if not auto_settle:
        values["settling_time_constants"] = _validate_value(
            settling,
            overrides.get("settling_time_constants", settling.default),
            "settling_time_constants",
        )

    def numeric(name: str) -> float | int:
        """Require a resolved numeric value for a physical setting.

        Parameters
        ----------
        name : str
            Resolved setting name.

        Returns
        -------
        float or int
            Numeric value, excluding booleans and omitted defaults.
        """
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise TypeError(f"{name} must be numeric")
        return value

    for name in ("sample_rate", "time_constant", "chopper_frequency", "filter_order"):
        if numeric(name) <= 0:
            raise ValueError(f"{name} must be positive")
    if numeric("duration") < 0:
        raise ValueError("duration must be nonnegative")
    if numeric("start_nm") < 0 or numeric("stop_nm") < 0:
        raise ValueError("wavelengths must be nonnegative")
    if numeric("step_nm") <= 0 or numeric("start_nm") > numeric("stop_nm"):
        raise ValueError(
            "wavelength scan requires positive step_nm and start_nm <= stop_nm"
        )
    start, stop, step = (
        Decimal(str(numeric(n))) for n in ("start_nm", "stop_nm", "step_nm")
    )
    wavelengths = []
    current = start
    while current <= stop:
        wavelengths.append(float(current))
        current += step
    led_currents: dict[str, float] = {}
    if request.led_currents.keys() - config.led_drivers.keys():
        raise ValueError("unknown LED current override")
    for name, led in config.led_drivers.items():
        led_currents[name] = float(
            _validate_value(
                led.current,
                request.led_currents.get(name, led.current.default),
                f"led_currents.{name}",
            )
        )
    return ResolvedRequest(
        request.devices,
        resolved,
        MappingProxyType(values),
        MappingProxyType(led_currents),
        tuple(wavelengths),
    )
