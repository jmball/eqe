"""Experiment configuration and request validation models."""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any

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
    """Calibration file for a named reference detector.

    Parameters
    ----------
    calibration_file : pathlib.Path
        Resolved path to the detector EQE calibration CSV.
    """

    calibration_file: Path


@dataclass(frozen=True)
class ReferenceInterval:
    """Inclusive wavelength range assigned to a reference detector.

    Parameters
    ----------
    start_nm, stop_nm : float
        Inclusive lower and upper wavelengths in nanometres.
    detector : str
        Name of a configured reference detector.
    """

    start_nm: float
    stop_nm: float
    detector: str


@dataclass(frozen=True)
class LEDSettings:
    """Fixed voltage limit and allowed current setting for one LED.

    Parameters
    ----------
    voltage_limit : float
        Fixed output voltage limit in volts.
    current : Setting
        Default and allowed current range in amperes.
    """

    voltage_limit: float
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
    output_directory, reference_measurement_directory : pathlib.Path
        Resolved output and recorded-reference parent directories.
    references : Mapping[str, ReferenceDetector]
        Named detector calibration files.
    intervals : tuple of ReferenceInterval
        Ordered wavelength intervals used to select detectors.
    limits : Mapping[str, Setting]
        Runtime defaults, ranges, and choices.
    leds : Mapping[str, LEDSettings]
        LED voltage and current settings by logical name.
    lock_in_settings, converter_settings : Mapping[str, object]
        Explicit instrument setup values from TOML.
    chopper_settings : Mapping[str, str]
        Chopper properties explicitly applied after connecting, from TOML.
    default_wavelength : float, optional
        Return wavelength in nanometres, defaulting to 550.
    """

    system: SystemConfig
    source: Path
    output_directory: Path
    reference_measurement_directory: Path
    references: Mapping[str, ReferenceDetector]
    intervals: tuple[ReferenceInterval, ...]
    limits: Mapping[str, Setting]
    leds: Mapping[str, LEDSettings]
    lock_in_settings: Mapping[str, object]
    converter_settings: Mapping[str, object]
    default_wavelength: float = 550.0
    chopper_settings: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )


@dataclass(frozen=True)
class ScanTarget:
    """One named scan target and its optional logical selector address.

    Parameters
    ----------
    name : str
        Safe single path component used to identify the scan target.
    sample : str or None, optional
        Logical sample letter A..Z, defaulting to None for direct wiring.
    device : int or None, optional
        One-based logical device number. Both sample and device must be supplied
        together, or both omitted for a direct connection.
    """

    name: str
    sample: str | None = None
    device: int | None = None


@dataclass(frozen=True)
class ScanRequest:
    """Ordered samples and optional overrides for one experiment invocation.

    Parameters
    ----------
    samples : tuple of ScanTarget
        ScanTargets in scan order.
    experiment_folder : str
        Relative output folder beneath the configured output directory.
    settings : Mapping[str, object], optional
        Runtime setting overrides; omitted values use configuration defaults.
    led_currents : Mapping[str, float], optional
        LED current overrides in amperes.
    """

    samples: tuple[ScanTarget, ...]
    experiment_folder: str
    settings: Mapping[str, object] = field(default_factory=dict)
    led_currents: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedRequest:
    """Validated values ready for a scan, with no instrument operations.

    Parameters
    ----------
    samples : tuple of ScanTarget
        Validated ordered samples.
    experiment_folder : pathlib.Path
        Resolved output path contained by the configured output directory.
    settings : Mapping[str, float, int, or bool]
        Resolved runtime setting values.
    led_currents : Mapping[str, float]
        Resolved LED currents in amperes.
    wavelengths : tuple of float
        Increasing scan wavelengths in nanometres.
    """

    samples: tuple[ScanTarget, ...]
    experiment_folder: Path
    settings: Mapping[str, float | int | bool | None]
    led_currents: Mapping[str, float]
    wavelengths: tuple[float, ...]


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
    """Load experiment and instrument settings from a TOML file.

    Parameters
    ----------
    path : str or pathlib.Path
        TOML configuration path; relative configured paths use its parent.

    Returns
    -------
    ExperimentConfig
        Validated immutable configuration.
    """
    source = Path(path).resolve()
    with source.open("rb") as file:
        raw: Any = tomllib.load(file)
    root = _table(raw, "configuration")
    exp = _table(root.get("experiment"), "experiment")
    system_data = {key: value for key, value in root.items() if key != "experiment"}
    system = parse_config(system_data)
    allowed = {
        "output_directory",
        "reference_measurement_directory",
        "references",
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
    refs: dict[str, ReferenceDetector] = {}
    for name, value in _table(
        exp.get("references", {}), "experiment.references"
    ).items():
        entry = _table(value, f"experiment.references.{name}")
        if entry.keys() != {"calibration_file"}:
            raise ValueError(f"experiment.references.{name} requires calibration_file")
        refs[name] = ReferenceDetector(
            _path(
                source.parent,
                entry["calibration_file"],
                f"references.{name}.calibration_file",
            )
        )
    intervals: list[ReferenceInterval] = []
    ranges = exp.get("intervals", [])
    if not isinstance(ranges, list):
        raise TypeError("experiment.intervals must be an array of tables")
    for i, value in enumerate(ranges):
        entry = _table(value, f"experiment.intervals[{i}]")
        if entry.keys() != {"start_nm", "stop_nm", "detector"}:
            raise ValueError(
                f"experiment.intervals[{i}] requires start_nm, stop_nm, detector"
            )
        start, stop = (
            _finite(entry["start_nm"], "interval.start_nm"),
            _finite(entry["stop_nm"], "interval.stop_nm"),
        )
        if (
            start > stop
            or not isinstance(entry["detector"], str)
            or entry["detector"] not in refs
        ):
            raise ValueError(f"invalid reference interval {i}")
        intervals.append(ReferenceInterval(start, stop, entry["detector"]))
    settings_raw = _table(exp.get("settings", {}), "experiment.settings")
    allowed_groups = {"lock_in", "converter", "monochromator", "chopper", "leds"}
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
        """Parse a grouped runtime setting into the legacy request key."""
        if field_name in raw_group:
            limits[canonical] = _setting(
                raw_group[field_name],
                f"settings.{canonical}",
                allow_default=allow_default,
            )

    lock_raw = group(
        "lock_in",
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
            lock_raw,
            field_name,
            field_name,
            allow_default=field_name == "settling_time_constants",
        )
    converter_raw = group("converter", {"coupling", "remote_sense", "bias"})
    add_setting(converter_raw, "bias", "bias")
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
    leds: dict[str, LEDSettings] = {}
    for name, value in _table(settings_raw.get("leds", {}), "settings.leds").items():
        entry = _table(value, f"settings.leds.{name}")
        if entry.keys() != {"voltage_limit", "current"}:
            raise ValueError(f"LED {name} requires voltage_limit and current")
        voltage_limit = _finite(entry["voltage_limit"], f"leds.{name}.voltage_limit")
        if voltage_limit < 0:
            raise ValueError(f"leds.{name}.voltage_limit must be nonnegative")
        current = _setting(entry["current"], f"leds.{name}.current", allow_default=True)
        if current.minimum is None or current.minimum < 0:
            current = Setting(current.default, 0, current.maximum, current.choices)
        leds[name] = LEDSettings(voltage_limit, current)

    lock_fixed = {
        key: lock_raw[key]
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
        if key in lock_raw
    }
    converter = MappingProxyType(
        {
            key: converter_raw[key]
            for key in ("coupling", "remote_sense")
            if key in converter_raw
        }
    )
    lock = MappingProxyType(lock_fixed)
    default_wave = _finite(
        mono_raw.get("default_wavelength", 550),
        "settings.monochromator.default_wavelength",
    )
    return ExperimentConfig(
        system,
        source,
        output,
        refdir,
        MappingProxyType(refs),
        tuple(intervals),
        MappingProxyType(limits),
        MappingProxyType(leds),
        lock,
        converter,
        default_wave,
        MappingProxyType(chopper_fixed),
    )


def resolve_request(config: ExperimentConfig, request: ScanRequest) -> ResolvedRequest:
    """Apply defaults, validate overrides, and generate scan wavelengths.

    Parameters
    ----------
    config : ExperimentConfig
        Validated installation configuration.
    request : ScanRequest
        Ordered samples, output folder, and runtime overrides.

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
    if not request.samples:
        raise ValueError("request must include at least one sample")
    for sample in request.samples:
        if (
            not sample.name
            or sample.name in {".", ".."}
            or any(c in sample.name for c in "/\\")
            or any(ord(c) < 32 for c in sample.name)
        ):
            raise ValueError(f"unsafe sample name {sample.name!r}")
        if (sample.sample is None) != (sample.device is None):
            raise ValueError(
                "sample letter and device number must be supplied together"
            )
        if sample.sample is not None:
            if (
                not isinstance(sample.sample, str)
                or len(sample.sample) != 1
                or not "A" <= sample.sample <= "Z"
            ):
                raise ValueError("sample must be an uppercase letter A..Z")
            if (
                isinstance(sample.device, bool)
                or not isinstance(sample.device, int)
                or sample.device < 1
            ):
                raise ValueError("device number must be a positive integer")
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
    if request.led_currents.keys() - config.leds.keys():
        raise ValueError("unknown LED current override")
    for name, led in config.leds.items():
        led_currents[name] = float(
            _validate_value(
                led.current,
                request.led_currents.get(name, led.current.default),
                f"led_currents.{name}",
            )
        )
    return ResolvedRequest(
        request.samples,
        resolved,
        MappingProxyType(values),
        MappingProxyType(led_currents),
        tuple(wavelengths),
    )
