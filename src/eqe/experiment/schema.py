"""JSON-ready descriptions of configurable fields and form validation results.

User interfaces build their inputs from these descriptions rather than from a
fixed list of fields, so adding a setting to the library needs no interface
change. Every field is identified by its configuration path: GROUP.FIELD for
experiment settings (such as chopper.frequency), led_drivers.NAME.current for
LED currents, and FIELD within a utility. Values are in base SI units, or nm for
wavelengths, exactly as in the TOML file.

All validation, including dependencies between fields, stays in the library:
check_form() reports which fields are active and every error for a set of form
values, using the same check_request() that a scan uses.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from .config import (
    LED_CURRENT_FIELD,
    REQUEST_ERROR_KEY,
    SETTING_FIELDS,
    SETTING_GROUPS,
    UTILITY_FIELDS,
    UTILITY_GROUPS,
    Device,
    ExperimentConfig,
    FieldDescriptor,
    ScanRequest,
    Setting,
    check_request,
)

FORM_ERROR_KEYS = ("devices", "user_name", "experiment_id", REQUEST_ERROR_KEY)
"""Error keys that concern the form as a whole rather than one setting."""

_TYPE_NAMES: dict[type, str] = {bool: "bool", int: "int", float: "float"}


def _field(
    path: str, descriptor: FieldDescriptor, setting: Setting, label: str | None = None
) -> dict[str, Any]:
    """Describe one field with its limits.

    Parameters
    ----------
    path : str
        Configuration path identifying the field.
    descriptor : FieldDescriptor
        Label, unit, and value type.
    setting : Setting
        Configured default, limits, and choices.
    label : str or None, optional
        Label overriding the descriptor's.

    Returns
    -------
    dict
        path, label, unit, type (bool, int, or float), default (None when a
        value must be entered), minimum, maximum, and choices (empty for none).
    """
    return {
        "path": path,
        "label": descriptor.label if label is None else label,
        "unit": descriptor.unit,
        "type": _TYPE_NAMES[descriptor.kind],
        "default": setting.default,
        "minimum": setting.minimum,
        "maximum": setting.maximum,
        "choices": [] if descriptor.kind is bool else list(setting.choices),
    }


def _setting_paths(config: ExperimentConfig) -> dict[str, str]:
    """Map experiment setting paths to request or error keys.

    Parameters
    ----------
    config : ExperimentConfig
        Loaded configuration.

    Returns
    -------
    dict of str to str
        Path to request key for configured settings, and
        led_drivers.NAME.current to led_currents.NAME, in display order.
    """
    paths = {
        f"{group}.{name}": descriptor.key
        for group, fields in SETTING_FIELDS.items()
        for name, descriptor in fields.items()
        if descriptor.key in config.limits
    }
    for name in config.led_drivers:
        paths[f"led_drivers.{name}.current"] = f"led_currents.{name}"
    return paths


def settings_schema(config: ExperimentConfig) -> list[dict[str, Any]]:
    """Describe every runtime experiment setting, grouped for display.

    Parameters
    ----------
    config : ExperimentConfig
        Loaded configuration.

    Returns
    -------
    list of dict
        Groups in display order, each with name, label, and fields. Groups with
        no configured fields are omitted. LED currents form the led_drivers
        group, one field per LED labelled with the LED's instrument name.
    """
    groups = []
    for group, label in SETTING_GROUPS.items():
        if group == "led_drivers":
            fields = [
                _field(
                    f"led_drivers.{name}.current",
                    LED_CURRENT_FIELD,
                    led.current,
                    f"{name} current",
                )
                for name, led in config.led_drivers.items()
            ]
        else:
            fields = [
                _field(f"{group}.{name}", descriptor, config.limits[descriptor.key])
                for name, descriptor in SETTING_FIELDS[group].items()
                if descriptor.key in config.limits
            ]
        if fields:
            groups.append({"name": group, "label": label, "fields": fields})
    return groups


def utilities_schema(config: ExperimentConfig) -> list[dict[str, Any]]:
    """Describe every configured utility and its fields.

    Parameters
    ----------
    config : ExperimentConfig
        Loaded configuration.

    Returns
    -------
    list of dict
        Utilities in display order, each with name, label, and fields whose
        path is the field name. Unconfigured utilities and fields are omitted.
    """
    utilities = []
    for name, label in UTILITY_GROUPS.items():
        configured = config.utilities.get(name, {})
        fields = [
            _field(field_name, descriptor, configured[field_name])
            for field_name, descriptor in UTILITY_FIELDS[name].items()
            if field_name in configured
        ]
        if fields:
            utilities.append({"name": name, "label": label, "fields": fields})
    return utilities


def check_form(
    config: ExperimentConfig,
    *,
    devices: Sequence[Device],
    user_name: str,
    experiment_id: str,
    values: Mapping[str, object],
    record_capacity: int | None = None,
) -> dict[str, Any]:
    """Validate scan form values without instrument or file access.

    Parameters
    ----------
    config : ExperimentConfig
        Loaded configuration.
    devices : sequence of Device
        Devices to scan, in order.
    user_name, experiment_id : str
        Names choosing the output folder.
    values : mapping
        Changed values keyed by setting path; omitted settings use defaults.
        Only these are recorded as overrides when the scan runs.
    record_capacity : int or None, optional
        Lock-in record limit in X/Y pairs, normally a constructed adapter's
        buffer_capacity; None skips the record-length check.

    Returns
    -------
    dict
        ok (bool); fields mapping each setting path to active (bool) and
        errors (list of str); errors mapping devices, user_name,
        experiment_id, and request to lists of messages for problems not tied
        to one setting; points, the number of wavelengths when valid,
        otherwise None.
    """
    request, unknown = form_request(
        config,
        devices=devices,
        user_name=user_name,
        experiment_id=experiment_id,
        values=values,
    )
    check = check_request(config, request, record_capacity=record_capacity)
    paths = _setting_paths(config)
    keys = {key: path for path, key in paths.items()}
    fields: dict[str, dict[str, Any]] = {
        path: {"active": key not in check.inactive, "errors": []}
        for path, key in paths.items()
    }
    errors: dict[str, list[str]] = {key: [] for key in FORM_ERROR_KEYS}
    errors[REQUEST_ERROR_KEY].extend(unknown)
    for key, error in check.errors:
        if key in keys:
            fields[keys[key]]["errors"].append(str(error))
        else:
            errors.setdefault(key, []).append(str(error))
    return {
        "ok": check.ok and not unknown,
        "fields": fields,
        "errors": errors,
        "points": None if check.resolved is None else len(check.resolved.wavelengths),
    }


def form_request(
    config: ExperimentConfig,
    *,
    devices: Sequence[Device],
    user_name: str,
    experiment_id: str,
    values: Mapping[str, object],
) -> tuple[ScanRequest, list[str]]:
    """Convert form values keyed by setting path into a scan request.

    Parameters
    ----------
    config : ExperimentConfig
        Loaded configuration.
    devices : sequence of Device
        Devices to scan, in order.
    user_name, experiment_id : str
        Names choosing the output folder.
    values : mapping
        Overrides keyed by setting path.

    Returns
    -------
    tuple
        The request, and messages for paths that are not configured settings
        (those values are left out of the request).
    """
    paths = _setting_paths(config)
    settings: dict[str, object] = {}
    led_currents: dict[str, Any] = {}
    unknown = []
    for path, value in values.items():
        key = paths.get(path)
        if key is None:
            unknown.append(f"unknown setting {path!r}")
        elif key.startswith("led_currents."):
            led_currents[key.removeprefix("led_currents.")] = value
        else:
            settings[key] = value
    return (
        ScanRequest(tuple(devices), user_name, experiment_id, settings, led_currents),
        unknown,
    )
