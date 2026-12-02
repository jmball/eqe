"""Explicit EQE sequencing using connected instrument role adapters."""

import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isclose, isfinite
from pathlib import Path
from typing import Any

from ..instruments.assembly import Instruments
from ..instruments.base import Instrument
from ..instruments.filters import RCFilter
from ..instruments.settings import (
    apply_setting as _assign,
)
from ..instruments.settings import (
    apply_settings,
    validate_settings,
)
from ..instruments.settings import (
    validate_setting as _setting,
)
from .config import Device, ExperimentConfig, ScanRequest, resolve_request
from .reference import (
    load_reference_detector_eqe,
    reference_detector_assignments,
    reference_detector_for_device,
    select_references,
)
from .storage import (
    timestamp,
    write_configuration,
    write_metadata,
    write_samples,
    write_summary,
)

PointCallback = Callable[[Mapping[str, object], Path, Path], None]

# Optional converter runtime settings, applied after its fixed settings.
CONVERTER_RUNTIME_SETTINGS = ("current_compliance",)


def _named_adapters(instruments: Instruments) -> dict[str, Instrument]:
    """Return every assembled adapter, including selected LEDs, by name.

    Parameters
    ----------
    instruments : Instruments
        Assembled adapters.

    Returns
    -------
    dict
        Adapters keyed by instrument name, in assembly order.
    """
    return {**instruments.adapters, **instruments.led_drivers}


def _fixed_settings(config: ExperimentConfig, name: str) -> Mapping[str, object]:
    """Return an assembled instrument's configured fixed settings.

    Parameters
    ----------
    config : ExperimentConfig
        Installation configuration.
    name : str
        Instrument name, as used for adapters.

    Returns
    -------
    Mapping[str, object]
        Settings in application order; empty for unconfigured instruments.
    """
    instrument = config.system.instruments.get(name)
    return {} if instrument is None else instrument.settings


@dataclass(frozen=True)
class ScanResult:
    """Locate a saved scan and retain its small summary records.

    Parameters
    ----------
    directory : pathlib.Path
        Self-contained scan folder.
    summary_file : pathlib.Path
        Incrementally saved summary TSV.
    rows : tuple of dict
        Completed wavelength summaries; full buffers remain on disk.
    """

    directory: Path
    summary_file: Path
    rows: tuple[dict[str, object], ...]


def _optional(instrument: Instrument, name: str, value: object) -> None:
    """Write an optional control only when it exists and is writable.

    Parameters
    ----------
    instrument : Instrument
        Connected adapter.
    name : str
        Optional control name.
    value : object
        Requested value.
    """
    info = instrument.attributes.get(name)
    if info is not None and info.writable:
        setattr(instrument, name, value)


def _electrical_off(instruments: Instruments) -> None:
    """Attempt every LED and converter shutdown, preserving all failures.

    Parameters
    ----------
    instruments : Instruments
        Connected adapters. Converter cleanup zeros bias before opening it.
    """
    failures: list[BaseException] = []
    for adapter in (
        *instruments.led_drivers.values(),
        instruments.current_to_voltage_converter,
    ):
        if adapter is not None:
            try:
                adapter.cleanup()
            except BaseException as error:
                failures.append(error)
    if failures:
        raise BaseExceptionGroup("Electrical output shutdown failed", failures)


def _validate_hardware(
    instruments: Instruments,
    config: ExperimentConfig,
    settings: Mapping[str, Any],
    led_currents: Mapping[str, float],
    wavelengths: tuple[float, ...],
) -> None:
    """Check supported settings and capacity before enabling any outputs.

    Parameters
    ----------
    instruments : Instruments
        Connected and initialized adapters.
    config : ExperimentConfig
        Installation settings.
    settings : mapping
        Resolved runtime settings.
    led_currents : mapping
        Requested currents in amperes by logical LED name.
    wavelengths : tuple of float
        Requested wavelengths in nm.
    """
    lock_in_amplifier = instruments.lock_in_amplifier
    monochromator = instruments.monochromator
    current_to_voltage_converter = instruments.current_to_voltage_converter
    if (
        lock_in_amplifier is None
        or monochromator is None
        or current_to_voltage_converter is None
    ):
        raise ValueError("EQE requires a lock-in, monochromator, and current converter")
    for name, adapter in _named_adapters(instruments).items():
        validate_settings(adapter, _fixed_settings(config, name))
    for wavelength in (*wavelengths, monochromator.alignment_wavelength):
        _setting(monochromator, "wavelength", wavelength)
    _setting(lock_in_amplifier, "sample_rate", settings["sample_rate"])
    duration = settings["duration"]
    rate = settings["sample_rate"]
    if duration * rate > lock_in_amplifier.buffer_capacity:
        raise ValueError(
            f"Duration {duration:g} s at {rate:g} samples/s exceeds buffer capacity "
            f"{lock_in_amplifier.buffer_capacity}; maximum duration is "
            f"{lock_in_amplifier.buffer_capacity / rate:g} s"
        )
    _setting(
        lock_in_amplifier,
        "low_pass_filter",
        RCFilter(settings["time_constant"], settings["filter_order"]),
    )
    for name in CONVERTER_RUNTIME_SETTINGS:
        if name in settings:
            _setting(current_to_voltage_converter, name, settings[name])
    if "gain" not in current_to_voltage_converter.attributes:
        raise ValueError("Current converter must expose conversion gain")
    gain = current_to_voltage_converter.gain
    if not isfinite(gain) or gain <= 0:
        raise ValueError("Conversion gain must be finite and positive")
    if "bias" in current_to_voltage_converter.attributes:
        _setting(current_to_voltage_converter, "bias", settings["bias"])
        _setting(current_to_voltage_converter, "bias", 0.0)
    elif settings["bias"] != 0:
        raise ValueError("Converter cannot apply the requested nonzero bias")
    if set(config.led_drivers) != set(instruments.led_drivers):
        raise ValueError(
            "Assemble exactly the LED drivers configured for the experiment"
        )
    for name, led in instruments.led_drivers.items():
        _setting(led, "current", led_currents[name])
        _setting(led, "enabled", bool(led_currents[name] > 0))
        voltage_limit = _fixed_settings(config, name).get("voltage_limit")
        if led_currents[name] > 0 and (
            isinstance(voltage_limit, bool)
            or not isinstance(voltage_limit, (int, float))
            or voltage_limit <= 0
        ):
            raise ValueError(
                f"LED {name} requires a positive voltage_limit in "
                f"instruments.{name}.settings"
            )
    chopper = instruments.chopper
    if chopper is not None:
        # Limits can depend on setup settings (such as a blade) not yet written.
        chopper.validate_frequency(
            settings["chopper_frequency"], config.instrument_settings("chopper")
        )


def _scan(
    instruments: Instruments,
    config: ExperimentConfig,
    device: Device,
    settings: Mapping[str, Any],
    led_currents: Mapping[str, float],
    wavelengths: tuple[float, ...],
    parent: Path,
    on_point: PointCallback | None,
    requested_settings: Mapping[str, object],
    user_name: str,
    experiment_id: str,
) -> ScanResult:
    """Save one device scan and restore electrical outputs and alignment wavelength.

    Parameters
    ----------
    instruments : Instruments
        Borrowed connected adapters.
    config : ExperimentConfig
        Installation settings and reference definitions.
    device : Device
        Sample name, relative device number, and mounting slot.
    settings, led_currents : mapping
        Validated resolved settings and currents in amperes.
    wavelengths : tuple of float
        Increasing requested wavelengths in nm.
    parent : pathlib.Path
        Experiment directory (output_directory/USER_NAME/EXPERIMENT_ID). The
        scan is saved in a new subdirectory, and references come only from here.
    on_point : callable or None
        Called after saving each summary, with row, scan directory, and samples path.
    requested_settings : mapping
        Explicit caller overrides retained separately from resolved settings.
    user_name, experiment_id : str
        Validated operator name and experiment identifier recorded in metadata.

    Returns
    -------
    ScanResult
        Saved paths and summaries, without retaining raw buffers.
    """
    lock_in_amplifier = instruments.lock_in_amplifier
    monochromator = instruments.monochromator
    current_to_voltage_converter = instruments.current_to_voltage_converter
    assert (
        lock_in_amplifier is not None
        and monochromator is not None
        and current_to_voltage_converter is not None
    )
    detector_name = reference_detector_for_device(config, device)
    is_reference = detector_name is not None
    references = {} if is_reference else select_references(config, wavelengths, parent)
    assignments = (
        () if is_reference else reference_detector_assignments(config, wavelengths)
    )
    calibration = None
    if is_reference:
        assert detector_name is not None
        calibration = config.reference_detectors[detector_name].calibration_file
        curve = load_reference_detector_eqe(calibration)
        for wavelength in wavelengths:
            curve(wavelength)

    stem = f"{timestamp()}_{device.identifier}"
    directory = parent / stem
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "samples").mkdir()
    (directory / "references").mkdir()
    summary = directory / f"{stem}.{'ref' if is_reference else 'eqe'}.tsv"
    if calibration is not None:
        shutil.copy2(calibration, directory / "detector_eqe.csv")
    for name, reference in references.items():
        shutil.copytree(
            reference.directory, directory / "references" / reference.directory.name
        )
    write_configuration(
        directory,
        config.source,
        config.configuration_text,
        config.resolved_configuration,
    )
    metadata: dict[str, Any] = {
        "format_version": 3,
        "configuration_sources": [
            f"configuration-sources/{path.name}" for path in config.configuration_text
        ],
        "resolved_configuration_file": "configuration.resolved.json",
        "configuration_source_file": str(config.source),
        "kind": "reference" if is_reference else "eqe",
        "user_name": user_name,
        "experiment_id": experiment_id,
        "sample_name": device.sample_name,
        "slot": device.slot,
        "device_number": device.device_number,
        "reference_detector": detector_name,
        "started_at": datetime.now(UTC).isoformat(),
        "summary_file": summary.name,
        "calibration_file": "detector_eqe.csv" if is_reference else None,
        "settings": dict(settings),
        "requested_settings": dict(requested_settings),
        "led_currents_a": dict(led_currents),
        "instrument_settings": {
            name: dict(_fixed_settings(config, name))
            for name in _named_adapters(instruments)
        },
        "references": {name: dict(ref.metadata) for name, ref in references.items()},
        "reference_copies": {
            name: f"references/{ref.directory.name}" for name, ref in references.items()
        },
        "instrument_modes": {
            name: adapter.mode.value for name, adapter in instruments.adapters.items()
        },
        "contains_simulation": instruments.contains_simulation,
        "points": [],
        "status": "running",
    }
    write_metadata(directory, metadata)
    rows: list[dict[str, object]] = []
    failures: list[BaseException] = []
    try:
        _electrical_off(instruments)
        device_selector = instruments.device_selector
        assert device_selector is not None
        _assign(device_selector, "selection", (device.slot, device.device_number))

        # Fixed installation settings, in configured order. Outputs are off, and
        # the chopper is stopped first because its blade and reference modes
        # change only while stopped.
        for name, adapter in _named_adapters(instruments).items():
            fixed = _fixed_settings(config, name)
            if fixed and adapter is instruments.chopper:
                _optional(adapter, "enabled", False)
            apply_settings(adapter, fixed)
        for name in CONVERTER_RUNTIME_SETTINGS:
            if name in settings:
                _assign(current_to_voltage_converter, name, settings[name])
        if "current_range" in current_to_voltage_converter.attributes:
            # Optional adapter attribute: the fixed measurement range in A.
            metadata["converter_current_range_a"] = getattr(
                current_to_voltage_converter, "current_range"
            )
        lock_in_amplifier.low_pass_filter = RCFilter(
            settings["time_constant"], settings["filter_order"]
        )
        lock_in_amplifier.sample_rate = settings["sample_rate"]
        if instruments.chopper is not None:
            _assign(instruments.chopper, "frequency", settings["chopper_frequency"])
            _optional(instruments.chopper, "enabled", True)
        for name, led in instruments.led_drivers.items():
            _assign(led, "current", led_currents[name])
        if "bias" in current_to_voltage_converter.attributes:
            _assign(current_to_voltage_converter, "bias", settings["bias"])
        _optional(current_to_voltage_converter, "bias_enabled", True)
        for name, led in instruments.led_drivers.items():
            _assign(led, "enabled", bool(led_currents[name] > 0))

        settling = (
            None if settings["auto_settle"] else settings["settling_time_constants"]
        )
        for index, wavelength in enumerate(wavelengths):
            monochromator.wavelength = wavelength
            actual = monochromator.wavelength
            if not isclose(actual, wavelength, rel_tol=0, abs_tol=1e-6):
                raise RuntimeError(
                    f"Monochromator returned {actual} nm, requested {wavelength} nm"
                )
            lock_in_amplifier.auto_range()
            acquisition = lock_in_amplifier.acquire(
                duration=settings["duration"] or None,
                settling_time_constants=settling,
            )
            gain = current_to_voltage_converter.gain
            if not isfinite(gain) or gain <= 0:
                raise ValueError("Conversion gain must be finite and positive")
            row: dict[str, Any] = {
                "wavelength_nm": wavelength,
                "x_v": acquisition.mean_x,
                "y_v": acquisition.mean_y,
                "r_v": acquisition.magnitude,
                "phase_deg": acquisition.phase,
                "gain_v_per_a": gain,
                "current_a": acquisition.magnitude / gain,
            }
            if not is_reference:
                reference_detector = assignments[index]
                reference = references[reference_detector]
                ref_current = reference.current(wavelength)
                ref_eqe = reference.reference_detector_eqe(wavelength)
                row.update(
                    reference_detector=reference_detector,
                    reference_current_a=ref_current,
                    reference_eqe=ref_eqe,
                    eqe=ref_eqe * row["current_a"] / ref_current,
                )
            samples_path = directory / "samples" / f"{index:06d}_{wavelength:g}nm.tsv"
            write_samples(samples_path, acquisition)
            metadata["points"].append(
                {
                    "wavelength_nm": wavelength,
                    "samples_file": str(samples_path.relative_to(directory)),
                    "sample_count": len(acquisition.x),
                    "sample_rate": acquisition.sample_rate,
                    "requested_duration": acquisition.requested_duration,
                    "started_at": acquisition.started_at,
                    "timestamps_inferred": acquisition.timestamps_inferred,
                    "low_pass_filter": acquisition.low_pass_filter,
                    "reference_frequency": acquisition.reference_frequency,
                    "detection_frequency": acquisition.detection_frequency,
                    "auxiliary": dict(acquisition.auxiliary),
                    "settings": dict(acquisition.settings),
                    "settling_time_constants": settling,
                    "equivalent_noise_bandwidth_hz": acquisition.equivalent_noise_bandwidth,
                    "nyquist_frequency_hz": acquisition.nyquist_frequency,
                    "twice_detection_alias_frequency_hz": acquisition.twice_detection_alias_frequency,
                    "twice_detection_attenuation_db": acquisition.twice_detection_attenuation_db,
                    "nyquist_attenuation_db": acquisition.nyquist_attenuation_db,
                }
            )
            del acquisition
            rows.append(row)
            write_metadata(directory, metadata)
            write_summary(summary, rows)
            if on_point is not None:
                on_point(dict(row), directory, samples_path)
        metadata["status"] = "complete"
    except BaseException as error:
        failures.append(error)
        metadata["status"] = "interrupted"
        metadata["error"] = str(error)
    finally:
        try:
            _electrical_off(instruments)
        except BaseException as error:
            failures.append(error)
        try:
            monochromator.wavelength = monochromator.alignment_wavelength
        except BaseException as error:
            failures.append(error)
        metadata["finished_at"] = datetime.now(UTC).isoformat()
        try:
            write_metadata(directory, metadata)
        except BaseException as error:
            failures.append(error)
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise BaseExceptionGroup("Scan and cleanup failed", failures)
    return ScanResult(directory, summary, tuple(rows))


def run_experiment(
    instruments: Instruments,
    config: ExperimentConfig,
    request: ScanRequest,
    *,
    on_point: PointCallback | None = None,
) -> tuple[ScanResult, ...]:
    """Measure ordered devices, selecting current references before each DUT.

    Connection ownership remains with the caller. On failure, stop the invocation,
    preserve completed data, and attempt electrical shutdown and monochromator
    alignment. The chopper remains running. No dark correction is performed.

    Parameters
    ----------
    instruments : Instruments
        Already connected and initialized adapters, normally borrowed from a session.
    config : ExperimentConfig
        Validated installation settings, limits, storage, and reference definitions.
    request : ScanRequest
        Ordered device identities, user name, experiment ID, and overrides of
        TOML defaults. Scans are saved beneath
        output_directory/USER_NAME/EXPERIMENT_ID.
    on_point : callable or None, optional
        Receives summary row, scan directory, and samples path after each point
        has been saved. Exceptions stop the run and trigger cleanup.

    Returns
    -------
    tuple of ScanResult
        Saved scan paths and summaries, without full raw buffers in memory.
    """
    resolved = resolve_request(config, request)
    _validate_hardware(
        instruments,
        config,
        resolved.settings,
        resolved.led_currents,
        resolved.wavelengths,
    )
    device_selector = instruments.device_selector
    if device_selector is None:
        raise ValueError("EQE requires a device selector; use the direct driver")
    for device in resolved.devices:
        device_selector.validate_selection((device.slot, device.device_number))
        _setting(device_selector, "selection", (device.slot, device.device_number))
    parent = resolved.experiment_directory
    requested_settings = dict(request.settings)
    if (
        resolved.settings["auto_settle"]
        and "settling_time_constants" in requested_settings
    ):
        # An ignored value need not be numeric or JSON-compatible. Preserve its
        # representation without allowing it to interfere with automatic settling.
        requested_settings["settling_time_constants"] = repr(
            requested_settings["settling_time_constants"]
        )
    results = []
    for device in resolved.devices:
        results.append(
            _scan(
                instruments,
                config,
                device,
                resolved.settings,
                resolved.led_currents,
                resolved.wavelengths,
                parent,
                on_point,
                requested_settings,
                request.user_name,
                request.experiment_id,
            )
        )
    return tuple(results)
