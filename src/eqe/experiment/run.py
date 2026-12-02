"""Explicit EQE sequencing using connected instrument role adapters."""

import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from ..instruments.assembly import Instruments
from ..instruments.base import Instrument
from ..instruments.filters import RCFilter
from ..instruments.roles import Chopper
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
from ..instruments.stopping import MeasurementStopped, check_stop
from .config import Device, ExperimentConfig, ScanRequest, resolve_request
from .reference import (
    ReferenceCandidate,
    ReferenceScan,
    check_reference_coverage,
    choose_references,
    find_reference_candidates,
    load_reference_scan,
    parse_reference_detector_eqe,
    reference_detector_assignments,
    reference_detector_for_device,
)
from .storage import (
    ScanStorage,
    StorageError,
    Warn,
    configuration_files,
    metadata_bytes,
    read_tree,
    run_at_locations,
    samples_bytes,
    summary_bytes,
    timestamp,
)
from .utilities import rest_chopper, rest_wavelength, set_chopper

PointCallback = Callable[[Mapping[str, object], Path, Path], None]
WarningCallback = Callable[[str], None]
StatusCallback = Callable[[str], None]

logger = logging.getLogger(__name__)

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
        Self-contained scan folder at the first save location, in configured
        order, that holds a complete copy.
    summary_file : pathlib.Path
        Incrementally saved summary TSV in directory.
    rows : tuple of dict
        Completed wavelength summaries; full buffers remain on disk.
    copies : mapping of pathlib.Path to pathlib.Path, optional
        Scan folder at every save location root that confirmed every write, in
        configured order.
    """

    directory: Path
    summary_file: Path
    rows: tuple[dict[str, object], ...]
    copies: Mapping[Path, Path] = field(default_factory=dict)


def _prepare_locations(
    config: ExperimentConfig,
    wavelengths: tuple[float, ...],
    experiment_path: Path,
    scan_path: Path,
    is_reference: bool,
    warn: Warn,
) -> tuple[tuple[Path, ...], dict[Path, str], dict[str, ReferenceScan]]:
    """Probe save locations and load references before any output is enabled.

    Each location is checked in its own timed thread: the experiment directory
    is created, a probe file is written and removed, and for DUT scans the
    completed reference records there are listed. References are chosen across
    locations and read into memory from the first location holding them.

    Parameters
    ----------
    config : ExperimentConfig
        Save locations, write timeout, and reference definitions.
    wavelengths : tuple of float
        Requested wavelengths in nm.
    experiment_path : pathlib.Path
        Relative USER_NAME/EXPERIMENT_ID path.
    scan_path : pathlib.Path
        Relative path of the scan folder about to be created, for warnings.
    is_reference : bool
        Whether this scan records a reference, needing no references itself.
    warn : callable
        Receives one message per unavailable location.

    Returns
    -------
    tuple
        Usable location roots in configured order, unavailable locations with
        reasons, and loaded references keyed by detector name.

    Raises
    ------
    StorageError
        If no location is reachable, or a chosen reference cannot be read.
    ValueError
        If reference records are malformed, missing, or lack coverage.
    """
    timeout = config.write_timeout

    def probe(root: Path) -> list[ReferenceCandidate]:
        """Check that a location is writable and list its reference candidates.

        Parameters
        ----------
        root : pathlib.Path
            Save location root.

        Returns
        -------
        list of ReferenceCandidate
            Completed references for this scan; empty for reference scans.
        """
        directory = root / experiment_path
        directory.mkdir(parents=True, exist_ok=True)
        marker = directory / f".eqe-probe-{uuid4().hex}"
        marker.write_bytes(b"")
        marker.unlink()
        if is_reference:
            return []
        return find_reference_candidates(config, wavelengths, directory)

    unavailable: dict[Path, str] = {}

    def mark(root: Path, error: BaseException) -> None:
        """Record and warn about one unreachable location.

        Parameters
        ----------
        root : pathlib.Path
            Save location root.
        error : BaseException
            Failure or timeout.
        """
        detail = str(error) or type(error).__name__
        unavailable[root] = detail
        warn(
            f"Save location {root} is unavailable ({detail}); scan folder "
            f"{scan_path.as_posix()} will be missing there"
        )

    candidates: dict[Path, list[ReferenceCandidate]] = {}
    for root, outcome in run_at_locations(
        config.output_directories, probe, timeout
    ).items():
        if isinstance(outcome, OSError):
            mark(root, outcome)
        elif isinstance(outcome, BaseException):
            raise outcome
        else:
            candidates[root] = outcome
    if not candidates:
        raise StorageError(
            "No save location is reachable: "
            + "; ".join(f"{root}: {reason}" for root, reason in unavailable.items())
        )
    references: dict[str, ReferenceScan] = {}
    if not is_reference:
        try:
            chosen = choose_references(config, wavelengths, candidates)
        except ValueError as exc:
            raise ValueError(f"{exc} in {experiment_path.as_posix()}") from None
        for name, (candidate, holders) in chosen.items():
            for root in holders:
                if root in unavailable:
                    continue
                directory = root / experiment_path / candidate.folder
                outcome = run_at_locations(
                    (root,),
                    lambda _, directory=directory: read_tree(directory),
                    timeout,
                )[root]
                if isinstance(outcome, OSError):
                    mark(root, outcome)
                elif isinstance(outcome, BaseException):
                    raise outcome
                else:
                    references[name] = load_reference_scan(
                        candidate, directory, outcome
                    )
                    break
            if name not in references:
                raise StorageError(
                    f"reference {name!r} could not be read from any save location"
                )
        check_reference_coverage(config, wavelengths, references)
    roots = tuple(root for root in candidates if root not in unavailable)
    if not roots:
        raise StorageError("No save location remained reachable")
    return roots, unavailable, references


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
    for wavelength in (*wavelengths, rest_wavelength(config)):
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
        fixed = config.instrument_settings("chopper")
        chopper.validate_frequency(settings["chopper_frequency"], fixed)
        rest_frequency, _ = rest_chopper(config)
        if rest_frequency is not None:
            chopper.validate_frequency(rest_frequency, fixed)


def _rest_chopper(chopper: Chopper, config: ExperimentConfig) -> None:
    """Restore the chopper's utility-default frequency and motor state.

    Parameters
    ----------
    chopper : Chopper
        Connected chopper adapter. Without a writable enabled control, only the
        frequency is restored.
    config : ExperimentConfig
        Configuration with optional chopper utility defaults.
    """
    frequency, enabled = rest_chopper(config)
    info = chopper.attributes.get("enabled")
    writable = info is not None and info.writable
    set_chopper(chopper, config, frequency, enabled if writable else None)


def _scan(
    instruments: Instruments,
    config: ExperimentConfig,
    device: Device,
    settings: Mapping[str, Any],
    led_currents: Mapping[str, float],
    wavelengths: tuple[float, ...],
    experiment_path: Path,
    on_point: PointCallback | None,
    requested_settings: Mapping[str, object],
    user_name: str,
    experiment_id: str,
    warn: Warn,
    stop: threading.Event | None = None,
    status: StatusCallback | None = None,
) -> ScanResult:
    """Save one device scan, then restore electrical outputs and the rest state.

    The rest state is the utility defaults: the monochromator wavelength and
    the chopper frequency and motor state (see eqe.experiment.utilities).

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
    experiment_path : pathlib.Path
        Relative USER_NAME/EXPERIMENT_ID path. The scan is mirrored to a new
        subdirectory of it at every reachable save location, and references
        come only from it.
    on_point : callable or None
        Called after each point is saved at one location or more, with row,
        scan directory, and samples path at the first confirming location.
    requested_settings : mapping
        Explicit caller overrides retained separately from resolved settings.
    user_name, experiment_id : str
        Validated operator name and experiment identifier recorded in metadata.
    warn : callable
        Receives at most one message per unavailable save location.
    stop : threading.Event or None, optional
        Stop request checked between steps and during lock-in waits. When set,
        the scan ends with MeasurementStopped after cleanup, and its metadata
        records status "interrupted" with stopped true.
    status : callable or None, optional
        Receives a short description of each step as it starts.

    Returns
    -------
    ScanResult
        Saved paths and summaries, without retaining raw buffers.
    """
    lock_in_amplifier = instruments.lock_in_amplifier
    monochromator = instruments.monochromator
    current_to_voltage_converter = instruments.current_to_voltage_converter
    if (
        lock_in_amplifier is None
        or monochromator is None
        or current_to_voltage_converter is None
    ):
        # run_experiment validates these roles before any scan.
        raise RuntimeError(
            "internal error: a scan needs a lock-in, monochromator, and current "
            "converter"
        )
    detector_name = reference_detector_for_device(config, device)
    is_reference = detector_name is not None
    assignments = (
        () if is_reference else reference_detector_assignments(config, wavelengths)
    )
    initial = configuration_files(
        config.source, config.configuration_text, config.resolved_configuration
    )
    if detector_name is not None:
        calibration = config.reference_detectors[detector_name].calibration_file
        initial["detector_eqe.csv"] = calibration.read_bytes()
        curve = parse_reference_detector_eqe(
            initial["detector_eqe.csv"].decode("utf-8"), str(calibration)
        )
        for wavelength in wavelengths:
            curve(wavelength)

    stem = f"{timestamp()}_{device.identifier}"
    scan_path = experiment_path / stem
    report = status or (lambda message: None)
    report(f"Checking save locations for {device.identifier}")
    roots, unavailable, references = _prepare_locations(
        config, wavelengths, experiment_path, scan_path, is_reference, warn
    )
    summary_name = f"{stem}.{'ref' if is_reference else 'eqe'}.tsv"
    for reference in references.values():
        for relative, content in reference.files.items():
            initial[f"references/{reference.directory.name}/{relative}"] = content
    storage = ScanStorage(roots, scan_path, config.write_timeout, warn, unavailable)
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
        "summary_file": summary_name,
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
        "save_locations": [str(root) for root in config.output_directories],
        # Shared with storage so each write records locations dropped so far.
        "unavailable_save_locations": storage.unavailable,
        "points": [],
        "status": "running",
    }
    rows: list[dict[str, object]] = []
    failures: list[BaseException] = []
    try:
        storage.create(
            {**initial, "metadata.json": metadata_bytes(metadata)},
            ("samples", "references"),
        )
    except BaseException:
        storage.finish()
        raise
    try:
        check_stop(stop)
        report(f"Selecting slot {device.slot} device {device.device_number}")
        _electrical_off(instruments)
        device_selector = instruments.device_selector
        if device_selector is None:
            # run_experiment checks for a device selector before any scan.
            raise RuntimeError("internal error: a scan needs a device selector")
        _assign(device_selector, "selection", (device.slot, device.device_number))

        report("Applying instrument settings")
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
        check_stop(stop)
        report("Enabling bias and LEDs")
        for name, led in instruments.led_drivers.items():
            _assign(led, "enabled", bool(led_currents[name] > 0))

        settling = (
            None if settings["auto_settle"] else settings["settling_time_constants"]
        )
        for index, wavelength in enumerate(wavelengths):
            check_stop(stop)
            progress = f"{wavelength:g} nm ({index + 1} of {len(wavelengths)})"
            report(f"Moving monochromator to {progress}")
            # A move is one instrument command and always completes.
            monochromator.wavelength = wavelength
            actual = monochromator.wavelength
            if not isclose(actual, wavelength, rel_tol=0, abs_tol=1e-6):
                raise RuntimeError(
                    f"Monochromator returned {actual} nm, requested {wavelength} nm"
                )
            check_stop(stop)
            report(f"Auto-ranging lock-in at {progress}")
            lock_in_amplifier.auto_range(stop=stop)
            report(f"Settling and acquiring at {progress}")
            acquisition = lock_in_amplifier.acquire(
                duration=settings["duration"] or None,
                settling_time_constants=settling,
                stop=stop,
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
            samples_name = f"samples/{index:06d}_{wavelength:g}nm.tsv"
            samples = samples_bytes(acquisition)
            metadata["points"].append(
                {
                    "wavelength_nm": wavelength,
                    "samples_file": samples_name,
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
            report(f"Saving {progress}")
            confirmed = storage.write(
                {
                    "metadata.json": metadata_bytes(metadata),
                    summary_name: summary_bytes(rows),
                },
                new_files={samples_name: samples},
            )
            if on_point is not None:
                directory = storage.directory(confirmed)
                on_point(
                    dict(row),
                    directory,
                    directory.joinpath(*PurePosixPath(samples_name).parts),
                )
        metadata["status"] = "complete"
    except BaseException as error:
        failures.append(error)
        metadata["status"] = "interrupted"
        metadata["error"] = str(error)
        metadata["stopped"] = isinstance(error, MeasurementStopped)
    finally:
        report("Switching outputs off and restoring the rest state")
        # Notes starting "Cleaning up" mark cleanup failures, as in sessions,
        # so callers can tell them from the scan's own failure.
        try:
            _electrical_off(instruments)
        except BaseException as error:
            error.add_note("Cleaning up electrical outputs after the scan")
            failures.append(error)
        try:
            monochromator.wavelength = rest_wavelength(config)
        except BaseException as error:
            error.add_note("Cleaning up: returning the monochromator to rest")
            failures.append(error)
        if instruments.chopper is not None:
            try:
                _rest_chopper(instruments.chopper, config)
            except BaseException as error:
                error.add_note("Cleaning up: restoring the chopper rest state")
                failures.append(error)
        metadata["finished_at"] = datetime.now(UTC).isoformat()
        try:
            storage.write({"metadata.json": metadata_bytes(metadata)})
        except BaseException as error:
            failures.append(error)
        finally:
            complete = storage.finish()
    if not complete and not failures:
        failures.append(StorageError("No save location holds a complete copy"))
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise BaseExceptionGroup("Scan and cleanup failed", failures)
    copies = {root: storage.directory(root) for root in complete}
    directory = copies[complete[0]]
    return ScanResult(directory, directory / summary_name, tuple(rows), copies)


def run_experiment(
    instruments: Instruments,
    config: ExperimentConfig,
    request: ScanRequest,
    *,
    on_point: PointCallback | None = None,
    on_warning: WarningCallback | None = None,
    stop: threading.Event | None = None,
    on_status: StatusCallback | None = None,
) -> tuple[ScanResult, ...]:
    """Measure ordered devices, selecting current references before each DUT.

    Connection ownership remains with the caller. On failure, stop the invocation,
    preserve completed data, and attempt electrical shutdown and restore the
    rest state: the utility-default monochromator wavelength, chopper frequency,
    and chopper motor state (stopped unless configured otherwise). No dark
    correction is performed.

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
        has been saved at one save location or more. Exceptions stop the run
        and trigger cleanup.
    on_warning : callable or None, optional
        Receives a message, at most once per save location per scan, when a
        location is unavailable or fails. Messages are also logged through the
        eqe.experiment.run logger.
    stop : threading.Event or None, optional
        Cooperative stop request, normally set from another thread. It is
        checked before each device and each step, and it ends lock-in settling,
        ranging, and record waits promptly. A monochromator move or other single
        instrument command already in progress completes first. Cleanup then
        runs as for any failure, and the remaining devices are skipped.
    on_status : callable or None, optional
        Receives a short description of each scan step as it starts, such as
        "Moving monochromator to 550 nm (3 of 41)". Called from the running
        thread; exceptions stop the run and trigger cleanup.

    Returns
    -------
    tuple of ScanResult
        Saved scan paths and summaries, without full raw buffers in memory.

    Raises
    ------
    MeasurementStopped
        If stop is set; the interrupted scan's data and metadata are kept.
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

    def warn(message: str) -> None:
        """Log a storage warning and pass it to the caller.

        Parameters
        ----------
        message : str
            Warning text.
        """
        logger.warning(message)
        if on_warning is not None:
            on_warning(message)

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
        check_stop(stop)
        results.append(
            _scan(
                instruments,
                config,
                device,
                resolved.settings,
                resolved.led_currents,
                resolved.wavelengths,
                resolved.experiment_path,
                on_point,
                requested_settings,
                request.user_name,
                request.experiment_id,
                warn,
                stop,
                on_status,
            )
        )
    return tuple(results)
