"""Reference detector calibration, selection, and scan loading helpers."""

from __future__ import annotations

import csv
import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from .config import Device, ExperimentConfig


@dataclass(frozen=True)
class Curve:
    """Immutable piecewise-linear data curve with no extrapolation.

    Parameters
    ----------
    x : tuple of float
        Finite, nonnegative, strictly increasing coordinates.
    y : tuple of float
        Finite values corresponding to x.
    """

    x: tuple[float, ...]
    y: tuple[float, ...]

    def __post_init__(self) -> None:
        """Validate curve coordinates and values."""
        x = tuple(self.x)
        y = tuple(self.y)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        if len(x) != len(y) or not x:
            raise ValueError("curve x and y must have the same nonzero length")
        if any(not math.isfinite(v) for v in (*x, *y)):
            raise ValueError("curve values must be finite")
        if any(v < 0 for v in x):
            raise ValueError("curve x coordinates must be nonnegative")
        if any(a >= b for a, b in zip(x, x[1:])):
            raise ValueError("curve x coordinates must be strictly increasing")

    def __call__(self, x: float) -> float:
        """Interpolate one coordinate, requiring exact coverage.

        Parameters
        ----------
        x : float
        Coordinate to interpolate.

        Returns
        -------
        float
            Linearly interpolated value.

        Raises
        ------
        ValueError
            If the coordinate is non-finite or outside the curve domain.
        """
        if not math.isfinite(x) or x < self.x[0] or x > self.x[-1]:
            raise ValueError(f"coordinate {x!r} is outside curve coverage")
        if len(self.x) == 1:
            if x != self.x[0]:
                raise ValueError(f"coordinate {x!r} is outside curve coverage")
            return self.y[0]
        right = bisect_left(self.x, x)
        if self.x[right] == x:
            return self.y[right]
        left = right - 1
        fraction = (x - self.x[left]) / (self.x[left + 1] - self.x[left])
        return self.y[left] + fraction * (self.y[left + 1] - self.y[left])


@dataclass(frozen=True)
class ReferenceScan:
    """Loaded reference scan and its calibration snapshot.

    Parameters
    ----------
    directory : pathlib.Path
        Directory containing the selected scan record.
    metadata : mapping of str to object
        Parsed scan metadata.
    current : Curve
        Measured photocurrent in amperes against wavelength in nanometres.
    reference_detector_eqe : Curve
        Snapshotted fractional detector EQE against wavelength in nanometres.
    """

    directory: Path
    metadata: Mapping[str, object]
    current: Curve
    reference_detector_eqe: Curve


def load_reference_detector_eqe(path: Path) -> Curve:
    """Load a detector EQE calibration CSV.

    Parameters
    ----------
    path : pathlib.Path
        CSV containing wavelength_nm and eqe columns.

    Returns
    -------
    Curve
        Calibration in fractional EQE units.
    """
    rows: list[tuple[float, float]] = []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"wavelength_nm", "eqe"}.issubset(
            reader.fieldnames
        ):
            raise ValueError(f"{path}: expected wavelength_nm and eqe columns")
        for line, row in enumerate(reader, 2):
            try:
                rows.append((float(row["wavelength_nm"]), float(row["eqe"])))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: invalid calibration value") from exc
    if not rows:
        raise ValueError(f"{path}: calibration has no data rows")
    curve = Curve(tuple(x for x, _ in rows), tuple(y for _, y in rows))
    if any(y < 0 for y in curve.y):
        raise ValueError(f"{path}: detector EQE must be nonnegative")
    return curve


def reference_detector_assignments(
    config: ExperimentConfig, wavelengths: tuple[float, ...]
) -> tuple[str, ...]:
    """Assign requested wavelengths to reference detectors.

    A configured interval covering the whole requested span is preferred.
    Otherwise each point uses the first inclusive matching interval.

    Parameters
    ----------
    config : ExperimentConfig
        Experiment configuration containing detector intervals.
    wavelengths : tuple of float
        Requested wavelengths in nanometres.

    Returns
    -------
    tuple of str
        Detector name assigned to each input wavelength.
    """
    if not wavelengths:
        raise ValueError("at least one wavelength is required")
    intervals = config.intervals
    for interval in intervals:
        if interval.start_nm <= min(wavelengths) and interval.stop_nm >= max(
            wavelengths
        ):
            return (interval.reference_detector,) * len(wavelengths)
    result: list[str] = []
    for wavelength in wavelengths:
        match = next(
            (
                i.reference_detector
                for i in intervals
                if i.start_nm <= wavelength <= i.stop_nm
            ),
            None,
        )
        if match is None:
            raise ValueError(
                f"no reference detector covers wavelength {wavelength:g} nm"
            )
        result.append(match)
    return tuple(result)


def reference_detector_for_device(
    config: ExperimentConfig, device: Device
) -> str | None:
    """Find the calibrated detector identity associated with a measured device.

    Parameters
    ----------
    config : ExperimentConfig
        Configured reference devices and their calibration curves.
    device : Device
        Sample name and relative device number; mounting slot is irrelevant.

    Returns
    -------
    str or None
        Reference detector identifier, or None for an ordinary DUT device.
    """
    return next(
        (
            name
            for name, detector in config.reference_detectors.items()
            if (detector.sample_name, detector.device_number) == device.identity
        ),
        None,
    )


def select_references(
    config: ExperimentConfig, wavelengths: tuple[float, ...], experiment_directory: Path
) -> Mapping[str, ReferenceScan]:
    """Load the newest completed reference scan for each detector needed by a scan.

    Only reference scans saved beneath the scan's own experiment directory
    (output_directory/USER_NAME/EXPERIMENT_ID) are considered, so references
    measured for another user or experiment are never used. Only records whose
    status is "complete" are eligible: interrupted scans, and scans left
    "running" by a crashed process, are ignored. Newest is determined from
    timezone-aware started_at metadata, regardless of filesystem modification
    time.

    Parameters
    ----------
    config : ExperimentConfig
        Configuration containing reference detectors and intervals.
    wavelengths : tuple of float
        Requested scan wavelengths in nanometres.
    experiment_directory : pathlib.Path
        Experiment directory to search. A missing directory has no references.

    Returns
    -------
    mapping of str to ReferenceScan
        Selected reference scan keyed by detector name.
    """
    assignments = reference_detector_assignments(config, wavelengths)
    needed = dict.fromkeys(assignments)
    identities = {
        (
            config.reference_detectors[name].sample_name,
            config.reference_detectors[name].device_number,
        ): name
        for name in needed
    }
    sample_names = {sample_name for sample_name, _ in identities}
    candidates: dict[str, tuple[datetime, Path, dict[str, object]]] = {}
    root = experiment_directory
    for directory, subdirectories, filenames in root.walk():
        if "metadata.json" not in filenames:
            continue
        # Only a scan's own archive is excluded. A caller may legitimately name
        # the runtime experiment folder "references".
        if "references" in subdirectories:
            subdirectories.remove("references")
        metadata_path = directory / "metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"malformed reference metadata at {metadata_path}"
            ) from exc
        if not isinstance(metadata, dict) or metadata.get("kind") != "reference":
            continue
        if metadata.get("status") != "complete":
            continue
        try:
            sample_name = metadata["sample_name"]
            if not isinstance(sample_name, str) or not sample_name:
                raise ValueError("invalid sample_name")
            if sample_name not in sample_names:
                continue
            # Older numbered-device records used the key device.
            device_number = metadata.get("device_number", metadata.get("device"))
            if (
                isinstance(device_number, bool)
                or not isinstance(device_number, int)
                or device_number < 1
            ):
                raise ValueError("missing or invalid device_number in reference record")
            name = identities.get((sample_name, device_number))
            if name is None:
                continue
            started = datetime.fromisoformat(
                str(metadata["started_at"]).replace("Z", "+00:00")
            )
            if started.tzinfo is None or started.utcoffset() is None:
                raise ValueError("started_at must include a timezone")
            summary = metadata["summary_file"]
            calibration = metadata["calibration_file"]
            if (
                not isinstance(name, str)
                or not name
                or not isinstance(summary, str)
                or Path(summary).name != summary
            ):
                raise ValueError("invalid sample_name or summary_file")
            if (
                not isinstance(calibration, str)
                or Path(calibration).name != calibration
            ):
                raise ValueError("invalid calibration_file")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"malformed reference metadata at {metadata_path}: {exc}"
            ) from exc
        if name in needed and (name not in candidates or started > candidates[name][0]):
            candidates[name] = (started, metadata_path.parent, metadata)
    selected: dict[str, ReferenceScan] = {}
    for name in needed:
        if name not in candidates:
            raise ValueError(
                f"no completed reference scan found for detector {name!r} in "
                f"{experiment_directory}"
            )
        _, directory, metadata = candidates[name]
        summary_path = directory / str(metadata["summary_file"])
        current = _load_current_summary(summary_path)
        calibration_path = directory / str(metadata["calibration_file"])
        selected[name] = ReferenceScan(
            directory, metadata, current, load_reference_detector_eqe(calibration_path)
        )
        for wavelength, detector in zip(wavelengths, assignments):
            if detector == name:
                try:
                    value = current(wavelength)
                    eqe = selected[name].reference_detector_eqe(wavelength)
                except ValueError as exc:
                    raise ValueError(
                        f"reference {name!r} does not cover {wavelength:g} nm: {exc}"
                    ) from exc
                if value <= 0 or eqe <= 0:
                    raise ValueError(
                        f"reference {name!r} requires positive current and EQE at {wavelength:g} nm"
                    )
    return selected


def _load_current_summary(path: Path) -> Curve:
    """Read wavelength and current data from a reference summary TSV.

    Parameters
    ----------
    path : pathlib.Path
        Tab-separated summary with wavelength_nm and current_a columns.

    Returns
    -------
    Curve
        Measured current in amperes against wavelength in nanometres.
    """
    rows: list[tuple[float, float]] = []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not reader.fieldnames or not {"wavelength_nm", "current_a"}.issubset(
            reader.fieldnames
        ):
            raise ValueError(f"{path}: expected wavelength_nm and current_a columns")
        for line, row in enumerate(reader, 2):
            try:
                rows.append((float(row["wavelength_nm"]), float(row["current_a"])))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: invalid reference value") from exc
    if not rows:
        raise ValueError(f"{path}: reference summary has no data rows")
    return Curve(tuple(x for x, _ in rows), tuple(y for _, y in rows))
