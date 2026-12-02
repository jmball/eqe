"""Reference detector calibration, selection, and scan loading helpers."""

from __future__ import annotations

import csv
import io
import json
import math
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

from .storage import read_tree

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
        Directory the selected scan record was read from.
    metadata : mapping of str to object
        Parsed scan metadata.
    current : Curve
        Measured photocurrent in amperes against wavelength in nanometres.
    reference_detector_eqe : Curve
        Snapshotted fractional detector EQE against wavelength in nanometres.
    files : mapping of str to bytes, optional
        Every file of the scan record keyed by relative POSIX path, read into
        memory so DUT scans can archive a copy without rereading a share.
    """

    directory: Path
    metadata: Mapping[str, object]
    current: Curve
    reference_detector_eqe: Curve
    files: Mapping[str, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class ReferenceCandidate:
    """A completed reference scan record found in one experiment directory.

    Parameters
    ----------
    detector : str
        Configured reference detector name matched by sample and device.
    folder : str
        Scan folder relative to the experiment directory, as a POSIX path.
        Copies of one scan at different save locations share this value.
    started : datetime
        Timezone-aware scan start time from metadata.
    metadata : mapping of str to object
        Parsed and checked scan metadata.
    """

    detector: str
    folder: str
    started: datetime
    metadata: Mapping[str, object]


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
    return parse_reference_detector_eqe(path.read_text(encoding="utf-8"), str(path))


def parse_reference_detector_eqe(text: str, label: str) -> Curve:
    """Parse detector EQE calibration CSV text.

    Parameters
    ----------
    text : str
        CSV containing wavelength_nm and eqe columns.
    label : str
        Source name used in error messages.

    Returns
    -------
    Curve
        Calibration in fractional EQE units.
    """
    rows: list[tuple[float, float]] = []
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames or not {"wavelength_nm", "eqe"}.issubset(
        reader.fieldnames
    ):
        raise ValueError(f"{label}: expected wavelength_nm and eqe columns")
    for line, row in enumerate(reader, 2):
        try:
            rows.append((float(row["wavelength_nm"]), float(row["eqe"])))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}:{line}: invalid calibration value") from exc
    if not rows:
        raise ValueError(f"{label}: calibration has no data rows")
    curve = Curve(tuple(x for x, _ in rows), tuple(y for _, y in rows))
    if any(y < 0 for y in curve.y):
        raise ValueError(f"{label}: detector EQE must be nonnegative")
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


def find_reference_candidates(
    config: ExperimentConfig,
    wavelengths: tuple[float, ...],
    experiment_directory: Path,
) -> list[ReferenceCandidate]:
    """Find completed reference scans needed by a scan in one experiment directory.

    Only records whose status is "complete" are candidates: interrupted scans,
    and scans left "running" by a crashed process, are ignored. Copies archived
    inside other scans' references folders are not searched.

    Parameters
    ----------
    config : ExperimentConfig
        Configuration containing reference detectors and intervals.
    wavelengths : tuple of float
        Requested scan wavelengths in nanometres.
    experiment_directory : pathlib.Path
        Directory to search (one save location's USER_NAME/EXPERIMENT_ID).
        A missing directory has no candidates.

    Returns
    -------
    list of ReferenceCandidate
        Candidates for the detectors that the wavelengths require.

    Raises
    ------
    ValueError
        If a completed reference record for a needed detector is malformed.
    """
    assignments = reference_detector_assignments(config, wavelengths)
    identities = {
        (
            config.reference_detectors[name].sample_name,
            config.reference_detectors[name].device_number,
        ): name
        for name in dict.fromkeys(assignments)
    }
    sample_names = {sample_name for sample_name, _ in identities}
    candidates: list[ReferenceCandidate] = []
    for directory, subdirectories, filenames in experiment_directory.walk():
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
            if not isinstance(summary, str) or Path(summary).name != summary:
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
        candidates.append(
            ReferenceCandidate(
                name,
                directory.relative_to(experiment_directory).as_posix(),
                started,
                metadata,
            )
        )
    return candidates


def choose_references(
    config: ExperimentConfig,
    wavelengths: tuple[float, ...],
    candidates: Mapping[Path, list[ReferenceCandidate]],
) -> dict[str, tuple[ReferenceCandidate, tuple[Path, ...]]]:
    """Choose the newest completed reference for each needed detector.

    Copies of the same scan at different save locations share a folder name and
    count as one scan. There is no fallback to an older scan when the newest
    lacks coverage.

    Parameters
    ----------
    config : ExperimentConfig
        Configuration containing reference detectors and intervals.
    wavelengths : tuple of float
        Requested scan wavelengths in nanometres.
    candidates : mapping of pathlib.Path to list of ReferenceCandidate
        Candidates found at each reachable location root, in configured order.

    Returns
    -------
    dict
        For each needed detector, the chosen candidate and the location roots
        holding a complete copy, in configured order.

    Raises
    ------
    ValueError
        If a needed detector has no completed reference scan.
    """
    needed = dict.fromkeys(reference_detector_assignments(config, wavelengths))
    chosen: dict[str, tuple[ReferenceCandidate, tuple[Path, ...]]] = {}
    for name in needed:
        best: ReferenceCandidate | None = None
        for found in candidates.values():
            for candidate in found:
                if candidate.detector == name and (
                    best is None or candidate.started > best.started
                ):
                    best = candidate
        if best is None:
            raise ValueError(f"no completed reference scan found for detector {name!r}")
        roots = tuple(
            root
            for root, found in candidates.items()
            if any(
                item.detector == name and item.folder == best.folder for item in found
            )
        )
        chosen[name] = (best, roots)
    return chosen


def load_reference_scan(
    candidate: ReferenceCandidate, directory: Path, files: Mapping[str, bytes]
) -> ReferenceScan:
    """Build a reference scan from a candidate and its files read into memory.

    Parameters
    ----------
    candidate : ReferenceCandidate
        Chosen candidate and its metadata.
    directory : pathlib.Path
        Scan directory the files were read from, used in messages.
    files : mapping of str to bytes
        Every file of the scan keyed by relative POSIX path.

    Returns
    -------
    ReferenceScan
        Parsed current and calibration curves with the archived files.
    """
    summary = str(candidate.metadata["summary_file"])
    calibration = str(candidate.metadata["calibration_file"])
    for name in (summary, calibration):
        if name not in files:
            raise ValueError(f"{directory / name}: reference file is missing")
    current = parse_current_summary(
        files[summary].decode("utf-8"), str(directory / summary)
    )
    eqe = parse_reference_detector_eqe(
        files[calibration].decode("utf-8"), str(directory / calibration)
    )
    return ReferenceScan(directory, candidate.metadata, current, eqe, files)


def check_reference_coverage(
    config: ExperimentConfig,
    wavelengths: tuple[float, ...],
    references: Mapping[str, ReferenceScan],
) -> None:
    """Require positive reference current and EQE at every assigned wavelength.

    Parameters
    ----------
    config : ExperimentConfig
        Configuration containing reference intervals.
    wavelengths : tuple of float
        Requested scan wavelengths in nanometres.
    references : mapping of str to ReferenceScan
        Loaded references by detector name.

    Raises
    ------
    ValueError
        If a reference does not cover a wavelength or is not positive there.
    """
    assignments = reference_detector_assignments(config, wavelengths)
    for wavelength, name in zip(wavelengths, assignments):
        reference = references[name]
        try:
            value = reference.current(wavelength)
            eqe = reference.reference_detector_eqe(wavelength)
        except ValueError as exc:
            raise ValueError(
                f"reference {name!r} does not cover {wavelength:g} nm: {exc}"
            ) from exc
        if value <= 0 or eqe <= 0:
            raise ValueError(
                f"reference {name!r} requires positive current and EQE at {wavelength:g} nm"
            )


def select_references(
    config: ExperimentConfig, wavelengths: tuple[float, ...], experiment_directory: Path
) -> Mapping[str, ReferenceScan]:
    """Load the newest completed reference scans from one experiment directory.

    This synchronous helper searches a single directory directly. The experiment
    runner instead searches every save location with timeouts and merges copies.
    Newest is determined from timezone-aware started_at metadata, regardless of
    filesystem modification time.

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

    Raises
    ------
    ValueError
        If a detector has no completed reference, or a reference lacks coverage.
    """
    candidates = find_reference_candidates(config, wavelengths, experiment_directory)
    try:
        chosen = choose_references(
            config, wavelengths, {experiment_directory: candidates}
        )
    except ValueError as exc:
        raise ValueError(f"{exc} in {experiment_directory}") from None
    selected = {}
    for name, (candidate, _) in chosen.items():
        directory = experiment_directory / candidate.folder
        selected[name] = load_reference_scan(candidate, directory, read_tree(directory))
    check_reference_coverage(config, wavelengths, selected)
    return selected


def parse_current_summary(text: str, label: str) -> Curve:
    """Parse wavelength and current data from reference summary TSV text.

    Parameters
    ----------
    text : str
        Tab-separated summary with wavelength_nm and current_a columns.
    label : str
        Source name used in error messages.

    Returns
    -------
    Curve
        Measured current in amperes against wavelength in nanometres.
    """
    rows: list[tuple[float, float]] = []
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter="\t")
    if not reader.fieldnames or not {"wavelength_nm", "current_a"}.issubset(
        reader.fieldnames
    ):
        raise ValueError(f"{label}: expected wavelength_nm and current_a columns")
    for line, row in enumerate(reader, 2):
        try:
            rows.append((float(row["wavelength_nm"]), float(row["current_a"])))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}:{line}: invalid reference value") from exc
    if not rows:
        raise ValueError(f"{label}: reference summary has no data rows")
    return Curve(tuple(x for x, _ in rows), tuple(y for _, y in rows))
