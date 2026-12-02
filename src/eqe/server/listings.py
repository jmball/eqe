"""Read user, experiment, and reference information from save locations.

Every read uses the storage layer's timed per-location threads, so a stalled
network share answers "unreachable" after the write timeout instead of blocking
a request.
"""

from pathlib import Path
from typing import Any

from ..experiment.config import Device, ExperimentConfig, validate_name
from ..experiment.reference import (
    ReferenceCandidate,
    find_reference_candidates,
    load_reference_scan,
    reference_detector_assignments,
    reference_detector_for_device,
)
from ..experiment.storage import run_at_locations


def _reason(error: BaseException) -> str:
    """Describe a location failure briefly.

    Parameters
    ----------
    error : BaseException
        Failure or timeout.

    Returns
    -------
    str
        Message, or the exception type when it has none.
    """
    return str(error) or type(error).__name__


def list_folders(config: ExperimentConfig, relative: Path) -> dict[str, Any]:
    """List valid folder names beneath a path at every save location.

    Parameters
    ----------
    config : ExperimentConfig
        Save locations and write timeout.
    relative : pathlib.Path
        Path below each location, such as Path() for users or Path(USER) for
        that user's experiments.

    Returns
    -------
    dict
        names: sorted union of folder names that are valid path names;
        unreachable: location to reason, for locations that failed.
    """

    def names(root: Path) -> set[str]:
        """List valid folder names at one location.

        Parameters
        ----------
        root : pathlib.Path
            Save location root.

        Returns
        -------
        set of str
            Folder names; empty when the folder does not exist yet.
        """
        if root.exists() and not root.is_dir():
            raise NotADirectoryError(f"{root} is not a directory")
        directory = root / relative
        if not directory.is_dir():
            # Not created yet: the first scan for it creates the folder.
            return set()
        found = set()
        for path in directory.iterdir():
            try:
                if path.is_dir() and validate_name(path.name):
                    found.add(path.name)
            except ValueError:
                continue
        return found

    union: set[str] = set()
    unreachable: dict[str, str] = {}
    for root, outcome in run_at_locations(
        config.output_directories, names, config.write_timeout
    ).items():
        if isinstance(outcome, BaseException):
            unreachable[str(root)] = _reason(outcome)
        else:
            union |= outcome
    return {"names": sorted(union), "unreachable": unreachable}


def reference_status(
    config: ExperimentConfig,
    wavelengths: tuple[float, ...],
    experiment_path: Path,
    device: Device,
) -> dict[str, Any]:
    """Report which references a scan would use, without writing anything.

    Each chosen reference's summary and calibration files are read to check
    that it covers every wavelength assigned to it, as the scan will.

    Parameters
    ----------
    config : ExperimentConfig
        Reference definitions, save locations, and write timeout.
    wavelengths : tuple of float
        Scan wavelengths in nm.
    experiment_path : pathlib.Path
        Relative USER_NAME/EXPERIMENT_ID path.
    device : Device
        Device to scan.

    Returns
    -------
    dict
        kind: "reference" or "eqe"; references: for an EQE scan, one entry per
        needed detector with detector, available (a completed reference
        exists), usable (it also covers the scan), folder, and started_at;
        errors: problems that would stop the scan; unreachable: location to
        reason.
    """
    if reference_detector_for_device(config, device) is not None:
        return {"kind": "reference", "references": [], "errors": [], "unreachable": {}}
    errors: list[str] = []
    unreachable: dict[str, str] = {}
    candidates = {}
    for root, outcome in run_at_locations(
        config.output_directories,
        lambda root: find_reference_candidates(
            config, wavelengths, root / experiment_path
        ),
        config.write_timeout,
    ).items():
        if isinstance(outcome, OSError):
            unreachable[str(root)] = _reason(outcome)
        elif isinstance(outcome, BaseException):
            errors.append(_reason(outcome))
        else:
            candidates[root] = outcome
    references = []
    for detector in dict.fromkeys(reference_detector_assignments(config, wavelengths)):
        entry: dict[str, Any] = {
            "detector": detector,
            "available": False,
            "usable": False,
            "folder": None,
            "started_at": None,
        }
        # The same rule as the scan: the newest completed copy at any location.
        candidate = max(
            (
                item
                for found in candidates.values()
                for item in found
                if item.detector == detector
            ),
            key=lambda item: item.started,
            default=None,
        )
        if candidate is None:
            errors.append(
                f"No {detector} reference has been measured in "
                f"{experiment_path.as_posix()} yet. Measure it first."
            )
        else:
            problem = _coverage_problem(
                config, wavelengths, experiment_path, candidates, candidate
            )
            if problem is not None:
                errors.append(problem)
            entry.update(
                available=True,
                usable=problem is None,
                folder=candidate.folder,
                started_at=candidate.started.isoformat(),
            )
        references.append(entry)
    if not candidates and not errors:
        errors.append("no save location is reachable")
    return {
        "kind": "eqe",
        "references": references,
        "errors": errors,
        "unreachable": unreachable,
    }


def _coverage_problem(
    config: ExperimentConfig,
    wavelengths: tuple[float, ...],
    experiment_path: Path,
    candidates: dict[Path, list[ReferenceCandidate]],
    candidate: ReferenceCandidate,
) -> str | None:
    """Check that a chosen reference covers the wavelengths assigned to it.

    Parameters
    ----------
    config : ExperimentConfig
        Reference intervals, save locations, and write timeout.
    wavelengths : tuple of float
        Scan wavelengths in nm.
    experiment_path : pathlib.Path
        Relative USER_NAME/EXPERIMENT_ID path.
    candidates : dict
        Candidates found at each reachable location.
    candidate : ReferenceCandidate
        The chosen reference.

    Returns
    -------
    str or None
        Why the reference cannot be used, or None when it covers the scan.
    """
    names = (
        str(candidate.metadata["summary_file"]),
        str(candidate.metadata["calibration_file"]),
    )
    holders = [
        root
        for root, found in candidates.items()
        if any(item.folder == candidate.folder for item in found)
    ]

    def read(root: Path) -> dict[str, bytes]:
        """Read the reference's summary and calibration at one location.

        Parameters
        ----------
        root : pathlib.Path
            Save location root.

        Returns
        -------
        dict of str to bytes
            File contents by name.
        """
        directory = root / experiment_path / candidate.folder
        return {name: (directory / name).read_bytes() for name in names}

    for root, outcome in run_at_locations(holders, read, config.write_timeout).items():
        if isinstance(outcome, BaseException):
            continue
        directory = root / experiment_path / candidate.folder
        detector = candidate.detector
        try:
            reference = load_reference_scan(candidate, directory, outcome)
        except ValueError as error:
            return f"The {detector} reference cannot be read: {error}"
        needed = [
            wavelength
            for wavelength, name in zip(
                wavelengths, reference_detector_assignments(config, wavelengths)
            )
            if name == detector
        ]
        # Both the measured current and the detector calibration must cover it.
        low = max(reference.current.x[0], reference.reference_detector_eqe.x[0])
        high = min(reference.current.x[-1], reference.reference_detector_eqe.x[-1])
        outside = [wavelength for wavelength in needed if not low <= wavelength <= high]
        if outside:
            return (
                f"The {detector} reference covers {low:g}–{high:g} nm, but this "
                f"scan needs it from {min(needed):g} to {max(needed):g} nm. "
                f"Measure a new {detector} reference over this range, or shorten "
                "the scan."
            )
        for wavelength in needed:
            if (
                reference.current(wavelength) <= 0
                or reference.reference_detector_eqe(wavelength) <= 0
            ):
                return (
                    f"The {detector} reference has no signal at {wavelength:g} nm; "
                    "measure it again."
                )
        return None
    return f"The {candidate.detector} reference could not be read from any location"
