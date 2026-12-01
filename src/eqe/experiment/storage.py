"""Incremental TSV records and self-contained scan provenance."""

import csv
import json
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from ..instruments.acquisition import LockInAcquisition


def timestamp() -> str:
    """Return a UTC timestamp suitable for folder names.

    Returns
    -------
    str
        UTC date and time including microseconds and a Z suffix.
    """
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def json_value(value: object) -> Any:
    """Convert configuration and measurement metadata to JSON values.

    Parameters
    ----------
    value : object
        Dataclass, mapping, enum, path, sequence, or JSON scalar.

    Returns
    -------
    object
        Portable representation without live instrument references.
    """
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    return value


def write_metadata(directory: Path, metadata: Mapping[str, object]) -> None:
    """Atomically replace scan metadata without exposing a partially written file.

    Parameters
    ----------
    directory : pathlib.Path
        Existing scan directory.
    metadata : mapping
        JSON-compatible scan provenance and point acquisition settings.
    """
    temporary = directory / "metadata.json.tmp"
    temporary.write_text(
        json.dumps(json_value(metadata), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(directory / "metadata.json")


def write_samples(path: Path, acquisition: LockInAcquisition) -> None:
    """Save a complete acquired record before publishing its summary row.

    Parameters
    ----------
    path : pathlib.Path
        New TSV file; an existing file is never overwritten.
    acquisition : LockInAcquisition
        Owned X/Y samples and relative sample times in seconds.
    """
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("time_s", "x_v", "y_v"))
        writer.writerows(zip(acquisition.time, acquisition.x, acquisition.y))


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    """Atomically publish all completed summary rows, excluding raw buffers.

    Parameters
    ----------
    path : pathlib.Path
        Destination .eqe.tsv or .ref.tsv file.
    rows : list of dict
        Summary records sharing the same ordered column names; nonempty.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_configuration(
    directory: Path,
    source: Path,
    source_text: Mapping[Path, str],
    resolved: Mapping[str, object],
) -> None:
    """Save original configuration sources and the fully resolved input data.

    Parameters
    ----------
    directory : pathlib.Path
        Existing scan directory.
    source : pathlib.Path
        Leaf configuration selected by the caller.
    source_text : mapping of Path to str
        Text snapshots captured at load time, in base-to-leaf order. Empty input
        reads only source for manually constructed configurations.
    resolved : mapping
        Validated, merged TOML input before conversion to configuration models.
    """
    snapshots = dict(source_text) or {source: source.read_text(encoding="utf-8")}
    originals = directory / "configuration-sources"
    originals.mkdir()
    for path, text in snapshots.items():
        (originals / path.name).write_bytes(text.encode("utf-8"))
    (directory / "configuration.toml").write_bytes(snapshots[source].encode("utf-8"))
    (directory / "configuration.resolved.json").write_text(
        json.dumps(json_value(resolved), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
