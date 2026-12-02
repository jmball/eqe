"""Incremental TSV records mirrored to every reachable save location.

Scan files are prepared in memory by the scan thread and written by one
background writer thread per save location, so a stalled network share delays
neither the measurement nor its cleanup. A write counts as saved once at least
one location confirms it. A location that fails, or whose oldest pending write
is older than the write timeout, is dropped for the rest of the scan with a
single warning. Filesystem reads and probes run in timed background threads for
the same reason. Python cannot interrupt a thread blocked inside the operating
system, so stalled threads are abandoned as daemons, and a location with such a
thread is skipped until it finishes.
"""

import csv
import io
import json
import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, wait
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import Any

from ..instruments.acquisition import LockInAcquisition

Warn = Callable[[str], None]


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


class StorageError(RuntimeError):
    """No configured save location could store or provide the requested data."""


@dataclass
class _ThreadRecord:
    """Track one storage thread and the start of its current operation.

    Parameters
    ----------
    thread : threading.Thread
        Daemon thread performing filesystem work for one location.
    started : float or None, optional
        Monotonic start time of the current operation, or None while idle.
    """

    thread: threading.Thread
    started: float | None = None


_threads_lock = threading.Lock()
_location_threads: dict[Path, list[_ThreadRecord]] = {}


def _register(root: Path, record: _ThreadRecord) -> None:
    """Remember a storage thread for stall detection.

    Parameters
    ----------
    root : pathlib.Path
        Save location the thread works on.
    record : _ThreadRecord
        Thread and operation timing.
    """
    with _threads_lock:
        records = _location_threads.setdefault(root, [])
        records[:] = [item for item in records if item.thread.is_alive()]
        records.append(record)


def location_stalled(root: Path, timeout: float) -> bool:
    """Report whether an earlier operation on a location is still blocked.

    Parameters
    ----------
    root : pathlib.Path
        Save location.
    timeout : float
        Seconds after which an unfinished operation counts as stalled.

    Returns
    -------
    bool
        True if a live storage thread has been inside one operation for longer
        than timeout. Such a location is skipped instead of starting more
        threads that would block on it too.
    """
    now = monotonic()
    with _threads_lock:
        records = _location_threads.get(root, [])
        records[:] = [item for item in records if item.thread.is_alive()]
        return any(
            item.started is not None and now - item.started > timeout
            for item in records
        )


def run_at_locations[T](
    roots: Sequence[Path], function: Callable[[Path], T], timeout: float
) -> dict[Path, T | BaseException]:
    """Run one filesystem operation per location in parallel, with a timeout.

    Each call runs in its own daemon thread, so a stalled location cannot block
    the caller for longer than timeout. Locations with a stalled earlier
    operation are not attempted.

    Parameters
    ----------
    roots : sequence of pathlib.Path
        Save locations, in configured order.
    function : callable
        Receives a location root and returns a result or raises.
    timeout : float
        Seconds to wait, shared by all locations.

    Returns
    -------
    dict
        Result or exception for each root, in the given order. Unfinished
        operations are reported as TimeoutError and keep running in the
        background.
    """
    futures: dict[Path, Future[T]] = {}
    outcomes: dict[Path, T | BaseException] = {}
    for root in roots:
        if location_stalled(root, timeout):
            outcomes[root] = TimeoutError(
                "an earlier operation on this location has not finished"
            )
            continue
        future: Future[T] = Future()
        record = _ThreadRecord(threading.Thread(target=lambda: None), monotonic())

        def target(
            root: Path = root, future: Future[T] = future, record=record
        ) -> None:
            """Run the operation and publish its outcome.

            Parameters
            ----------
            root : pathlib.Path
                Location passed to the operation.
            future : concurrent.futures.Future
                Receives the result or exception.
            record : _ThreadRecord
                Timing record cleared when the operation ends.
            """
            try:
                future.set_result(function(root))
            except BaseException as error:
                future.set_exception(error)
            finally:
                record.started = None

        record.thread = threading.Thread(
            target=target, daemon=True, name=f"eqe-storage {root}"
        )
        _register(root, record)
        record.thread.start()
        futures[root] = future
    wait(futures.values(), timeout=timeout)
    for root, future in futures.items():
        if future.done():
            error = future.exception()
            outcomes[root] = error if error is not None else future.result()
        else:
            outcomes[root] = TimeoutError(
                f"no response within the {timeout:g} s write timeout"
            )
    return {root: outcomes[root] for root in roots}


def _write_files(
    directory: Path, files: Mapping[str, bytes], *, exclusive: bool
) -> None:
    """Write files beneath a directory, creating parents as needed.

    Parameters
    ----------
    directory : pathlib.Path
        Existing or creatable base directory.
    files : mapping of str to bytes
        Relative POSIX paths and contents.
    exclusive : bool
        Refuse to replace existing files. Otherwise each file is replaced
        atomically through a temporary file.
    """
    for relative, content in files.items():
        path = directory.joinpath(*PurePosixPath(relative).parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        if exclusive:
            with path.open("xb") as stream:
                stream.write(content)
        else:
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(path)


class _LocationWriter:
    """Apply one location's write jobs in order on a daemon thread.

    Parameters
    ----------
    root : pathlib.Path
        Save location root.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.error: BaseException | None = None
        self.pending: deque[tuple[float, Future[None]]] = deque()
        self._jobs: deque[tuple[Callable[[], None], Future[None]] | None] = deque()
        self._ready = threading.Condition()
        self._record = _ThreadRecord(
            threading.Thread(target=self._run, daemon=True, name=f"eqe-writer {root}")
        )
        _register(root, self._record)
        self._record.thread.start()

    def _run(self) -> None:
        """Process jobs until closed, skipping jobs after the first failure."""
        while True:
            with self._ready:
                while not self._jobs:
                    self._ready.wait()
                item = self._jobs.popleft()
            if item is None:
                return
            job, future = item
            if self.error is not None:
                future.set_exception(StorageError("location already failed"))
                continue
            self._record.started = monotonic()
            try:
                job()
            except BaseException as error:
                if self.error is None:
                    self.error = error
                future.set_exception(error)
            else:
                future.set_result(None)
            finally:
                self._record.started = None

    def submit(self, job: Callable[[], None]) -> Future[None]:
        """Queue a job after all earlier jobs for this location.

        Parameters
        ----------
        job : callable
            Filesystem operation for this location.

        Returns
        -------
        concurrent.futures.Future
            Completes when the job has run.
        """
        future: Future[None] = Future()
        self.pending.append((monotonic(), future))
        with self._ready:
            self._jobs.append((job, future))
            self._ready.notify()
        return future

    def overdue(self, timeout: float) -> bool:
        """Report whether the oldest unfinished job exceeded the timeout.

        Parameters
        ----------
        timeout : float
            Seconds allowed per job since it was queued.

        Returns
        -------
        bool
            True if an unfinished job is older than timeout.
        """
        while self.pending and self.pending[0][1].done():
            self.pending.popleft()
        return bool(self.pending) and monotonic() - self.pending[0][0] > timeout

    def close(self) -> None:
        """Stop the thread after its queued jobs; a blocked job keeps it alive."""
        with self._ready:
            self._jobs.append(None)
            self._ready.notify()


@dataclass
class ScanStorage:
    """Mirror one scan directory to several save locations.

    Parameters
    ----------
    roots : sequence of pathlib.Path
        Usable save locations in configured order.
    scan_path : pathlib.Path
        Scan directory relative to each location root.
    timeout : float
        Seconds to wait for a confirmation, and the age at which a location
        with an unfinished write is dropped.
    warn : callable
        Receives one message per dropped location. Called only from the thread
        using this object.
    unavailable : mapping of pathlib.Path to str, optional
        Locations already excluded for this scan, with reasons. They are
        reported in metadata but not warned about again.
    """

    roots: Sequence[Path]
    scan_path: Path
    timeout: float
    warn: Warn
    unavailable: dict[Path, str] = field(default_factory=dict)
    _writers: dict[Path, _LocationWriter] = field(init=False)

    def __post_init__(self) -> None:
        """Start a writer for each usable location."""
        self._writers = {root: _LocationWriter(root) for root in self.roots}

    @property
    def active(self) -> tuple[Path, ...]:
        """Return locations still receiving this scan, in configured order.

        Returns
        -------
        tuple of pathlib.Path
            Active location roots.
        """
        return tuple(self._writers)

    def directory(self, root: Path) -> Path:
        """Return this scan's directory at one location.

        Parameters
        ----------
        root : pathlib.Path
            Location root.

        Returns
        -------
        pathlib.Path
            Absolute scan directory.
        """
        return root / self.scan_path

    def _drop(self, root: Path, reason: BaseException | str) -> None:
        """Stop using a location and warn once.

        Parameters
        ----------
        root : pathlib.Path
            Location to drop.
        reason : BaseException or str
            Cause included in the warning and metadata.
        """
        writer = self._writers.pop(root)
        writer.error = writer.error or StorageError(str(reason))
        writer.close()
        detail = str(reason) or type(reason).__name__
        self.unavailable[root] = detail
        self.warn(
            f"Save location {root} is unavailable ({detail}); scan folder "
            f"{self.scan_path.as_posix()} is missing or incomplete there"
        )

    def _check(self) -> None:
        """Drop locations whose writes failed or exceeded the timeout."""
        for root, writer in list(self._writers.items()):
            if writer.error is not None:
                self._drop(root, writer.error)
            elif writer.overdue(self.timeout):
                self._drop(
                    root,
                    TimeoutError(f"a write did not finish within {self.timeout:g} s"),
                )

    def _submit(self, job: Callable[[Path], None]) -> Path:
        """Queue a job for every active location and wait for one success.

        Parameters
        ----------
        job : callable
            Receives the scan directory at one location.

        Returns
        -------
        pathlib.Path
            Root of the first location that completed the job.

        Raises
        ------
        StorageError
            If no location completed the job within the timeout.
        """
        self._check()
        futures = {
            writer.submit(lambda root=root: job(self.directory(root))): root
            for root, writer in self._writers.items()
        }
        deadline = monotonic() + self.timeout
        remaining = set(futures)
        while remaining:
            done, remaining = wait(
                remaining,
                timeout=max(0.0, deadline - monotonic()),
                return_when=FIRST_COMPLETED,
            )
            if not done:
                break
            for future in done:
                if future.exception() is None:
                    self._check()
                    return futures[future]
        self._check()
        for root in list(self._writers):
            self._drop(
                root, TimeoutError(f"a write did not finish within {self.timeout:g} s")
            )
        raise StorageError(
            "No save location could store scan data: "
            + "; ".join(
                f"{root}: {reason}" for root, reason in self.unavailable.items()
            )
        )

    def create(
        self, files: Mapping[str, bytes], directories: Sequence[str] = ()
    ) -> Path:
        """Create the new scan directory and its initial files everywhere.

        Parameters
        ----------
        files : mapping of str to bytes
            Relative POSIX paths and contents.
        directories : sequence of str, optional
            Relative subdirectories created even when empty.

        Returns
        -------
        pathlib.Path
            Root of the first location that confirmed.
        """

        def job(directory: Path) -> None:
            """Create the scan directory, failing if it exists.

            Parameters
            ----------
            directory : pathlib.Path
                Scan directory at one location.
            """
            directory.mkdir(parents=True, exist_ok=False)
            for name in directories:
                directory.joinpath(*PurePosixPath(name).parts).mkdir(
                    parents=True, exist_ok=True
                )
            _write_files(directory, files, exclusive=True)

        return self._submit(job)

    def write(
        self,
        files: Mapping[str, bytes],
        *,
        new_files: Mapping[str, bytes] | None = None,
    ) -> Path:
        """Write scan files at every active location as one ordered job.

        Parameters
        ----------
        files : mapping of str to bytes
            Relative POSIX paths and contents, each replaced atomically.
        new_files : mapping of str to bytes or None, optional
            Files written first that must not already exist, such as raw sample
            records published before the summary that refers to them.

        Returns
        -------
        pathlib.Path
            Root of the first location that confirmed.
        """

        def job(directory: Path) -> None:
            """Write new files, then replace the others.

            Parameters
            ----------
            directory : pathlib.Path
                Scan directory at one location.
            """
            if new_files:
                _write_files(directory, new_files, exclusive=True)
            _write_files(directory, files, exclusive=False)

        return self._submit(job)

    def finish(self) -> tuple[Path, ...]:
        """Wait for outstanding writes and release the writer threads.

        Returns
        -------
        tuple of pathlib.Path
            Locations, in configured order, that confirmed every write.
            Locations still writing after the timeout are dropped with a warning.
        """
        pending = [
            future
            for writer in self._writers.values()
            for _, future in writer.pending
            if not future.done()
        ]
        wait(pending, timeout=self.timeout)
        for root, writer in list(self._writers.items()):
            if writer.error is not None:
                self._drop(root, writer.error)
            elif any(not future.done() for _, future in writer.pending):
                self._drop(
                    root,
                    TimeoutError(f"writes did not finish within {self.timeout:g} s"),
                )
        complete = self.active
        for writer in self._writers.values():
            writer.close()
        self._writers.clear()
        return complete


def metadata_bytes(metadata: Mapping[str, object]) -> bytes:
    """Serialize scan metadata as indented JSON.

    Parameters
    ----------
    metadata : mapping
        JSON-compatible scan provenance and point acquisition settings.

    Returns
    -------
    bytes
        UTF-8 JSON with a trailing newline.
    """
    return (json.dumps(json_value(metadata), indent=2, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def samples_bytes(acquisition: LockInAcquisition) -> bytes:
    """Serialize a complete acquired record as TSV.

    Parameters
    ----------
    acquisition : LockInAcquisition
        Owned X/Y samples and relative sample times in seconds.

    Returns
    -------
    bytes
        UTF-8 TSV with time_s, x_v, and y_v columns.
    """
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter="\t")
    writer.writerow(("time_s", "x_v", "y_v"))
    writer.writerows(zip(acquisition.time, acquisition.x, acquisition.y))
    return stream.getvalue().encode("utf-8")


def summary_bytes(rows: list[dict[str, object]]) -> bytes:
    """Serialize all completed summary rows, excluding raw buffers.

    Parameters
    ----------
    rows : list of dict
        Summary records sharing the same ordered column names; nonempty.

    Returns
    -------
    bytes
        UTF-8 TSV with a header row.
    """
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def configuration_files(
    source: Path,
    source_text: Mapping[Path, str],
    resolved: Mapping[str, object],
) -> dict[str, bytes]:
    """Prepare original configuration sources and the fully resolved input data.

    Parameters
    ----------
    source : pathlib.Path
        Leaf configuration selected by the caller.
    source_text : mapping of Path to str
        Text snapshots captured at load time, in base-to-leaf order. Empty input
        reads only source for manually constructed configurations.
    resolved : mapping
        Validated, merged TOML input before conversion to configuration models.

    Returns
    -------
    dict of str to bytes
        configuration-sources/NAME for each source, configuration.toml (the
        leaf), and configuration.resolved.json, as relative POSIX paths.
    """
    snapshots = dict(source_text) or {source: source.read_text(encoding="utf-8")}
    files = {
        f"configuration-sources/{path.name}": text.encode("utf-8")
        for path, text in snapshots.items()
    }
    files["configuration.toml"] = snapshots[source].encode("utf-8")
    files["configuration.resolved.json"] = (
        json.dumps(json_value(resolved), indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    return files


def read_tree(directory: Path) -> dict[str, bytes]:
    """Read every file beneath a directory into memory.

    Parameters
    ----------
    directory : pathlib.Path
        Directory to read.

    Returns
    -------
    dict of str to bytes
        Contents keyed by relative POSIX path, excluding temporary files.
    """
    files: dict[str, bytes] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and not path.name.endswith(".tmp"):
            files[path.relative_to(directory).as_posix()] = path.read_bytes()
    return files
