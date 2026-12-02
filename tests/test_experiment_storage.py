"""Tests for mirrored scan storage with failing and stalled save locations."""

import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from time import monotonic

import pytest

from eqe.experiment import storage
from eqe.experiment.storage import (
    ScanStorage,
    StorageError,
    location_stalled,
    run_at_locations,
)


@pytest.fixture
def release() -> Iterator[threading.Event]:
    """Provide an event that unblocks stalled writes when the test ends.

    Returns
    -------
    threading.Event
        Set during teardown so abandoned daemon threads can finish.
    """
    event = threading.Event()
    yield event
    event.set()


def blocking_writes(
    monkeypatch: pytest.MonkeyPatch, blocked: Path, release: threading.Event
) -> None:
    """Make writes beneath one location wait until released.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to wrap the storage write helper.
    blocked : pathlib.Path
        Location root whose writes block, as a stalled share would.
    release : threading.Event
        Event that lets blocked writes continue.
    """
    original = storage._write_files

    def write(directory: Path, files: Mapping[str, bytes], *, exclusive: bool) -> None:
        """Block for the stalled location, otherwise write normally.

        Parameters
        ----------
        directory : pathlib.Path
            Scan directory at one location.
        files : mapping
            Relative paths and contents.
        exclusive : bool
            Whether existing files are refused.
        """
        if directory.is_relative_to(blocked):
            release.wait()
        original(directory, files, exclusive=exclusive)

    monkeypatch.setattr(storage, "_write_files", write)


class StorageTests:
    """Exercise mirroring, single warnings, timeouts, and total failure."""

    def test_mirrors_every_write_to_all_locations(self, tmp_path: Path) -> None:
        """Each location receives identical files, and both are complete."""
        roots = (tmp_path / "share", tmp_path / "local")
        warnings: list[str] = []
        mirror = ScanStorage(roots, Path("alice/run/scan"), 5.0, warnings.append)
        assert mirror.create({"a.txt": b"one"}, ("samples",)) in roots
        mirror.write({"a.txt": b"two"}, new_files={"samples/1.tsv": b"x"})
        assert mirror.finish() == roots
        for root in roots:
            scan = root / "alice/run/scan"
            assert (scan / "a.txt").read_bytes() == b"two"
            assert (scan / "samples/1.tsv").read_bytes() == b"x"
            assert not list(scan.rglob("*.tmp"))
        assert warnings == []

    def test_failed_location_is_dropped_with_one_warning(self, tmp_path: Path) -> None:
        """Later writes continue elsewhere without repeating the warning."""
        share = tmp_path / "share"
        share.write_text("not a directory")
        local = tmp_path / "local"
        warnings: list[str] = []
        mirror = ScanStorage((share, local), Path("a/b/scan"), 5.0, warnings.append)
        assert mirror.create({"m.json": b"{}"}) == local
        for index in range(3):
            assert mirror.write({"m.json": str(index).encode()}) == local
        assert mirror.finish() == (local,)
        assert len(warnings) == 1
        assert str(share) in warnings[0] and "a/b/scan" in warnings[0]
        assert share in mirror.unavailable
        assert (local / "a/b/scan/m.json").read_bytes() == b"2"

    def test_stalled_location_does_not_block_and_is_dropped_after_timeout(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        release: threading.Event,
    ) -> None:
        """A hanging share delays nothing; it is dropped once overdue."""
        share, local = tmp_path / "share", tmp_path / "local"
        blocking_writes(monkeypatch, share, release)
        warnings: list[str] = []
        mirror = ScanStorage((share, local), Path("u/e/scan"), 0.3, warnings.append)
        started = monotonic()
        assert mirror.create({"m.json": b"{}"}) == local
        assert mirror.write({"m.json": b"1"}) == local
        assert monotonic() - started < 0.3
        assert warnings == []
        assert mirror.finish() == (local,)
        assert len(warnings) == 1 and "0.3 s" in warnings[0]
        assert location_stalled(share, 0.1)
        release.set()

    def test_no_reachable_location_raises(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        release: threading.Event,
    ) -> None:
        """A write fails once every location has failed or timed out."""
        failed = tmp_path / "failed"
        failed.write_text("file")
        stalled = tmp_path / "stalled"
        blocking_writes(monkeypatch, stalled, release)
        warnings: list[str] = []
        mirror = ScanStorage((failed, stalled), Path("u/e/s"), 0.2, warnings.append)
        with pytest.raises(StorageError, match="No save location"):
            mirror.create({"m.json": b"{}"})
        assert len(warnings) == 2
        assert mirror.finish() == ()

    def test_timed_operations_report_timeouts_and_skip_stalled_locations(
        self, tmp_path: Path, release: threading.Event
    ) -> None:
        """Probes run in parallel, time out, and skip locations still stalled."""
        slow, fast = tmp_path / "slow", tmp_path / "fast"

        def operation(root: Path) -> str:
            """Block for the slow location.

            Parameters
            ----------
            root : pathlib.Path
                Location root.

            Returns
            -------
            str
                Location name.
            """
            if root == slow:
                release.wait()
            return root.name

        started = monotonic()
        outcomes = run_at_locations((slow, fast), operation, 0.2)
        assert monotonic() - started < 1.0
        assert isinstance(outcomes[slow], TimeoutError)
        assert outcomes[fast] == "fast"
        again = run_at_locations((slow,), operation, 0.05)
        assert "earlier operation" in str(again[slow])
        release.set()
