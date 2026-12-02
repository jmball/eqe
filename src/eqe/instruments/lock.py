"""A machine-wide lock so only one program at a time uses the instruments.

Two programs driving the same instruments interfere: one session's resets and
cleanup would act on the other's measurement. eqe-server holds this lock for its
whole lifetime, and the experiment CLI for each command, so a second one on the
same computer, under any user account, is refused instead.

The lock is an operating-system file lock (flock on Linux and macOS, msvcrt
locking on Windows), so it is released automatically when its holder exits or
crashes; a stale lock file never blocks anyone. Both work on a file opened
read-only, so the lock file may have been created by another account that
other users cannot write to, which is the default for files in Windows'
ProgramData. Who holds the lock is recorded in a separate file per account
beside it, written by the holder.

Default locations, shared by every account on the computer:

- Linux and macOS: /tmp/eqe-instruments.lock
- Windows: %ProgramData%\\eqe\\instruments.lock

Set experiment.instrument_lock in the configuration to use another path, such
as a folder an administrator has made writable for a lab group.
"""

import getpass
import json
import os
import re
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

WINDOWS = sys.platform == "win32"


def default_lock_path() -> Path:
    """Return the lock file shared by every account on this computer.

    Returns
    -------
    pathlib.Path
        /tmp/eqe-instruments.lock, or %ProgramData%\\eqe\\instruments.lock on
        Windows.
    """
    if WINDOWS:
        base = os.environ.get("PROGRAMDATA") or r"C:\ProgramData"
        return Path(base) / "eqe" / "instruments.lock"
    return Path("/tmp/eqe-instruments.lock")


class InstrumentsBusy(RuntimeError):
    """Another program already holds the instrument lock.

    Parameters
    ----------
    path : pathlib.Path
        Lock file.
    owner : dict or None
        What the holder recorded about itself, when readable.
    """

    def __init__(self, path: Path, owner: dict[str, Any] | None) -> None:
        self.path = path
        self.owner = owner
        super().__init__(describe_holder(owner))


def describe_holder(owner: Mapping[str, Any] | None) -> str:
    """Explain who is using the instruments and what to do.

    Parameters
    ----------
    owner : mapping or None
        Holder record: user, program, pid, started_at, and optional url.

    Returns
    -------
    str
        One-paragraph message for the refused user.
    """
    if not owner:
        who = "another program"
    else:
        started = owner.get("started_at", "")
        try:
            started = datetime.fromisoformat(started).astimezone().strftime("%H:%M")
        except (TypeError, ValueError):
            pass
        details = [f"PID {owner.get('pid', '?')}", f"started at {started}"]
        if owner.get("url"):
            details.append(str(owner["url"]))
        who = (
            f"{owner.get('program', 'a program')} run by "
            f"{owner.get('user', 'another user')} ({', '.join(details)})"
        )
    return (
        f"EQE is already using the instruments: {who}. Stop it first, with "
        "Ctrl-C in its window or by asking its user, then start again."
    )


def _lock(descriptor: int) -> bool:
    """Try to take an exclusive lock without waiting.

    Parameters
    ----------
    descriptor : int
        Open file descriptor, read-only or read-write.

    Returns
    -------
    bool
        True if the lock was taken.
    """
    if WINDOWS:
        import msvcrt

        os.lseek(descriptor, 0, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _unlock(descriptor: int) -> None:
    """Release a lock taken by _lock.

    Parameters
    ----------
    descriptor : int
        Locked file descriptor.
    """
    if WINDOWS:
        import msvcrt

        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_UN)


class InstrumentLock:
    """Hold the machine-wide instrument lock.

    Parameters
    ----------
    path : pathlib.Path or None, optional
        Lock file; default default_lock_path().
    program : str, optional
        Name recorded for other users, such as eqe-server.
    url : str or None, optional
        Address recorded for other users, such as the server URL.
    """

    def __init__(
        self,
        path: Path | None = None,
        *,
        program: str = "eqe",
        url: str | None = None,
    ) -> None:
        self.path = path or default_lock_path()
        self.program = program
        self.url = url
        self._descriptor: int | None = None
        self._owner_file: Path | None = None

    @property
    def held(self) -> bool:
        """Report whether this object holds the lock.

        Returns
        -------
        bool
            True between acquire() and release().
        """
        return self._descriptor is not None

    def _open(self) -> int:
        """Open the lock file, creating it and its folder when possible.

        Returns
        -------
        int
            File descriptor, read-write when allowed, otherwise read-only.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            return os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        except PermissionError:
            # Created by another account; locking works on a read-only file.
            return os.open(self.path, os.O_RDONLY)

    def _owner_path(self) -> Path:
        """Return this account's owner-record file beside the lock.

        Returns
        -------
        pathlib.Path
            LOCKNAME.USER.json, with the user name made file-safe.
        """
        user = re.sub(r"[^A-Za-z0-9._-]", "_", getpass.getuser()) or "user"
        return self.path.with_name(f"{self.path.name}.{user}.json")

    def acquire(self) -> None:
        """Take the lock without waiting, recording who holds it.

        Raises
        ------
        InstrumentsBusy
            If another program holds it.
        OSError
            If the lock file cannot be created or opened.
        """
        if self.held:
            return
        descriptor = self._open()
        if not _lock(descriptor):
            os.close(descriptor)
            raise InstrumentsBusy(self.path, read_holder(self.path))
        self._descriptor = descriptor
        record = {
            "user": getpass.getuser(),
            "program": self.program,
            "pid": os.getpid(),
            "started_at": datetime.now(UTC).isoformat(),
            "url": self.url,
        }
        owner = self._owner_path()
        try:
            temporary = owner.with_name(owner.name + ".tmp")
            temporary.write_text(json.dumps(record), encoding="utf-8")
            temporary.replace(owner)
            self._owner_file = owner
        except OSError:
            # The record only improves messages; the lock itself is what counts.
            self._owner_file = None

    def release(self) -> None:
        """Release the lock and remove this account's owner record."""
        if self._descriptor is None:
            return
        if self._owner_file is not None:
            try:
                self._owner_file.unlink()
            except OSError:
                pass
            self._owner_file = None
        try:
            _unlock(self._descriptor)
        finally:
            os.close(self._descriptor)
            self._descriptor = None

    def __enter__(self) -> Self:
        """Acquire on entering a with block.

        Returns
        -------
        InstrumentLock
            This lock, held.
        """
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release on leaving a with block.

        Parameters
        ----------
        exc_type, exc, traceback : object
            Exception details, if any.
        """
        self.release()


def read_holder(path: Path) -> dict[str, Any] | None:
    """Read the newest owner record beside a lock file.

    Parameters
    ----------
    path : pathlib.Path
        Lock file.

    Returns
    -------
    dict or None
        The most recently written record, or None when none is readable.
    """
    records = sorted(
        path.parent.glob(f"{path.name}.*.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    for record in records:
        try:
            data = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            return data
    return None


def check_available(path: Path | None = None) -> None:
    """Raise if another program holds the lock; leave it free otherwise.

    Parameters
    ----------
    path : pathlib.Path or None, optional
        Lock file; default default_lock_path().

    Raises
    ------
    InstrumentsBusy
        If the lock is held.
    """
    with InstrumentLock(path, program="check"):
        pass
