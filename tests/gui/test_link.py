"""Tests of the shared server connection, without NiceGUI."""

import asyncio

import pytest

from eqe.gui.link import BackendLink, _Resync
from tests.gui.fake import FakeBackend


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests on asyncio.

    Returns
    -------
    str
        AnyIO backend name.
    """
    return "asyncio"


async def wait_until(condition, timeout: float = 2.0) -> None:
    """Wait for a condition to become true.

    Parameters
    ----------
    condition : callable
        Returns True when satisfied.
    timeout : float, optional
        Seconds to wait.
    """
    for _ in range(int(timeout / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met")


def started_link(backend: FakeBackend) -> BackendLink:
    """Create a link whose snapshot is already loaded.

    Parameters
    ----------
    backend : FakeBackend
        Fake server.

    Returns
    -------
    BackendLink
        Link with config and state set.
    """
    link = BackendLink(backend)
    link.config = backend.config
    link.state = backend.state | {"sequence": 0}
    return link


class LinkTests:
    """Check event application, ordering, and reconnection."""

    def test_events_update_the_mirrored_state(self) -> None:
        """Each event kind updates the snapshot and bumps the version."""
        link = started_link(FakeBackend())
        events = [
            (
                "status",
                {
                    "busy": True,
                    "operation": {
                        "id": "op",
                        "kind": "scan",
                        "utility": None,
                        "warnings": [],
                    },
                },
            ),
            ("run", {"operation_id": "op", "rows": [], "result": None}),
            (
                "point",
                {"index": 0, "row": {"wavelength_nm": 500.0}, "directory": "/d/scan"},
            ),
            ("warning", {"message": "share unavailable"}),
            (
                "outcome",
                {
                    "operation_id": "op",
                    "kind": "scan",
                    "utility": None,
                    "result": "completed",
                },
            ),
            ("alert", {"id": "a", "message": "m", "failures": []}),
            ("utilities", {"chopper": None}),
        ]
        for sequence, (kind, data) in enumerate(events, start=1):
            link.apply({"sequence": sequence, "type": kind, "data": data})
        state = link.state
        assert state is not None
        assert state["run"]["rows"] == [{"wavelength_nm": 500.0}]
        assert state["run"]["directories"] == ["/d/scan"]
        assert state["run"]["result"] == "completed"
        assert state["operation"]["warnings"] == ["share unavailable"]
        assert state["alert"]["id"] == "a"
        assert [notice["notice"] for notice in link.notices] == ["warning", "outcome"]
        assert link.notices[1]["kind"] == "scan"
        assert link.version == len(events)

    def test_old_events_are_ignored_and_gaps_resync(self) -> None:
        """Events already in the snapshot are skipped; a gap forces a reload."""
        link = started_link(FakeBackend())
        assert link.state is not None
        link.state["sequence"] = 5
        link.apply({"sequence": 5, "type": "alert", "data": {"id": "old"}})
        assert link.state["alert"] is None and link.version == 0
        with pytest.raises(_Resync):
            link.apply({"sequence": 7, "type": "alert", "data": {"id": "skipped"}})

    @pytest.mark.anyio
    async def test_connects_follows_and_reconnects(self) -> None:
        """The link loads the snapshot, follows events, and survives outages."""
        backend = FakeBackend()
        link = BackendLink(backend, retry_delay=0.01, max_delay=0.05)
        link.start()
        await wait_until(lambda: link.connected and backend.streams)
        backend.emit("alert", {"id": "a", "message": "m", "failures": []})
        await wait_until(
            lambda: link.state is not None and link.state["alert"] is not None
        )
        backend.disconnect()
        await wait_until(lambda: not link.connected)
        assert link.error
        backend.available = True
        backend.emit("alert", None)
        await wait_until(lambda: link.connected)
        assert link.state is not None and link.state["alert"] is None
        await link.stop()
