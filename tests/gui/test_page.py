"""Drive the generated page with NiceGUI's simulated user and a fake server."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from eqe.gui.link import BackendLink
from eqe.gui.page import CHECK_DELAY, build_root
from tests.gui.fake import FakeBackend, check_ok

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests on asyncio.

    Returns
    -------
    str
        AnyIO backend name.
    """
    return "asyncio"


@asynccontextmanager
async def opened(backend: FakeBackend) -> AsyncGenerator[tuple[User, BackendLink]]:
    """Open the page connected to a fake server.

    Parameters
    ----------
    backend : FakeBackend
        Fake server.

    Returns
    -------
    async context manager
        Yields the simulated user and the shared link.
    """
    link = BackendLink(backend, retry_delay=0.01, max_delay=0.05)
    async with user_simulation(root=build_root(link)) as user:
        await user.open("/")
        await user.should_see("Connected", retries=100)
        yield user, link
    await link.stop()


async def settle() -> None:
    """Let debounced checks and the refresh timer run."""
    await asyncio.sleep(CHECK_DELAY + 0.4)


def one(user: User, marker: str) -> Any:
    """Return the single element with a marker.

    Parameters
    ----------
    user : User
        Simulated user.
    marker : str
        Element marker.

    Returns
    -------
    nicegui.element.Element
        The element.
    """
    (element,) = user.find(marker=marker).elements
    return element


async def fill(
    user: User, sample: str = "cell", slot: str = "B", device: int = 2
) -> None:
    """Enter names and a device as a person would.

    Parameters
    ----------
    user : User
        Simulated user.
    sample : str, optional
        Sample name typed into the slot's sample select.
    slot : str, optional
        Slot key.
    device : int, optional
        Device number to choose.
    """
    user.find(marker="user_name").trigger("update:model-value", "alice")
    await asyncio.sleep(0.1)
    user.find(marker="experiment_id").trigger("update:model-value", "run-1")
    user.find(marker=f"sample_{slot}").trigger("update:model-value", sample)
    one(user, f"device_{slot}").value = device
    await settle()


def charts(user: User) -> list[ui.echart]:
    """Return the page's charts in order: current, then EQE.

    Parameters
    ----------
    user : User
        Simulated user.

    Returns
    -------
    list of nicegui.ui.echart
        Charts.
    """
    assert user.client is not None
    return [
        element
        for element in user.client.layout.descendants()
        if isinstance(element, ui.echart)
    ]


def scan_checks(backend: FakeBackend) -> list[Any]:
    """Return the bodies of every form check so far.

    Parameters
    ----------
    backend : FakeBackend
        Fake server.

    Returns
    -------
    list
        Request bodies.
    """
    return [body for method, path, body in backend.requests if path == "/scan/check"]


def operation(kind: str = "scan", **extra: Any) -> dict[str, Any]:
    """Describe a running operation.

    Parameters
    ----------
    kind : str, optional
        scan or utility.
    **extra : object
        Overrides.

    Returns
    -------
    dict
        Operation.
    """
    return {
        "id": "op",
        "kind": kind,
        "utility": None,
        "user_name": "alice",
        "started_at": "2026-12-02T12:00:00+00:00",
        "step": "Settling and acquiring at 500 nm (1 of 3)",
        "stopping": False,
        "warnings": [],
    } | extra


async def test_page_is_generated_from_the_description() -> None:
    """Every described field, slot, and utility appears, including unknown ones."""
    async with opened(FakeBackend()) as (user, _):
        for text in (
            "Time constant",
            "Automatic settling",
            "Start wavelength",
            "Lamp power",
            "Sample in slot A",
            "Sample in slot B",
            "Chopper",
            "Frequency",
            "Motor running",
        ):
            await user.should_see(text)
        options = one(user, "lock_in_amplifier.time_constant").options
        assert options == {0.01: "10 ms", 0.1: "100 ms", 1.0: "1 s"}
        # Units are suffixes; limits are hints; values in section summaries.
        assert one(user, "lamp.power").props["suffix"] == "W"
        start = one(user, "monochromator.start_nm")
        assert start.props["hint"] == "Allowed 300 nm – 1100 nm"
        await user.should_see("All at configured defaults")
        assert one(user, "device_A").options == [1, 2, 3]
        assert one(user, "user_name").options == ["alice"]


async def test_server_dependencies_apply_before_a_device_is_chosen() -> None:
    """Inactive fields are disabled from the start, and Start waits for a device."""
    backend = FakeBackend()
    async with opened(backend) as (user, _):
        await settle()
        assert scan_checks(backend)[-1]["device"] is None
        assert not one(user, "lock_in_amplifier.settling_time_constants").enabled
        # Nothing is marked as an error before the user touches it, but Start
        # always says what it still needs.
        await user.should_see(
            "To start, choose a sample, enter a user name, enter an experiment ID."
        )
        await user.should_not_see("Enter a user name")
        assert not one(user, "start").enabled


async def test_reference_sample_fixes_device_and_one_sample_is_chosen() -> None:
    """A reference sample selects its device; choosing another slot clears it."""
    async with opened(FakeBackend()) as (user, _):
        user.find(marker="sample_A").trigger("update:model-value", "ref_si")
        await settle()
        device = one(user, "device_A")
        assert device.value == 1 and not device.enabled
        user.find(marker="sample_B").trigger("update:model-value", "cell")
        await settle()
        assert one(user, "sample_A").value is None
        assert one(user, "device_A").enabled


async def test_form_sends_changes_and_follows_server_dependencies() -> None:
    """Only changed values are sent; inactive fields are disabled."""
    backend = FakeBackend()
    async with opened(backend) as (user, _):
        await fill(user)
        body = scan_checks(backend)[-1]
        assert body["user_name"] == "alice" and body["experiment_id"] == "run-1"
        assert body["device"] == {
            "sample_name": "cell",
            "device_number": 2,
            "slot": "B",
        }
        assert body["values"] == {}
        assert not one(user, "lock_in_amplifier.settling_time_constants").enabled
        assert one(user, "start").enabled
        one(user, "monochromator.start_nm").value = 400
        one(user, "lock_in_amplifier.auto_settle").value = False
        await settle()
        assert scan_checks(backend)[-1]["values"] == {
            "monochromator.start_nm": 400,
            "lock_in_amplifier.auto_settle": False,
        }
        assert one(user, "lock_in_amplifier.settling_time_constants").enabled
        await user.should_see("3 wavelengths")
        await user.should_see("Uses the ref_si reference from ref-scan")
        assert one(user, "start").text == "Start EQE scan"
        await user.should_see("2 changed from the defaults")
        user.find(marker="reset:monochromator.start_nm").click()
        await settle()
        assert one(user, "monochromator.start_nm").value == 500.0
        assert scan_checks(backend)[-1]["values"] == {
            "lock_in_amplifier.auto_settle": False
        }


async def test_server_errors_are_shown_and_block_start() -> None:
    """Field and form errors from the server mark inputs and disable Start."""
    backend = FakeBackend()

    def failing(body: Any) -> tuple[int, Any]:
        """Report a field error and a form error.

        Parameters
        ----------
        body : object
            Form.

        Returns
        -------
        tuple
            Check result.
        """
        status, result = check_ok(body)
        result["ok"] = False
        result["fields"]["lamp.power"]["errors"] = ["lamp.power is above maximum 5"]
        result["errors"]["request"] = ["start_nm must not exceed stop_nm"]
        return status, result

    backend.handlers[("POST", "/scan/check")] = failing
    async with opened(backend) as (user, _):
        await fill(user)
        await user.should_see("lamp.power is above maximum 5")
        await user.should_see("start_nm must not exceed stop_nm")
        assert one(user, "lamp.power").props.get("error") is True
        assert not one(user, "start").enabled


async def test_failed_checks_are_reported() -> None:
    """An unexpected check response is shown, and Start stays disabled."""
    backend = FakeBackend()
    backend.handlers[("POST", "/scan/check")] = lambda body: (500, None)
    async with opened(backend) as (user, _):
        await fill(user)
        await user.should_see("The server could not check the form (HTTP 500)")
        assert not one(user, "start").enabled


async def test_busy_state_stop_and_live_points() -> None:
    """While busy, editing is disabled, Stop works, and points are plotted."""
    backend = FakeBackend()
    async with opened(backend) as (user, _):
        await fill(user)
        user.find(marker="start").click()
        await settle()
        start = [body for method, path, body in backend.requests if path == "/scan"]
        assert start and start[0]["device"]["sample_name"] == "cell"
        backend.emit("status", {"busy": True, "operation": operation()})
        backend.emit(
            "run",
            {
                "operation_id": "op",
                "user_name": "alice",
                "experiment_id": "run-1",
                "device": {"sample_name": "cell", "device_number": 2, "slot": "B"},
                "kind": "eqe",
                "wavelengths": [500.0, 501.0, 502.0],
                "rows": [],
                "directories": [],
                "result": None,
            },
        )
        backend.emit(
            "point",
            {
                "index": 0,
                "row": {"wavelength_nm": 500.0, "current_a": 2e-9, "eqe": 0.5},
                "directory": "/data/share/alice/run-1/scan-folder",
            },
        )
        await settle()
        await user.should_see("Settling and acquiring at 500 nm (1 of 3)")
        assert not one(user, "start").enabled
        assert not one(user, "monochromator.start_nm").enabled
        assert not one(user, "apply_chopper").enabled
        assert one(user, "stop").enabled
        await user.should_see("Scanning · 1/3")
        await user.should_see("1 of 3 points")
        await user.should_see("2 nA")
        await user.should_see("50 %")
        await user.should_see("alice/run-1/scan-folder")
        assert one(user, "start").text == "Instruments in use"
        plots = charts(user)
        assert plots[0].options["series"][0]["data"] == [[500.0, 2e-9]]
        assert plots[1].options["series"][0]["data"] == [[500.0, 50.0]]
        assert plots[0].options["xAxis"]["min"] == 500.0
        user.find(marker="stop").click()
        await settle()
        assert ("POST", "/stop", None) in backend.requests
        backend.emit(
            "outcome",
            {
                "operation_id": "op",
                "kind": "scan",
                "utility": None,
                "result": "stopped",
                "message": "Stop requested",
                "warnings": [],
                "at": "2026-12-02T12:00:05+00:00",
            },
        )
        backend.emit("status", {"busy": False, "operation": None})
        await settle()
        await user.should_see("cell · device 2")
        assert one(user, "run_result").text == "Stopped"
        await user.should_see("Stopped at")
        assert one(user, "start").enabled
        assert one(user, "start").text == "Start EQE scan"
        assert not one(user, "stop").enabled


async def test_reference_runs_explain_the_empty_eqe_plot() -> None:
    """A reference scan shows why there is no EQE."""
    backend = FakeBackend()
    async with opened(backend) as (user, _):
        backend.emit(
            "run",
            {
                "operation_id": "op",
                "device": {"sample_name": "ref_si", "device_number": 1, "slot": "A"},
                "kind": "reference",
                "wavelengths": [500.0],
                "rows": [],
                "result": None,
            },
        )
        await settle()
        plots = charts(user)
        note = plots[1].options["graphic"][0]["style"]["text"]
        assert note == "EQE is not calculated for reference scans"
        await user.should_see("Reference scan")
        assert plots[1].options["xAxis"]["min"] == 499.0


async def test_cleanup_alert_is_shown_until_acknowledged() -> None:
    """The cleanup-failure banner lists failures and posts the acknowledgement."""
    backend = FakeBackend()
    async with opened(backend) as (user, _):
        backend.emit(
            "alert",
            {
                "id": "a1",
                "message": "Cleanup failed: outputs may still be on.",
                "failures": ["RuntimeError: LED stuck"],
                "at": None,
            },
        )
        await settle()
        await user.should_see("Cleanup failed: outputs may still be on.")
        await user.should_see("RuntimeError: LED stuck")
        user.find(marker="acknowledge").click()
        await settle()
        assert ("POST", "/alerts/a1/ack", None) in backend.requests
        backend.emit("alert", None)
        await settle()
        await user.should_not_see("Cleanup failed: outputs may still be on.")


async def test_unreachable_server_disables_everything_including_stop() -> None:
    """Without the server, no control can send a request."""
    backend = FakeBackend()
    async with opened(backend) as (user, link):
        backend.emit("status", {"busy": True, "operation": operation()})
        await settle()
        assert one(user, "stop").enabled
        backend.disconnect()
        await settle()
        await user.should_see("Server unreachable")
        assert not one(user, "stop").enabled
        assert not one(user, "start").enabled
        assert not one(user, "apply_chopper").enabled
        backend.available = True
        backend.emit("status", {"busy": False, "operation": None})
        for _ in range(50):
            if link.connected:
                break
            await asyncio.sleep(0.05)
        await settle()
        await user.should_see("Connected")


async def test_utility_apply_sends_every_field_and_tracks_state() -> None:
    """Apply sends all staged values; differences from the applied state show."""
    backend = FakeBackend()
    async with opened(backend) as (user, _):
        await user.should_see("Last applied: unknown")
        user.find(marker="user_name").trigger("update:model-value", "alice")
        one(user, "frequency").value = 300
        user.find(marker="apply_chopper").click()
        await settle()
        applied = [
            body
            for method, path, body in backend.requests
            if path == "/utilities/chopper"
        ]
        assert applied == [
            {"user_name": "alice", "values": {"frequency": 300, "enabled": False}}
        ]
        backend.emit(
            "utilities",
            {
                "chopper": {
                    "values": {"frequency": 300.0, "enabled": False},
                    "at": "2026-12-02T12:00:00+00:00",
                    "by": "alice",
                }
            },
        )
        await settle()
        await user.should_see("Last applied: Frequency 300 Hz, Motor running off")
        await user.should_not_see("Not applied yet")
        one(user, "enabled").value = True
        await settle()
        await user.should_see("Not applied yet")
