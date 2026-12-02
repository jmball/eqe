"""Exercise the HTTP/WebSocket API with fake instrument operations."""

import json
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from eqe.experiment.config import ExperimentConfig, load_experiment_config
from eqe.experiment.run import ScanResult
from eqe.instruments import wait_or_stop
from eqe.server.app import create_app

CONFIG = """
[instruments.mono]
driver = "virtual_sp2150"
mode = "virtual"
[instruments.chopper]
driver = "virtual_thorlabs_mc2000b"
mode = "virtual"
[instruments.mux]
driver = "direct"
mode = "hardware"
[instruments.mux.properties.mapping]
A = [1, 2, 3]

[utilities.monochromator.wavelength]
default = 550.0
minimum = 300.0
maximum = 1500.0
[utilities.chopper.frequency]
default = 280.0
minimum = 20.0
maximum = 1000.0
[utilities.chopper.enabled]
default = false

[experiment]
output_directories = ["share", "local"]
write_timeout = 2.0
[experiment.reference_detectors.ref_si]
sample_name = "ref_si"
device_number = 1
calibration_file = "si.csv"
[[experiment.intervals]]
start_nm = 300
stop_nm = 1100
reference_detector = "ref_si"
[experiment.settings.current_to_voltage_converter.bias]
default = 0
minimum = -1
maximum = 1
[experiment.settings.monochromator.start_nm]
default = 500
minimum = 300
maximum = 1100
[experiment.settings.monochromator.stop_nm]
default = 502
minimum = 300
maximum = 1100
[experiment.settings.monochromator.step_nm]
default = 1
minimum = 0.1
[experiment.settings.lock_in_amplifier.time_constant]
default = 0.1
[experiment.settings.lock_in_amplifier.filter_order]
default = 1
[experiment.settings.lock_in_amplifier.sample_rate]
default = 16
[experiment.settings.lock_in_amplifier.duration]
default = 1
minimum = 0
[experiment.settings.chopper.frequency]
default = 137
minimum = 20
maximum = 1000
"""


class FakeOperations:
    """Report scan progress like the real runner, under test control.

    Parameters
    ----------
    config : ExperimentConfig
        Loaded configuration.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.release = threading.Event()
        self.block = False
        self.error: BaseException | None = None
        self.points = 3
        self.saw_stop = False
        self.requests: list[Any] = []
        self.utilities: list[tuple[str, dict[str, object]]] = []

    def record_capacity(self) -> int:
        """Return a fixed record limit.

        Returns
        -------
        int
            X/Y pairs per record.
        """
        return 100

    def scan(
        self, request, *, on_point, on_warning, on_status, stop
    ) -> tuple[ScanResult, ...]:
        """Report steps and points, optionally block, then finish or fail.

        Parameters
        ----------
        request : ScanRequest
            Validated request.
        on_point, on_warning, on_status : callable
            Progress callbacks.
        stop : threading.Event
            Stop request.

        Returns
        -------
        tuple
            No saved scans.
        """
        self.requests.append(request)
        on_status("Checking save locations")
        on_warning("Save location share is unavailable")
        on_status("Selecting slot A device 1")
        try:
            for index in range(self.points):
                on_status(f"Settling and acquiring ({index + 1})")
                if self.block:
                    while not self.release.is_set():
                        wait_or_stop(0.01, stop)
                on_point(
                    {"wavelength_nm": 500.0 + index, "current_a": 1e-9},
                    Path("scan"),
                    Path("scan/samples/x.tsv"),
                )
        except BaseException:
            self.saw_stop = stop.is_set()
            raise
        if self.error is not None:
            raise self.error
        return ()

    def utility(self, name: str, values: Mapping[str, object]) -> dict[str, object]:
        """Record a utility and return its values.

        Parameters
        ----------
        name : str
            Utility name.
        values : mapping
            Resolved values.

        Returns
        -------
        dict
            Applied values.
        """
        self.utilities.append((name, dict(values)))
        if self.error is not None:
            raise self.error
        return dict(values)


@pytest.fixture
def setup(tmp_path: Path) -> Iterator[tuple[TestClient, FakeOperations, Path]]:
    """Serve the test configuration with fake operations.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Per-test directory supplied by pytest.

    Returns
    -------
    tuple
        Client, fake operations, and the configuration directory.
    """
    (tmp_path / "setup.toml").write_text(CONFIG, encoding="utf-8")
    (tmp_path / "si.csv").write_text("wavelength_nm,eqe\n300,0.5\n1100,0.5\n")
    config = load_experiment_config(tmp_path / "setup.toml")
    operations = FakeOperations(config)
    app = create_app(config, operations)
    with TestClient(app) as client:
        yield client, operations, tmp_path
    operations.release.set()


def form(sample: str = "ref_si", number: int = 1, **values: object) -> dict:
    """Build a scan form body.

    Parameters
    ----------
    sample : str, optional
        Sample name; default the reference sample.
    number : int, optional
        Device number.
    **values : object
        Overrides keyed by setting path with dots as double underscores.

    Returns
    -------
    dict
        JSON body.
    """
    return {
        "user_name": "alice",
        "experiment_id": "run-1",
        "device": {"sample_name": sample, "device_number": number, "slot": "A"},
        "values": {key.replace("__", "."): value for key, value in values.items()},
    }


def wait_idle(client: TestClient) -> dict:
    """Wait until no operation is running.

    Parameters
    ----------
    client : TestClient
        API client.

    Returns
    -------
    dict
        Final state.
    """
    for _ in range(500):
        state = client.get("/state").json()
        if not state["busy"]:
            return state
        time.sleep(0.01)
    raise AssertionError("operation did not finish")


def wait_for(client: TestClient, predicate) -> dict:
    """Wait until the state satisfies a condition.

    Parameters
    ----------
    client : TestClient
        API client.
    predicate : callable
        Receives the state and returns True when satisfied.

    Returns
    -------
    dict
        Matching state.
    """
    for _ in range(500):
        state = client.get("/state").json()
        if predicate(state):
            return state
        time.sleep(0.01)
    raise AssertionError("state never matched")


class ApiTests:
    """Check configuration, validation, exclusivity, stop, and outcomes."""

    def test_config_describes_forms(self, setup) -> None:
        """The client can build every input from /config."""
        client, _, _ = setup
        config = client.get("/config").json()
        assert [group["name"] for group in config["settings"]] == [
            "lock_in_amplifier",
            "current_to_voltage_converter",
            "monochromator",
            "chopper",
        ]
        assert [utility["name"] for utility in config["utilities"]] == [
            "monochromator",
            "chopper",
        ]
        assert config["devices"] == {
            "slots": {"A": [1, 2, 3]},
            "reference_samples": [
                {"detector": "ref_si", "sample_name": "ref_si", "device_number": 1}
            ],
        }
        assert config["record_capacity"] == 100
        assert config["name_pattern"]

    def test_check_reports_every_problem_and_missing_references(self, setup) -> None:
        """Form checks collect errors and refuse DUTs without references."""
        client, operations, _ = setup
        body = form("cell", 9, chopper__frequency=5000, lock_in_amplifier__duration=10)
        body["user_name"] = "a b"
        result = client.post("/scan/check", json=body).json()
        assert result["ok"] is False
        assert result["errors"]["user_name"] and result["errors"]["devices"]
        assert result["fields"]["chopper.frequency"]["errors"]
        assert (
            "record limit"
            in result["fields"]["lock_in_amplifier.duration"]["errors"][0]
        )
        dut = client.post("/scan/check", json=form("cell", 2)).json()
        assert dut["ok"] is False and dut["kind"] == "eqe"
        assert dut["references"][0]["available"] is False
        assert "measure the reference first" in dut["errors"]["request"][0]
        reference = client.post("/scan/check", json=form()).json()
        assert reference["ok"] is True and reference["kind"] == "reference"
        assert reference["points"] == 3
        response = client.post("/scan", json=form("cell", 2))
        assert response.status_code == 422
        assert operations.requests == []

    def test_check_without_a_device_reports_field_states(self, setup) -> None:
        """Forms can be checked before a device is chosen, but not started."""
        client, operations, _ = setup
        body = form(lock_in_amplifier__auto_settle=False)
        del body["device"]
        result = client.post("/scan/check", json=body).json()
        assert result["ok"] is False and result["errors"]["devices"]
        field = result["fields"]["lock_in_amplifier.settling_time_constants"]
        assert field["active"] is True
        assert client.post("/scan", json=body).status_code == 422
        assert operations.requests == []

    def test_one_operation_at_a_time_and_stop_from_any_client(self, setup) -> None:
        """A second operation is refused while busy; stop ends the first."""
        client, operations, _ = setup
        operations.block = True
        started = client.post("/scan", json=form(lock_in_amplifier__duration=0.5))
        assert started.status_code == 202
        operation = started.json()
        refused = client.post("/scan", json=form())
        assert refused.status_code == 409
        assert refused.json()["detail"]["operation"]["id"] == operation["id"]
        assert client.post("/utilities/chopper", json={}).status_code == 409
        state = wait_for(
            client, lambda s: s["operation"]["step"].startswith("Settling")
        )
        assert state["busy"] and state["run"]["kind"] == "reference"
        assert state["run"]["wavelengths"] == [500.0, 501.0, 502.0]
        assert state["operation"]["warnings"] == ["Save location share is unavailable"]
        assert client.post("/stop").json() == {"stopping": True}
        state = wait_idle(client)
        assert operations.saw_stop
        assert state["outcome"]["result"] == "stopped"
        assert state["run"]["result"] == "stopped"
        assert operations.requests[0].settings == {"duration": 0.5}
        assert client.post("/stop").status_code == 409

    def test_events_stream_progress_in_sequence(self, setup) -> None:
        """Events carry increasing sequence numbers matching the snapshot."""
        client, _, _ = setup
        start = client.get("/state").json()["sequence"]
        with client.websocket_connect("/events") as websocket:
            assert client.post("/scan", json=form()).status_code == 202
            events = []
            while (
                not events
                or events[-1]["type"] != "status"
                or events[-1]["data"]["busy"]
            ):
                events.append(websocket.receive_json())
        sequences = [event["sequence"] for event in events]
        assert sequences == list(range(start + 1, start + 1 + len(events)))
        kinds = [event["type"] for event in events]
        assert kinds[:2] == ["status", "run"]
        assert kinds.count("point") == 3
        assert "warning" in kinds and "outcome" in kinds
        outcome = next(event for event in events if event["type"] == "outcome")
        assert outcome["data"]["result"] == "completed"
        state = client.get("/state").json()
        assert state["sequence"] >= sequences[-1]
        assert [row["wavelength_nm"] for row in state["run"]["rows"]] == [
            500.0,
            501.0,
            502.0,
        ]

    def test_shutdown_is_not_held_up_by_connected_clients(self, tmp_path) -> None:
        """A real server stops promptly while an idle event client stays open."""
        uvicorn = pytest.importorskip("uvicorn")
        client_module = pytest.importorskip("websockets.sync.client")
        (tmp_path / "setup.toml").write_text(CONFIG, encoding="utf-8")
        (tmp_path / "si.csv").write_text("wavelength_nm,eqe\n300,0.5\n1100,0.5\n")
        config = load_experiment_config(tmp_path / "setup.toml")
        app = create_app(config, FakeOperations(config))
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        for _ in range(500):
            if server.started:
                break
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        with client_module.connect(f"ws://127.0.0.1:{port}/events"):
            time.sleep(0.2)
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive(), "server shutdown waited for the client"

    def test_scan_records_the_utility_rest_state(self, setup) -> None:
        """After a scan that reached the instruments, the rest state is known."""
        client, _, _ = setup
        client.post("/scan", json=form())
        state = wait_idle(client)
        assert state["utilities"]["monochromator"]["values"] == {"wavelength": 550.0}
        assert state["utilities"]["chopper"]["values"] == {
            "frequency": 280.0,
            "enabled": False,
        }
        assert state["utilities"]["chopper"]["by"] == "scan cleanup"

    def test_failures_and_cleanup_failures_are_distinguished(self, setup) -> None:
        """Cleanup failures raise an alert until acknowledged or cleaned up."""
        client, operations, _ = setup
        operations.error = RuntimeError("lock-in overload")
        client.post("/scan", json=form())
        state = wait_idle(client)
        assert state["outcome"]["result"] == "failed"
        assert "lock-in overload" in state["outcome"]["message"]
        assert state["alert"] is None

        cleanup = RuntimeError("LED output did not switch off")
        cleanup.add_note("Cleaning up electrical outputs after the scan")
        operations.error = BaseExceptionGroup("Scan and cleanup failed", [cleanup])
        client.post("/scan", json=form())
        state = wait_idle(client)
        assert state["outcome"]["result"] == "cleanup_failed"
        alert = state["alert"]
        assert "LED output did not switch off" in alert["failures"][0]
        assert state["utilities"]["monochromator"] is None
        assert client.post("/alerts/other/ack").status_code == 404
        assert client.post(f"/alerts/{alert['id']}/ack").json() == {
            "acknowledged": True
        }
        assert client.get("/state").json()["alert"] is None

        client.post("/scan", json=form())
        wait_idle(client)
        operations.error = None
        client.post("/scan", json=form())
        assert wait_idle(client)["alert"] is None

    def test_utilities_validate_apply_and_report(self, setup) -> None:
        """Utilities resolve defaults, record who applied them, and validate."""
        client, operations, _ = setup
        response = client.post(
            "/utilities/chopper", json={"user_name": "bob", "values": {"enabled": True}}
        )
        assert response.status_code == 202
        state = wait_idle(client)
        assert operations.utilities == [
            ("chopper", {"frequency": 280.0, "enabled": True})
        ]
        assert state["outcome"]["result"] == "completed"
        assert state["utilities"]["chopper"]["values"]["enabled"] is True
        assert state["utilities"]["chopper"]["by"] == "bob"
        invalid = client.post("/utilities/chopper", json={"values": {"frequency": 1}})
        assert invalid.status_code == 422
        assert client.post("/utilities/lamp", json={}).status_code == 404
        operations.error = RuntimeError("no response")
        client.post("/utilities/monochromator", json={})
        state = wait_idle(client)
        assert state["outcome"]["result"] == "failed"
        assert state["utilities"]["monochromator"] is None

    def test_folders_are_listed_across_locations(self, setup) -> None:
        """User and experiment folders merge across reachable locations."""
        client, _, root = setup
        (root / "share" / "alice" / "run-1").mkdir(parents=True)
        (root / "local" / "bob").mkdir(parents=True)
        (root / "local" / ".hidden").mkdir()
        assert client.get("/users").json() == {
            "names": ["alice", "bob"],
            "unreachable": {},
        }
        assert client.get("/users/alice/experiments").json()["names"] == ["run-1"]
        assert client.get("/users/a b/experiments").status_code == 422
        (root / "share" / "alice" / "run-1").rmdir()
        (root / "share" / "alice").rmdir()
        (root / "share").rmdir()
        (root / "share").write_text("unmounted")
        listing = client.get("/users").json()
        assert listing["names"] == ["bob"]
        assert str(root / "share") in listing["unreachable"]

    def test_shutdown_stops_and_waits_for_cleanup(self, tmp_path: Path) -> None:
        """Closing the server stops the running operation and waits for it."""
        (tmp_path / "setup.toml").write_text(CONFIG, encoding="utf-8")
        (tmp_path / "si.csv").write_text("wavelength_nm,eqe\n300,0.5\n1100,0.5\n")
        config = load_experiment_config(tmp_path / "setup.toml")
        operations = FakeOperations(config)
        operations.block = True
        app = create_app(config, operations)
        with TestClient(app) as client:
            client.post("/scan", json=form())
            wait_for(client, lambda s: s["operation"]["step"].startswith("Settling"))
        assert operations.saw_stop
        state = app.state.controller.snapshot()
        assert state["busy"] is False
        assert state["outcome"]["result"] == "stopped"
        json.dumps(state)
