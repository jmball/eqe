"""Run the server end to end with the production virtual instruments."""

import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from eqe.experiment.config import load_experiment_config
from eqe.server.app import create_app

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def served(tmp_path: Path):
    """Serve an isolated copy of the virtual configuration.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Per-test directory supplied by pytest.

    Returns
    -------
    tuple
        Client, and the save location its server writes beneath.
    """
    for name in (
        "experiment.toml",
        "virtual-experiment.toml",
        "reference-si.csv",
        "reference-ge.csv",
    ):
        shutil.copy2(ROOT / "examples" / name, tmp_path / name)
    config = load_experiment_config(tmp_path / "virtual-experiment.toml")
    with TestClient(create_app(config)) as client:
        yield client, config.output_directories[0]


def form(sample: str, number: int, **values: object) -> dict:
    """Build a scan form body for user operator and experiment server-test.

    Parameters
    ----------
    sample : str
        Sample name.
    number : int
        Device number.
    **values : object
        Overrides keyed by setting path with dots as double underscores.

    Returns
    -------
    dict
        JSON body.
    """
    return {
        "user_name": "operator",
        "experiment_id": "server-test",
        "device": {"sample_name": sample, "device_number": number, "slot": "A"},
        "values": {key.replace("__", "."): value for key, value in values.items()},
    }


def wait(client: TestClient, condition, timeout: float = 60.0) -> dict:
    """Poll the state until a condition holds.

    Parameters
    ----------
    client : TestClient
        API client.
    condition : callable
        Receives the state and returns True when satisfied.
    timeout : float, optional
        Seconds to wait.

    Returns
    -------
    dict
        Matching state.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get("/state").json()
        if condition(state):
            return state
        time.sleep(0.02)
    raise AssertionError("state never matched")


def test_reference_then_dut_saves_and_reports_eqe(served) -> None:
    """A reference scan enables a DUT scan whose rows carry EQE."""
    client, output = served
    reference = client.post(
        "/scan", json=form("ref_si", 1, lock_in_amplifier__duration=0)
    )
    assert reference.status_code == 202, reference.text
    state = wait(client, lambda s: not s["busy"])
    assert state["outcome"]["result"] == "completed", state["outcome"]
    assert state["run"]["kind"] == "reference" and len(state["run"]["rows"]) == 2
    check = client.post("/scan/check", json=form("cell", 2)).json()
    assert check["ok"] and check["references"][0]["available"]
    assert (
        client.post(
            "/scan", json=form("cell", 2, lock_in_amplifier__duration=0)
        ).status_code
        == 202
    )
    state = wait(client, lambda s: not s["busy"])
    assert state["outcome"]["result"] == "completed", state["outcome"]
    assert all(row["eqe"] is not None for row in state["run"]["rows"])
    experiment = output / "operator" / "server-test"
    assert len(list(experiment.glob("*_cell_device_2/*.eqe.tsv"))) == 1
    assert state["utilities"]["monochromator"]["values"] == {"wavelength": 550.0}


def test_stop_mid_scan_cleans_up_promptly(served) -> None:
    """Stopping a long scan ends it soon, keeping saved points."""
    client, output = served
    started = client.post(
        "/scan",
        json=form(
            "ref_si",
            1,
            monochromator__stop_nm=600,
            lock_in_amplifier__duration=0.5,
        ),
    )
    assert started.status_code == 202, started.text
    wait(client, lambda s: s["run"] and len(s["run"]["rows"]) >= 1)
    requested = time.monotonic()
    assert client.post("/stop").status_code == 202
    state = wait(client, lambda s: not s["busy"])
    assert time.monotonic() - requested < 10.0
    assert state["outcome"]["result"] == "stopped"
    assert 1 <= len(state["run"]["rows"]) < 101
    (metadata,) = output.rglob("metadata.json")
    saved = json.loads(metadata.read_text())
    assert saved["status"] == "interrupted" and saved["stopped"] is True
    assert state["utilities"]["chopper"]["values"]["enabled"] is False


def test_utility_runs_on_its_own_role(served) -> None:
    """Utilities move the virtual monochromator and run the chopper."""
    client, _ = served
    assert (
        client.post(
            "/utilities/monochromator", json={"values": {"wavelength": 600}}
        ).status_code
        == 202
    )
    state = wait(client, lambda s: not s["busy"])
    assert state["outcome"]["result"] == "completed", state["outcome"]
    assert state["utilities"]["monochromator"]["values"] == {"wavelength": 600.0}
    assert (
        client.post(
            "/utilities/chopper", json={"values": {"enabled": True}}
        ).status_code
        == 202
    )
    state = wait(client, lambda s: not s["busy"])
    assert state["utilities"]["chopper"]["values"] == {
        "frequency": 280.0,
        "enabled": True,
    }
