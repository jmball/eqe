"""An in-memory stand-in for eqe-server used by GUI tests."""

import asyncio
import copy
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any

from eqe.gui.backend import BackendUnavailable

Handler = Callable[[Any], tuple[int, Any]]


def field(
    path: str,
    label: str,
    unit: str = "",
    kind: str = "float",
    default: Any = 0.0,
    minimum=None,
    maximum=None,
    choices=(),
) -> dict[str, Any]:
    """Describe one field as the server does.

    Parameters
    ----------
    path : str
        Setting path.
    label, unit, kind : str
        Label, unit, and type name.
    default : object
        Default value.
    minimum, maximum : float or None
        Limits.
    choices : sequence
        Allowed values.

    Returns
    -------
    dict
        Field description.
    """
    return {
        "path": path,
        "label": label,
        "unit": unit,
        "type": kind,
        "default": default,
        "minimum": minimum,
        "maximum": maximum,
        "choices": list(choices),
    }


CONFIG: dict[str, Any] = {
    "settings": [
        {
            "name": "lock_in_amplifier",
            "label": "Lock-in amplifier",
            "fields": [
                field(
                    "lock_in_amplifier.time_constant",
                    "Time constant",
                    "s",
                    default=0.1,
                    choices=(0.01, 0.1, 1.0),
                ),
                field(
                    "lock_in_amplifier.auto_settle",
                    "Automatic settling",
                    kind="bool",
                    default=True,
                ),
                field(
                    "lock_in_amplifier.settling_time_constants",
                    "Manual settling",
                    "time constants",
                    default=None,
                    minimum=0.0,
                ),
            ],
        },
        {
            "name": "monochromator",
            "label": "Monochromator",
            "fields": [
                field(
                    "monochromator.start_nm",
                    "Start wavelength",
                    "nm",
                    default=500.0,
                    minimum=300.0,
                    maximum=1100.0,
                ),
                field(
                    "monochromator.stop_nm",
                    "Stop wavelength",
                    "nm",
                    default=502.0,
                    minimum=300.0,
                    maximum=1100.0,
                ),
            ],
        },
        {
            # Not a real library setting: the page must render it anyway.
            "name": "lamp",
            "label": "Lamp",
            "fields": [field("lamp.power", "Lamp power", "W", default=2.0)],
        },
    ],
    "utilities": [
        {
            "name": "chopper",
            "label": "Chopper",
            "fields": [
                field(
                    "frequency",
                    "Frequency",
                    "Hz",
                    default=280.0,
                    minimum=20.0,
                    maximum=1000.0,
                ),
                field("enabled", "Motor running", kind="bool", default=False),
            ],
        }
    ],
    "devices": {
        "slots": {"A": [1, 2, 3], "B": [1, 2]},
        "reference_samples": [
            {"detector": "ref_si", "sample_name": "ref_si", "device_number": 1}
        ],
    },
    "name_pattern": "[A-Za-z0-9_-][A-Za-z0-9._-]{0,63}",
    "output_directories": ["/data/share", "/data/local"],
    "record_capacity": 16383,
    "write_timeout": 10.0,
}


def idle_state() -> dict[str, Any]:
    """Return an idle server state.

    Returns
    -------
    dict
        State snapshot with sequence 0.
    """
    return {
        "sequence": 0,
        "busy": False,
        "operation": None,
        "run": None,
        "outcome": None,
        "alert": None,
        "utilities": {"chopper": None},
    }


def check_ok(body: Any) -> tuple[int, Any]:
    """Accept every form, marking manual settling inactive while automatic.

    Parameters
    ----------
    body : object
        Scan form.

    Returns
    -------
    tuple
        200 and a check result.
    """
    auto = body["values"].get("lock_in_amplifier.auto_settle", True)
    paths = [f["path"] for group in CONFIG["settings"] for f in group["fields"]]
    fields = {path: {"active": True, "errors": []} for path in paths}
    fields["lock_in_amplifier.settling_time_constants"]["active"] = not auto
    device = body["device"]
    reference = device is not None and device["sample_name"] == "ref_si"
    return 200, {
        "ok": device is not None,
        "fields": fields,
        "errors": {
            "devices": [] if device else ["request must include at least one device"],
            "user_name": [],
            "experiment_id": [],
            "request": [],
        },
        "points": 3,
        "kind": "reference" if reference else "eqe",
        "references": []
        if reference
        else [
            {
                "detector": "ref_si",
                "available": True,
                "folder": "ref-scan",
                "started_at": None,
            }
        ],
        "unreachable": {},
    }


class FakeStream:
    """Deliver queued events until closed."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def receive(self) -> dict[str, Any]:
        """Return the next event.

        Returns
        -------
        dict
            Event.
        """
        event = await self.queue.get()
        if event is None:
            raise BackendUnavailable("closed")
        return event


class FakeBackend:
    """Answer requests from handlers and stream pushed events.

    Parameters
    ----------
    config : dict, optional
        GET /config response.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = copy.deepcopy(config or CONFIG)
        self.state = idle_state()
        self.sequence = 0
        self.available = True
        self.requests: list[tuple[str, str, Any]] = []
        self.handlers: dict[tuple[str, str], Handler] = {
            ("POST", "/scan/check"): check_ok,
            ("POST", "/scan"): lambda body: (202, {"id": "op"}),
            ("POST", "/stop"): lambda body: (202, {"stopping": True}),
            ("GET", "/users"): lambda body: (
                200,
                {"names": ["alice"], "unreachable": {}},
            ),
            ("GET", "/users/alice/experiments"): lambda body: (
                200,
                {"names": ["run-1"], "unreachable": {}},
            ),
        }
        self.streams: list[FakeStream] = []

    async def request(
        self, method: str, path: str, body: object | None = None
    ) -> tuple[int, Any]:
        """Record and answer a request.

        Parameters
        ----------
        method, path : str
            Request line.
        body : object or None, optional
            JSON body.

        Returns
        -------
        tuple
            Status and data.
        """
        if not self.available:
            raise BackendUnavailable("server down")
        self.requests.append((method, path, copy.deepcopy(body)))
        if (method, path) == ("GET", "/config"):
            return 200, copy.deepcopy(self.config)
        if (method, path) == ("GET", "/state"):
            return 200, copy.deepcopy(self.state)
        handler = self.handlers.get((method, path))
        if handler is None:
            if method == "POST" and path.startswith("/utilities/"):
                return 202, {"id": "op"}
            if method == "POST" and path.startswith("/alerts/"):
                return 200, {"acknowledged": True}
            return 404, {"detail": "not found"}
        return handler(body)

    @asynccontextmanager
    async def subscribe(self) -> AsyncGenerator[FakeStream]:
        """Open a stream.

        Returns
        -------
        async context manager
            Yields the stream.
        """
        if not self.available:
            raise BackendUnavailable("server down")
        stream = FakeStream()
        self.streams.append(stream)
        try:
            yield stream
        finally:
            self.streams.remove(stream)

    async def close(self) -> None:
        """Nothing to release."""

    def emit(self, kind: str, data: Any) -> None:
        """Push an event to every stream and fold it into the snapshot.

        Parameters
        ----------
        kind : str
            Event type.
        data : object
            Payload.
        """
        self.sequence += 1
        self.state["sequence"] = self.sequence
        if kind == "status":
            self.state.update(busy=data["busy"], operation=data["operation"])
        elif kind == "run":
            self.state["run"] = copy.deepcopy(data)
        elif kind == "point":
            self.state["run"]["rows"].append(data["row"])
        elif kind in ("alert", "utilities"):
            self.state[kind] = data
        elif kind == "outcome":
            self.state["outcome"] = data
        for stream in self.streams:
            stream.queue.put_nowait(
                {"sequence": self.sequence, "type": kind, "data": copy.deepcopy(data)}
            )

    def disconnect(self) -> None:
        """Make the server unreachable and close open streams."""
        self.available = False
        for stream in list(self.streams):
            stream.queue.put_nowait(None)
