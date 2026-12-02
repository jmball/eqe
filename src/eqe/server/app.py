"""HTTP and WebSocket API for experiment control.

Clients read the configuration-derived form description from GET /config,
check forms with POST /scan/check, and start work with POST /scan or POST
/utilities/NAME. The server runs one operation at a time and answers 409 while
busy. POST /stop requests a cooperative stop from any client. GET /state returns
a snapshot, and the /events WebSocket streams every later change; each event and
the snapshot carry a sequence number, so a client subscribes first, reads the
snapshot, and ignores events it already has.
"""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel, Field

from ..experiment.config import NAME_PATTERN, Device, ExperimentConfig, validate_name
from ..experiment.schema import settings_schema, utilities_schema
from .controller import Busy, Controller, Invalid, ScanForm
from .events import EventHub
from .listings import list_folders
from .operations import InstrumentOperations, Operations


class DeviceModel(BaseModel):
    """One device in a mounting slot.

    Parameters
    ----------
    sample_name : str
        Sample name.
    device_number : int
        One-based device number.
    slot : str
        Mounting slot letter.
    """

    sample_name: str
    device_number: int
    slot: str


class ScanModel(BaseModel):
    """Scan form values.

    Parameters
    ----------
    user_name, experiment_id : str
        Names choosing the output folder.
    device : DeviceModel or None
        The device to scan. It may be omitted when only checking a form, so
        field states can be reported before a device is chosen; starting a
        scan requires it.
    values : dict
        Changed setting values keyed by setting path, such as
        chopper.frequency; omitted settings use configured defaults.
    """

    user_name: str = ""
    experiment_id: str = ""
    device: DeviceModel | None = None
    values: dict[str, Any] = Field(default_factory=dict)

    def form(self) -> ScanForm:
        """Convert to the controller's form type.

        Returns
        -------
        ScanForm
            Equivalent form.
        """
        return ScanForm(
            self.user_name,
            self.experiment_id,
            None
            if self.device is None
            else Device(
                self.device.sample_name, self.device.device_number, self.device.slot
            ),
            self.values,
        )


class UtilityModel(BaseModel):
    """Utility values.

    Parameters
    ----------
    user_name : str or None
        Who is applying it, for display only.
    values : dict
        Field values; omitted fields use their defaults.
    """

    user_name: str | None = None
    values: dict[str, Any] = Field(default_factory=dict)


def describe_config(controller: Controller) -> dict[str, Any]:
    """Describe everything a client needs to build its forms.

    Parameters
    ----------
    controller : Controller
        Server controller holding the configuration.

    Returns
    -------
    dict
        settings and utilities field groups; devices (slots and reference
        samples); name_pattern; output_directories; record_capacity; and
        write_timeout in seconds.
    """
    config = controller.config
    return {
        "settings": settings_schema(config),
        "utilities": utilities_schema(config),
        "devices": {
            "slots": {
                slot: list(numbers) for slot, numbers in config.device_slots.items()
            },
            "reference_samples": [
                {
                    "detector": name,
                    "sample_name": detector.sample_name,
                    "device_number": detector.device_number,
                }
                for name, detector in config.reference_detectors.items()
            ],
        },
        "name_pattern": NAME_PATTERN,
        "output_directories": [str(path) for path in config.output_directories],
        "record_capacity": controller.record_capacity,
        "write_timeout": config.write_timeout,
    }


def create_app(
    config: ExperimentConfig, operations: InstrumentOperations | None = None
) -> FastAPI:
    """Create the API for one fixed configuration.

    Parameters
    ----------
    config : ExperimentConfig
        Loaded configuration; changes need a restart.
    operations : InstrumentOperations or None, optional
        Instrument work; default Operations(config). Its record_capacity() is
        read once here by constructing adapters without connecting.

    Returns
    -------
    fastapi.FastAPI
        Application. Shutting it down stops any running operation and waits for
        its cleanup.
    """
    operations = operations or Operations(config)
    hub = EventHub()
    controller = Controller(config, operations, hub, operations.record_capacity())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        """Bind events to the server loop and finish work on shutdown.

        Parameters
        ----------
        app : fastapi.FastAPI
            This application.
        """
        hub.bind(asyncio.get_running_loop())
        yield
        await asyncio.to_thread(controller.shutdown)

    app = FastAPI(title="EQE experiment control", lifespan=lifespan)
    app.state.controller = controller

    def busy(error: Busy) -> HTTPException:
        """Build the response for a refused operation.

        Parameters
        ----------
        error : Busy
            Refusal with the running operation.

        Returns
        -------
        HTTPException
            409 Conflict.
        """
        return HTTPException(
            status.HTTP_409_CONFLICT,
            {"message": "Another operation is running", "operation": error.operation},
        )

    @app.get("/config")
    def get_config() -> dict[str, Any]:
        """Describe settings, utilities, devices, and naming rules.

        Returns
        -------
        dict
            See describe_config.
        """
        return describe_config(controller)

    @app.get("/state")
    def get_state() -> dict[str, Any]:
        """Return the current state with its event sequence number.

        Returns
        -------
        dict
            busy, operation, run (with rows so far), outcome, alert, utilities,
            and sequence.
        """
        return controller.snapshot()

    @app.post("/scan/check")
    def check_scan(scan: ScanModel) -> dict[str, Any]:
        """Validate a scan form without instruments.

        Parameters
        ----------
        scan : ScanModel
            Form values.

        Returns
        -------
        dict
            Field states and errors, points, kind, and references.
        """
        return controller.check_scan(scan.form())

    @app.post("/scan", status_code=status.HTTP_202_ACCEPTED)
    def start_scan(scan: ScanModel) -> dict[str, Any]:
        """Start a scan.

        Parameters
        ----------
        scan : ScanModel
            Form values.

        Returns
        -------
        dict
            The started operation; progress follows on /events.
        """
        try:
            return controller.start_scan(scan.form())
        except Invalid as error:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, error.detail
            ) from None
        except Busy as error:
            raise busy(error) from None

    @app.post("/utilities/{name}", status_code=status.HTTP_202_ACCEPTED)
    def start_utility(name: str, utility: UtilityModel) -> dict[str, Any]:
        """Start a utility, such as moving the monochromator.

        Parameters
        ----------
        name : str
            Configured utility name.
        utility : UtilityModel
            Field values.

        Returns
        -------
        dict
            The started operation.
        """
        try:
            return controller.start_utility(name, utility.values, utility.user_name)
        except KeyError:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND, f"utility {name!r} is not configured"
            ) from None
        except Invalid as error:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, error.detail
            ) from None
        except Busy as error:
            raise busy(error) from None

    @app.post("/stop", status_code=status.HTTP_202_ACCEPTED)
    def stop() -> dict[str, bool]:
        """Request the running operation to stop.

        Returns
        -------
        dict
            stopping: true.
        """
        if not controller.stop():
            raise HTTPException(status.HTTP_409_CONFLICT, "No operation is running")
        return {"stopping": True}

    @app.post("/alerts/{alert_id}/ack")
    def acknowledge(alert_id: str) -> dict[str, bool]:
        """Clear the cleanup-failure alert.

        Parameters
        ----------
        alert_id : str
            Alert identifier from the state.

        Returns
        -------
        dict
            acknowledged: true.
        """
        if not controller.acknowledge(alert_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No such active alert")
        return {"acknowledged": True}

    @app.get("/users")
    def users() -> dict[str, Any]:
        """List user folders across save locations.

        Returns
        -------
        dict
            names and unreachable locations.
        """
        return list_folders(config, Path())

    @app.get("/users/{user_name}/experiments")
    def experiments(user_name: str) -> dict[str, Any]:
        """List a user's experiment folders across save locations.

        Parameters
        ----------
        user_name : str
            User folder name.

        Returns
        -------
        dict
            names and unreachable locations.
        """
        try:
            validate_name(user_name, "user_name")
        except ValueError as error:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)
            ) from None
        return list_folders(config, Path(user_name))

    @app.websocket("/events")
    async def events(websocket: WebSocket) -> None:
        """Stream every state change as a JSON event.

        Parameters
        ----------
        websocket : fastapi.WebSocket
            Client connection. Events have sequence, type, and data.
        """
        await websocket.accept()
        queue = hub.subscribe()

        async def send() -> None:
            """Forward events to the client."""
            while True:
                await websocket.send_json(await queue.get())

        async def receive() -> None:
            """Wait for the client to disconnect or the server to close it.

            Without this, a handler waiting for the next event would not notice
            a closed connection, and server shutdown would wait for it.
            """
            while True:
                await websocket.receive_text()

        tasks = {asyncio.create_task(send()), asyncio.create_task(receive())}
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            for task in tasks:
                try:
                    await task
                except (asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                    pass
            hub.unsubscribe(queue)

    return app
