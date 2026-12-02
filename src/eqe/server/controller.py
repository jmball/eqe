"""Server state: one operation at a time, cooperative stop, and live progress.

The controller is the only owner of instrument work. It accepts one operation
(a scan or a utility) at a time and refuses others while busy, without queueing.
Each operation runs on a worker thread in its own instrument session. Every
state change is published as an event with an increasing sequence number, and
snapshot() returns the state with the latest sequence, so a client that
subscribes, reads the snapshot, and then ignores older events misses nothing.
"""

import logging
import math
import threading
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..experiment.config import (
    Device,
    ExperimentConfig,
    ResolvedRequest,
    ScanRequest,
    check_request,
)
from ..experiment.reference import reference_detector_for_device
from ..experiment.schema import check_form, form_request
from ..experiment.storage import json_value
from ..experiment.utilities import resolve_utility, rest_chopper, rest_wavelength
from ..instruments import MeasurementStopped, cleanup_failures
from .events import EventHub
from .listings import reference_status
from .operations import InstrumentOperations

logger = logging.getLogger(__name__)


def now() -> str:
    """Return the current UTC time for state records.

    Returns
    -------
    str
        ISO 8601 timestamp with timezone.
    """
    return datetime.now(UTC).isoformat()


def json_safe(value: object) -> Any:
    """Convert a value to JSON, replacing non-finite numbers with None.

    Parameters
    ----------
    value : object
        Measurement record or state fragment.

    Returns
    -------
    object
        JSON-compatible value.
    """
    converted = json_value(value)
    if isinstance(converted, float) and not math.isfinite(converted):
        return None
    if isinstance(converted, dict):
        return {key: json_safe(item) for key, item in converted.items()}
    if isinstance(converted, list):
        return [json_safe(item) for item in converted]
    return converted


def describe(error: BaseException) -> list[str]:
    """List the individual failures in an exception, with their notes.

    Parameters
    ----------
    error : BaseException
        Exception or exception group.

    Returns
    -------
    list of str
        One line per leaf failure: type, message, and notes.
    """
    if isinstance(error, BaseExceptionGroup):
        return [line for inner in error.exceptions for line in describe(inner)]
    text = f"{type(error).__name__}: {error}"
    notes = getattr(error, "__notes__", ())
    if notes:
        text += " (" + "; ".join(str(note) for note in notes) + ")"
    return [text]


def _contains(error: BaseException, kind: type[BaseException]) -> bool:
    """Report whether an exception or any exception in its groups is a kind.

    Parameters
    ----------
    error : BaseException
        Exception or exception group.
    kind : type
        Exception class to look for.

    Returns
    -------
    bool
        True if found.
    """
    if isinstance(error, kind):
        return True
    return isinstance(error, BaseExceptionGroup) and any(
        _contains(inner, kind) for inner in error.exceptions
    )


class Busy(Exception):
    """Another operation is running; nothing is queued.

    Parameters
    ----------
    operation : dict
        The running operation's description.
    """

    def __init__(self, operation: dict[str, Any]) -> None:
        super().__init__("Another operation is running")
        self.operation = operation


class Invalid(Exception):
    """A request failed validation before any instrument was used.

    Parameters
    ----------
    detail : object
        JSON-ready description of the problems.
    """

    def __init__(self, detail: object) -> None:
        super().__init__("Invalid request")
        self.detail = detail


@dataclass(frozen=True)
class ScanForm:
    """A scan as entered in a client.

    Parameters
    ----------
    user_name, experiment_id : str
        Names choosing the output folder.
    device : Device or None
        The single device to scan; None when none is chosen yet, which a
        check reports as a devices error.
    values : mapping
        Changed setting values keyed by setting path.
    """

    user_name: str
    experiment_id: str
    device: Device | None
    values: Mapping[str, object] = field(default_factory=dict)


class Controller:
    """Run operations one at a time and publish their progress.

    Parameters
    ----------
    config : ExperimentConfig
        Loaded configuration, fixed for the server's lifetime.
    operations : InstrumentOperations
        Instrument work, normally Operations(config).
    hub : EventHub
        Event delivery to clients.
    record_capacity : int or None, optional
        Lock-in record limit for form checks, from an unconnected adapter.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        operations: InstrumentOperations,
        hub: EventHub,
        record_capacity: int | None = None,
    ) -> None:
        self.config = config
        self.operations = operations
        self.hub = hub
        self.record_capacity = record_capacity
        self._lock = threading.Lock()
        self._sequence = 0
        self._operation: dict[str, Any] | None = None
        self._run: dict[str, Any] | None = None
        self._outcome: dict[str, Any] | None = None
        self._alert: dict[str, Any] | None = None
        self._utilities: dict[str, dict[str, Any] | None] = dict.fromkeys(
            config.utilities
        )
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._rest_applied = False

    # State and events -------------------------------------------------------

    def _state(self) -> dict[str, Any]:
        """Build the state dictionary; call with the lock held.

        Returns
        -------
        dict
            Current state without the sequence number.
        """
        return json_safe(
            {
                "busy": self._operation is not None,
                "operation": self._operation,
                "run": self._run,
                "outcome": self._outcome,
                "alert": self._alert,
                "utilities": self._utilities,
            }
        )

    def snapshot(self) -> dict[str, Any]:
        """Return the full state and the sequence of the last event it includes.

        Returns
        -------
        dict
            State with a sequence number.
        """
        with self._lock:
            return {"sequence": self._sequence, **self._state()}

    def _publish(self, kind: str, data: object) -> None:
        """Number and deliver an event; call with the lock held.

        Parameters
        ----------
        kind : str
            Event type: status, run, point, warning, outcome, alert, or
            utilities.
        data : object
            Event payload.
        """
        self._sequence += 1
        self.hub.publish(
            {"sequence": self._sequence, "type": kind, "data": json_safe(data)}
        )

    # Checks -------------------------------------------------------------------

    def check_scan(self, form: ScanForm) -> dict[str, Any]:
        """Validate a scan form and report the references it would use.

        Parameters
        ----------
        form : ScanForm
            Form values.

        Returns
        -------
        dict
            check_form result plus kind (reference or eqe, or None when the
            settings are invalid), references, and unreachable save locations.
            ok is False when a needed reference is missing.
        """
        result = check_form(
            self.config,
            devices=[] if form.device is None else [form.device],
            user_name=form.user_name,
            experiment_id=form.experiment_id,
            values=form.values,
            record_capacity=self.record_capacity,
        )
        result.update(kind=None, references=[], unreachable={})
        if not result["ok"] or form.device is None:
            return result
        request, resolved = self._resolve(form)
        status = reference_status(
            self.config, resolved.wavelengths, resolved.experiment_path, form.device
        )
        result.update(
            kind=status["kind"],
            references=status["references"],
            unreachable=status["unreachable"],
        )
        if status["errors"]:
            result["ok"] = False
            result["errors"]["request"].extend(status["errors"])
        return result

    def _resolve(self, form: ScanForm) -> tuple[ScanRequest, ResolvedRequest]:
        """Resolve a form that has already passed its check.

        Parameters
        ----------
        form : ScanForm
            Checked form values.

        Returns
        -------
        tuple
            The scan request and its resolved values.

        Raises
        ------
        RuntimeError
            If the form does not resolve, which its passing check rules out.
        """
        request, _ = self._request(form)
        resolved = check_request(
            self.config, request, record_capacity=self.record_capacity
        ).resolved
        if resolved is None:
            raise RuntimeError("internal error: a checked scan form did not resolve")
        return request, resolved

    def _request(self, form: ScanForm) -> tuple[ScanRequest, list[str]]:
        """Convert a form into a scan request.

        Parameters
        ----------
        form : ScanForm
            Form values.

        Returns
        -------
        tuple
            Request and messages for unknown setting paths.
        """
        return form_request(
            self.config,
            devices=[] if form.device is None else [form.device],
            user_name=form.user_name,
            experiment_id=form.experiment_id,
            values=form.values,
        )

    # Starting operations -----------------------------------------------------

    def _begin(self, operation: dict[str, Any]) -> None:
        """Mark an operation as running; call with the lock held.

        Parameters
        ----------
        operation : dict
            Description of the new operation.

        Raises
        ------
        Busy
            If another operation is running.
        """
        if self._operation is not None:
            raise Busy(dict(self._operation))
        self._stop.clear()
        self._rest_applied = False
        self._operation = operation
        self._publish("status", {"busy": True, "operation": operation})

    def start_scan(self, form: ScanForm) -> dict[str, Any]:
        """Validate and start a scan on the worker thread.

        Parameters
        ----------
        form : ScanForm
            Form values.

        Returns
        -------
        dict
            The started operation.

        Raises
        ------
        Invalid
            If the form fails validation or a reference is missing.
        Busy
            If another operation is running.
        """
        check = self.check_scan(form)
        if not check["ok"] or form.device is None:
            raise Invalid(check)
        request, resolved = self._resolve(form)
        kind = (
            "reference"
            if reference_detector_for_device(self.config, form.device) is not None
            else "eqe"
        )
        operation = {
            "id": uuid4().hex,
            "kind": "scan",
            "utility": None,
            "user_name": form.user_name,
            "started_at": now(),
            "step": "Starting",
            "stopping": False,
            "warnings": [],
        }
        with self._lock:
            self._begin(operation)
            self._run = {
                "operation_id": operation["id"],
                "user_name": form.user_name,
                "experiment_id": form.experiment_id,
                "device": {
                    "sample_name": form.device.sample_name,
                    "device_number": form.device.device_number,
                    "slot": form.device.slot,
                },
                "kind": kind,
                "wavelengths": list(resolved.wavelengths),
                "rows": [],
                "directories": [],
                "result": None,
            }
            self._publish("run", self._run)
            self._worker = threading.Thread(
                target=self._run_scan, args=(request,), name="eqe-scan", daemon=False
            )
            self._worker.start()
        return operation

    def start_utility(
        self, name: str, values: Mapping[str, object], user_name: str | None
    ) -> dict[str, Any]:
        """Validate and start a utility on the worker thread.

        Parameters
        ----------
        name : str
            Configured utility name.
        values : mapping
            Field values; omitted fields use their defaults.
        user_name : str or None
            Who started it, for display only.

        Returns
        -------
        dict
            The started operation.

        Raises
        ------
        KeyError
            If the utility is not configured.
        Invalid
            If a value is invalid.
        Busy
            If another operation is running.
        """
        if name not in self.config.utilities:
            raise KeyError(name)
        try:
            resolved = resolve_utility(self.config, name, values)
        except (TypeError, ValueError) as error:
            raise Invalid({"errors": [str(error)]}) from None
        operation = {
            "id": uuid4().hex,
            "kind": "utility",
            "utility": name,
            "user_name": user_name,
            "started_at": now(),
            "step": f"Applying {name}",
            "stopping": False,
            "warnings": [],
        }
        with self._lock:
            self._begin(operation)
            self._worker = threading.Thread(
                target=self._run_utility,
                args=(name, resolved, user_name),
                name="eqe-utility",
                daemon=False,
            )
            self._worker.start()
        return operation

    # Worker callbacks ---------------------------------------------------------

    def _point(self, row: Mapping[str, object], directory: Path, samples: Path) -> None:
        """Record a saved point and publish it.

        Parameters
        ----------
        row : mapping
            Saved summary row.
        directory : pathlib.Path
            Scan directory at the first confirming save location.
        samples : pathlib.Path
            Raw sample file.
        """
        with self._lock:
            if self._run is None:
                return
            entry = json_safe(dict(row))
            self._run["rows"].append(entry)
            if str(directory) not in self._run["directories"]:
                self._run["directories"].append(str(directory))
            self._publish(
                "point",
                {
                    "index": len(self._run["rows"]) - 1,
                    "row": entry,
                    # Clients that were connected when the run started learn
                    # where it is saved only from these events.
                    "directory": str(directory),
                },
            )

    def _warning(self, message: str) -> None:
        """Record and publish a storage warning.

        Parameters
        ----------
        message : str
            Warning text.
        """
        with self._lock:
            if self._operation is not None:
                self._operation["warnings"].append(message)
            self._publish("warning", {"message": message})

    def _status(self, message: str) -> None:
        """Record and publish the step the operation is on.

        Parameters
        ----------
        message : str
            Step description from the runner.
        """
        with self._lock:
            if message.startswith("Selecting slot"):
                # The runner's cleanup restores the rest state after this point.
                self._rest_applied = True
            if self._operation is not None:
                self._operation["step"] = message
                self._publish("status", {"busy": True, "operation": self._operation})

    def _run_scan(self, request: ScanRequest) -> None:
        """Run a scan on the worker thread and record its outcome.

        Parameters
        ----------
        request : ScanRequest
            Validated request.
        """
        error: BaseException | None = None
        try:
            self.operations.scan(
                request,
                on_point=self._point,
                on_warning=self._warning,
                on_status=self._status,
                stop=self._stop,
            )
        except BaseException as caught:
            error = caught
        self._finish(error, rest=True)

    def _run_utility(
        self, name: str, values: Mapping[str, object], user_name: str | None
    ) -> None:
        """Run a utility on the worker thread and record its outcome.

        Parameters
        ----------
        name : str
            Utility name.
        values : mapping
            Resolved values.
        user_name : str or None
            Who started it.
        """
        error: BaseException | None = None
        applied: dict[str, object] | None = None
        try:
            applied = self.operations.utility(name, values)
        except BaseException as caught:
            error = caught
        with self._lock:
            self._utilities[name] = (
                None
                if applied is None
                else {"values": applied, "at": now(), "by": user_name}
            )
            self._publish("utilities", self._utilities)
        self._finish(error, rest=False)

    def _finish(self, error: BaseException | None, *, rest: bool) -> None:
        """Classify an operation's result, publish it, and become idle.

        Parameters
        ----------
        error : BaseException or None
            What the operation raised, if anything.
        rest : bool
            Whether this was a scan, whose cleanup restores the utility rest
            state when it reached the instruments.
        """
        failures = cleanup_failures(error)
        if failures:
            result = "cleanup_failed"
        elif error is None:
            result = "completed"
        elif _contains(error, MeasurementStopped):
            result = "stopped"
        else:
            result = "failed"
        if error is not None and result != "stopped":
            logger.error(
                "Operation %s\n%s",
                result,
                "".join(traceback.format_exception(error)),
            )
        with self._lock:
            operation = self._operation or {}
            outcome = {
                "operation_id": operation.get("id"),
                "kind": operation.get("kind"),
                "utility": operation.get("utility"),
                "result": result,
                "message": None if error is None else "; ".join(describe(error)),
                "warnings": list(operation.get("warnings", [])),
                "at": now(),
            }
            if (
                self._run is not None
                and self._run["operation_id"] == outcome["operation_id"]
            ):
                self._run["result"] = result
            if failures:
                self._alert = {
                    "id": uuid4().hex,
                    "message": (
                        "Cleanup failed: outputs may still be on. Check the "
                        "instruments by hand."
                    ),
                    "failures": [line for item in failures for line in describe(item)],
                    "at": now(),
                }
                self._publish("alert", self._alert)
                if rest:
                    self._utilities = dict.fromkeys(self._utilities)
                    self._publish("utilities", self._utilities)
            else:
                if self._alert is not None:
                    # A later operation cleaned up successfully.
                    self._alert = None
                    self._publish("alert", None)
                if rest and self._rest_applied:
                    self._record_rest_state()
            self._outcome = outcome
            self._operation = None
            self._publish("outcome", outcome)
            self._publish("status", {"busy": False, "operation": None})

    def _record_rest_state(self) -> None:
        """Record the utility rest state after a scan; call with the lock held."""
        stamp = {"at": now(), "by": "scan cleanup"}
        if "monochromator" in self._utilities:
            self._utilities["monochromator"] = {
                "values": {"wavelength": rest_wavelength(self.config)},
                **stamp,
            }
        if "chopper" in self._utilities:
            frequency, enabled = rest_chopper(self.config)
            previous = self._utilities["chopper"] or {"values": {}}
            values = dict(previous["values"])
            if frequency is not None:
                values["frequency"] = frequency
            values["enabled"] = enabled
            self._utilities["chopper"] = {"values": values, **stamp}
        self._publish("utilities", self._utilities)

    # Stop, alerts, and shutdown ---------------------------------------------

    def stop(self) -> bool:
        """Request the running operation to stop.

        Returns
        -------
        bool
            True if an operation was running.
        """
        with self._lock:
            if self._operation is None:
                return False
            self._stop.set()
            self._operation["stopping"] = True
            self._publish("status", {"busy": True, "operation": self._operation})
            return True

    def acknowledge(self, alert_id: str) -> bool:
        """Clear the cleanup-failure alert.

        Parameters
        ----------
        alert_id : str
            Identifier of the alert being acknowledged.

        Returns
        -------
        bool
            True if that alert was active.
        """
        with self._lock:
            if self._alert is None or self._alert["id"] != alert_id:
                return False
            self._alert = None
            self._publish("alert", None)
            return True

    def shutdown(self, wait: Callable[[threading.Thread], None] | None = None) -> None:
        """Stop any running operation and wait for its cleanup to finish.

        Parameters
        ----------
        wait : callable or None, optional
            Joins the worker; default waits without a timeout, because cleanup
            is bounded by instrument I/O timeouts.
        """
        with self._lock:
            worker = self._worker
            if self._operation is not None:
                self._stop.set()
        if worker is not None and worker.is_alive():
            logger.warning("Stopping the running operation before shutdown")
            (wait or threading.Thread.join)(worker)
