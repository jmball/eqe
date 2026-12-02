"""The experiment-control page, generated from the server's description.

Nothing here knows specific setting names. Inputs come from GET /config: a
select for fields with choices, a switch for booleans, and a number input
otherwise, all in base SI units (nm for wavelengths). Every change is checked by
the server (POST /scan/check, debounced), which decides which fields are active
and reports all errors. Controls are disabled while an operation runs or the
server is unreachable; Stop stays available whenever an operation runs and the
server can be reached.
"""

import asyncio
from collections.abc import Callable
from datetime import datetime
from typing import Any

from nicegui import background_tasks, ui

from .backend import BackendUnavailable
from .format import field_label, format_value
from .link import BackendLink

CHECK_DELAY = 0.3
"""Seconds of inactivity before a changed form is checked."""

REFRESH_INTERVAL = 0.2
"""Seconds between checks for new server state."""

_OUTCOME_NOTICES = {
    "completed": ("positive", "finished"),
    "stopped": ("warning", "stopped"),
    "failed": ("negative", "failed"),
    "cleanup_failed": ("negative", "failed to clean up"),
}


def _time(stamp: str | None) -> str:
    """Format an ISO timestamp as local wall-clock time.

    Parameters
    ----------
    stamp : str or None
        ISO 8601 timestamp.

    Returns
    -------
    str
        HH:MM:SS, or an empty string.
    """
    if not stamp:
        return ""
    return datetime.fromisoformat(stamp).astimezone().strftime("%H:%M:%S")


class FieldInput:
    """One generated input for a described field.

    Parameters
    ----------
    field : dict
        Field description: path, label, unit, type, default, minimum,
        maximum, and choices.
    on_change : callable
        Called with no arguments after the value changes.
    """

    def __init__(self, field: dict[str, Any], on_change: Callable[[], None]) -> None:
        self.field = field
        self.path = field["path"]
        self.kind = field["type"]
        self.default = field["default"]
        label = field_label(field)
        limits = [
            f"{name} {format_value(field[key], field['unit'])}"
            for name, key in (("min", "minimum"), ("max", "maximum"))
            if field[key] is not None
        ]

        def changed(_: object) -> None:
            """Forward a value change.

            Parameters
            ----------
            _ : object
                Change event.
            """
            on_change()

        self.element: Any
        if self.kind == "bool":
            self.element = ui.switch(label, value=bool(self.default), on_change=changed)
        elif field["choices"]:
            options = {
                choice: format_value(choice, field["unit"])
                for choice in field["choices"]
            }
            self.element = ui.select(
                options, label=label, value=self.default, on_change=changed
            ).classes("w-full")
        else:
            self.element = ui.number(
                label=label,
                value=self.default,
                precision=0 if self.kind == "int" else None,
                on_change=changed,
            ).classes("w-full")
            if limits:
                self.element.props["hint"] = ", ".join(limits)
        self.element.mark(self.path)
        self.message = ui.label().classes("text-negative text-xs")
        self.message.set_visibility(False)

    @property
    def value(self) -> Any:
        """Read the entered value in the field's type.

        Returns
        -------
        object
            bool, int, float, a choice, or None when empty.
        """
        value = self.element.value
        if self.kind == "int" and isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    @value.setter
    def value(self, value: Any) -> None:
        """Set the entered value.

        Parameters
        ----------
        value : object
            New value.
        """
        self.element.value = value

    @property
    def changed(self) -> bool:
        """Report whether the value differs from the configured default.

        Returns
        -------
        bool
            True if the value would be sent as an override.
        """
        return self.value != self.default

    def show_errors(self, errors: list[str]) -> None:
        """Mark the input invalid with the server's messages, or clear it.

        Parameters
        ----------
        errors : list of str
            Messages; empty clears the error.
        """
        text = "; ".join(errors)
        self.message.set_text(text)
        self.message.set_visibility(bool(errors))
        if self.kind != "bool":
            self.element.props.set_bool("error", bool(errors))

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable the input.

        Parameters
        ----------
        enabled : bool
            Whether the input accepts changes.
        """
        self.element.set_enabled(enabled)


class ScanPanel:
    """Run identity, device selection, generated settings, and Start.

    Parameters
    ----------
    page : ControlPage
        Owning page.
    """

    def __init__(self, page: "ControlPage") -> None:
        self.page = page
        config = page.config
        self.ready = False
        self.check_result: dict[str, Any] | None = None
        self._check_number = 0
        self.user_names: list[str] = []
        self.experiment_names: list[str] = []
        self.references = {
            item["sample_name"]: item for item in config["devices"]["reference_samples"]
        }
        self.inputs: dict[str, FieldInput] = {}
        self.slots: dict[str, tuple[Any, Any]] = {}

        with ui.card().classes("w-full"):
            ui.label("Run").classes("text-lg font-medium")
            self.user = (
                ui.select(
                    [],
                    label="User name",
                    with_input=True,
                    new_value_mode="add-unique",
                    clearable=True,
                    on_change=self._user_changed,
                )
                .classes("w-full")
                .mark("user_name")
            )
            self.user_hint = ui.label().classes("text-xs text-grey-7")
            self.experiment = (
                ui.select(
                    [],
                    label="Experiment ID",
                    with_input=True,
                    new_value_mode="add-unique",
                    clearable=True,
                    on_change=lambda _: self.changed(),
                )
                .classes("w-full")
                .mark("experiment_id")
            )
            self.experiment_hint = ui.label().classes("text-xs text-grey-7")
            self.name_errors = ui.label().classes("text-negative text-xs")

        with ui.card().classes("w-full"):
            ui.label("Device").classes("text-lg font-medium")
            for slot, numbers in config["devices"]["slots"].items():
                with ui.row().classes("w-full items-center no-wrap"):
                    ui.label(f"Slot {slot}").classes("whitespace-nowrap")
                    sample = (
                        ui.select(
                            list(self.references),
                            label="Sample",
                            with_input=True,
                            new_value_mode="add-unique",
                            clearable=True,
                            on_change=lambda event, slot=slot: self._sample_changed(
                                slot, event.value
                            ),
                        )
                        .classes("grow")
                        .mark(f"sample_{slot}")
                    )
                    device = ui.toggle(
                        numbers, on_change=lambda _: self.changed()
                    ).mark(f"device_{slot}")
                    self.slots[slot] = (sample, device)
            self.device_errors = ui.label().classes("text-negative text-xs")

        for group in config["settings"]:
            with ui.expansion(group["label"], value=True).classes("w-full"):
                for field in group["fields"]:
                    self.inputs[field["path"]] = FieldInput(field, self.changed)

        with ui.card().classes("w-full"):
            self.summary = ui.label().mark("scan_summary")
            self.reference_info = ui.label().classes("text-sm").mark("references")
            self.form_errors = ui.column().classes("gap-0")
            with ui.row():
                self.start = ui.button("Start scan", on_click=self.start_scan).mark(
                    "start"
                )
                ui.button("Reset settings", on_click=self.reset_settings).props("flat")

    # Names and devices -------------------------------------------------------

    async def load_users(self) -> None:
        """Load existing user folders as choices."""
        listing = await self.page.get_json("/users")
        if listing is None:
            return
        self.user_names = listing["names"]
        self.user.set_options(sorted(set(self.user_names) | _values(self.user)))
        self._update_hints(listing.get("unreachable", {}))
        await self.load_experiments()

    async def load_experiments(self) -> None:
        """Load the selected user's experiment folders as choices."""
        user = self.user.value
        self.experiment_names = []
        if user:
            listing = await self.page.get_json(f"/users/{user}/experiments")
            if listing is not None:
                self.experiment_names = listing["names"]
        options = set(self.experiment_names)
        if self.experiment.value:
            options.add(self.experiment.value)
        self.experiment.set_options(sorted(options))
        self._update_hints({})

    def _update_hints(self, unreachable: dict[str, str]) -> None:
        """Explain new folders and unreachable save locations.

        Parameters
        ----------
        unreachable : dict
            Location to reason, from the latest listing.
        """
        user, experiment = self.user.value, self.experiment.value
        user_hint = (
            "A new user folder will be created"
            if user and user not in self.user_names
            else ""
        )
        if unreachable:
            user_hint = (user_hint + " · " if user_hint else "") + (
                "Unreachable: " + ", ".join(unreachable)
            )
        self.user_hint.set_text(user_hint)
        self.experiment_hint.set_text(
            "A new experiment folder will be created"
            if experiment and experiment not in self.experiment_names
            else ""
        )

    async def _user_changed(self, _: object) -> None:
        """Reload experiments for the newly selected user.

        Parameters
        ----------
        _ : object
            Change event.
        """
        await self.load_experiments()
        self.changed()

    def _sample_changed(self, slot: str, sample: str | None) -> None:
        """Apply reference devices and keep one sample selected in total.

        Parameters
        ----------
        slot : str
            Slot whose sample changed.
        sample : str or None
            New sample name.
        """
        _, device = self.slots[slot]
        if sample:
            for other, (other_sample, _) in self.slots.items():
                if other != slot and other_sample.value:
                    other_sample.value = None
        reference = self.references.get(sample or "")
        if reference is not None:
            device.value = reference["device_number"]
        self.page.refresh_controls()
        self.changed()

    def device_locked(self, slot: str) -> bool:
        """Report whether a slot's device is fixed by a reference sample.

        Parameters
        ----------
        slot : str
            Slot key.

        Returns
        -------
        bool
            True when the slot holds a reference sample.
        """
        sample, _ = self.slots[slot]
        return sample.value in self.references

    def device(self) -> tuple[dict[str, Any] | None, str | None]:
        """Return the selected device, or why there is none.

        Returns
        -------
        tuple
            Device body and None, or None and a message.
        """
        chosen = [
            (slot, sample.value, device.value)
            for slot, (sample, device) in self.slots.items()
            if sample.value
        ]
        if not chosen:
            return None, "Choose a sample"
        slot, sample, number = chosen[0]
        if number is None:
            return None, f"Choose a device in slot {slot}"
        return {"sample_name": sample, "device_number": number, "slot": slot}, None

    # Checking and starting ---------------------------------------------------

    def body(self) -> tuple[dict[str, Any], str | None]:
        """Build the scan request body.

        Returns
        -------
        tuple
            Body, and why no device is chosen (None when one is). Without a
            device the body can still be checked, so the server reports which
            fields are active, but not started.
        """
        device, problem = self.device()
        return {
            "user_name": self.user.value or "",
            "experiment_id": self.experiment.value or "",
            "device": device,
            "values": {
                path: item.value for path, item in self.inputs.items() if item.changed
            },
        }, problem

    def changed(self) -> None:
        """Schedule a server check after the form stops changing."""
        self.ready = False
        self.page.refresh_controls()
        self._check_number += 1
        background_tasks.create(
            self._check_later(self._check_number), name="eqe-gui form check"
        )

    async def _check_later(self, number: int) -> None:
        """Check the form if nothing changed meanwhile.

        Parameters
        ----------
        number : int
            Change counter value when scheduled.
        """
        await asyncio.sleep(CHECK_DELAY)
        if number == self._check_number:
            await self.check()

    async def check(self) -> None:
        """Ask the server to validate the form and show the result."""
        self._update_hints({})
        body, problem = self.body()
        number = self._check_number
        try:
            status, result = await self.page.link.request("POST", "/scan/check", body)
        except BackendUnavailable:
            return
        if number != self._check_number:
            return
        if status != 200:
            # Such as a server of a different version; Start stays disabled.
            self.show(
                {
                    "ok": False,
                    "errors": {
                        "request": [
                            f"The server could not check the form (HTTP {status})"
                        ]
                    },
                }
            )
            return
        # Say what to do instead of the server's generic messages.
        if problem is not None:
            result["errors"]["devices"] = [problem]
        if not body["user_name"]:
            result["errors"]["user_name"] = ["Enter a user name"]
        if not body["experiment_id"]:
            result["errors"]["experiment_id"] = ["Enter an experiment ID"]
        self.show(result)

    def show(self, result: dict[str, Any]) -> None:
        """Show a check result on the generated inputs.

        Parameters
        ----------
        result : dict
            Response of /scan/check (or a local substitute).
        """
        self.check_result = result
        self.ready = bool(result.get("ok"))
        fields = result.get("fields", {})
        for path, item in self.inputs.items():
            item.show_errors(fields.get(path, {}).get("errors", []))
        errors = result.get("errors", {})
        self.name_errors.set_text(
            "; ".join(errors.get("user_name", []) + errors.get("experiment_id", []))
        )
        self.device_errors.set_text("; ".join(errors.get("devices", [])))
        self.form_errors.clear()
        with self.form_errors:
            for message in errors.get("request", []):
                ui.label(message).classes("text-negative text-sm")
        points = result.get("points")
        kind = result.get("kind")
        self.summary.set_text(
            ""
            if points is None
            else f"{points} wavelengths · "
            + ("reference scan" if kind == "reference" else "EQE scan")
        )
        self.reference_info.set_text(
            "; ".join(
                f"{item['detector']}: "
                + (f"{item['folder']}" if item["available"] else "missing")
                for item in result.get("references", [])
            )
        )
        self.page.refresh_controls()

    def is_active(self, path: str) -> bool:
        """Report whether the server considers a field active.

        Parameters
        ----------
        path : str
            Setting path.

        Returns
        -------
        bool
            False only when the last check marked it inactive.
        """
        if self.check_result is None:
            return True
        return self.check_result.get("fields", {}).get(path, {}).get("active", True)

    async def start_scan(self) -> None:
        """Start the scan described by the form."""
        body, problem = self.body()
        if problem is not None:
            ui.notify(problem, type="warning")
            return
        status, result = await self.page.post("/scan", body)
        if status == 202:
            ui.notify("Scan started", type="info")
        elif status == 422 and isinstance(result, dict):
            self.show(result.get("detail", {}))
            ui.notify("The scan settings need attention", type="warning")
        elif status == 409:
            ui.notify("Another operation is running", type="warning")

    def reset_settings(self) -> None:
        """Restore every setting to its configured default."""
        for item in self.inputs.values():
            item.value = item.default
        self.changed()

    def set_enabled(self, editable: bool) -> None:
        """Enable inputs that may be edited now.

        Parameters
        ----------
        editable : bool
            Whether an operation may be started.
        """
        self.user.set_enabled(editable)
        self.experiment.set_enabled(editable)
        for slot, (sample, device) in self.slots.items():
            sample.set_enabled(editable)
            device.set_enabled(editable and not self.device_locked(slot))
        for path, item in self.inputs.items():
            item.set_enabled(editable and self.is_active(path))
        self.start.set_enabled(editable and self.ready)


class UtilityPanel:
    """One generated utility card with staged values and Apply.

    Parameters
    ----------
    page : ControlPage
        Owning page.
    utility : dict
        Utility description: name, label, and fields.
    """

    def __init__(self, page: "ControlPage", utility: dict[str, Any]) -> None:
        self.page = page
        self.name = utility["name"]
        self.inputs: dict[str, FieldInput] = {}
        with ui.card().classes("w-full"):
            ui.label(utility["label"]).classes("text-lg font-medium")
            for field in utility["fields"]:
                self.inputs[field["path"]] = FieldInput(field, self.refresh)
            self.pending = ui.label().classes("text-warning text-xs")
            with ui.row().classes("items-center"):
                self.apply_button = ui.button("Apply", on_click=self.apply).mark(
                    f"apply_{self.name}"
                )
                ui.button("Reset to defaults", on_click=self.reset).props("flat")
            self.status = (
                ui.label().classes("text-xs text-grey-7").mark(f"status_{self.name}")
            )
        self.refresh()

    def applied(self) -> dict[str, Any] | None:
        """Return the last known applied state of this utility.

        Returns
        -------
        dict or None
            values, at, and by; None when unknown.
        """
        state = self.page.link.state or {}
        return (state.get("utilities") or {}).get(self.name)

    def refresh(self) -> None:
        """Show the last applied state and whether staged values differ."""
        applied = self.applied()
        if applied is None:
            self.status.set_text("Last applied: unknown")
            pending = True
        else:
            values = applied["values"]
            parts = [
                f"{item.field['label']} {format_value(values.get(path), item.field['unit'])}"
                for path, item in self.inputs.items()
                if path in values
            ]
            self.status.set_text(
                f"Last applied: {', '.join(parts)} — {applied.get('by') or 'unknown'}"
                f" at {_time(applied.get('at'))}"
            )
            pending = any(
                path in values and item.value != values[path]
                for path, item in self.inputs.items()
            )
        self.pending.set_text("Not applied yet" if pending else "")

    def reset(self) -> None:
        """Stage the configured defaults without applying them."""
        for item in self.inputs.values():
            item.value = item.default
        self.refresh()

    async def apply(self) -> None:
        """Apply every staged field of this utility in one operation."""
        body = {
            "user_name": self.page.scan.user.value or None,
            "values": {path: item.value for path, item in self.inputs.items()},
        }
        status, result = await self.page.post(f"/utilities/{self.name}", body)
        if status == 202:
            ui.notify(f"Applying {self.name}", type="info")
        elif status == 422 and isinstance(result, dict):
            detail = result.get("detail", {})
            ui.notify("; ".join(detail.get("errors", [])), type="warning")
        elif status == 409:
            ui.notify("Another operation is running", type="warning")

    def set_enabled(self, editable: bool) -> None:
        """Enable the inputs and Apply while idle and connected.

        Parameters
        ----------
        editable : bool
            Whether an operation may be started.
        """
        for item in self.inputs.values():
            item.set_enabled(editable)
        self.apply_button.set_enabled(editable)


def _chart(title: str, axis: str, formatter: str | None = None) -> Any:
    """Create an empty line chart against wavelength.

    Parameters
    ----------
    title : str
        Chart title.
    axis : str
        Y-axis name with unit.
    formatter : str or None, optional
        JavaScript function source formatting y-axis labels.

    Returns
    -------
    nicegui.ui.echart
        Chart element.
    """
    y_axis: dict[str, Any] = {"type": "value", "name": axis, "scale": True}
    if formatter:
        y_axis["axisLabel"] = {":formatter": formatter}
    return ui.echart(
        {
            "animation": False,
            "title": {"text": title, "subtext": "", "left": "center"},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 70, "right": 20, "top": 60, "bottom": 50},
            "xAxis": {
                "type": "value",
                "name": "Wavelength (nm)",
                "nameLocation": "middle",
                "nameGap": 30,
            },
            "yAxis": y_axis,
            "series": [{"type": "line", "showSymbol": True, "data": []}],
        }
    ).classes("w-full h-72")


class RunPanel:
    """Live plots of the current or last run.

    Parameters
    ----------
    page : ControlPage
        Owning page.
    """

    def __init__(self, page: "ControlPage") -> None:
        self.page = page
        with ui.card().classes("w-full"):
            self.title = (
                ui.label("No scan yet").classes("text-lg font-medium").mark("run_title")
            )
            self.readout = ui.label().classes("text-sm").mark("readout")
            with ui.row():
                self.current_log = ui.switch(
                    "Log current", on_change=lambda _: self.refresh()
                )
                self.eqe_log = ui.switch("Log EQE", on_change=lambda _: self.refresh())
            self.current_chart = _chart(
                "Current", "Current (A)", "value => value.toExponential(1)"
            )
            self.eqe_chart = _chart("EQE", "EQE (%)")

    def refresh(self) -> None:
        """Redraw both plots from the mirrored run."""
        run = (self.page.link.state or {}).get("run")
        if run is None:
            return
        device = run["device"]
        kind = "Reference" if run["kind"] == "reference" else "EQE"
        result = run.get("result") or "running"
        self.title.set_text(
            f"{kind} scan: {device['sample_name']} device {device['device_number']}"
            f" (slot {device['slot']}) — {result}"
        )
        rows = run["rows"]
        wavelengths = run["wavelengths"] or [0.0]
        low, high = min(wavelengths), max(wavelengths)
        if low == high:
            low, high = low - 1, high + 1
        current = [
            [row["wavelength_nm"], row.get("current_a")]
            for row in rows
            if row.get("current_a") is not None
            and (not self.current_log.value or row["current_a"] > 0)
        ]
        eqe = [
            [row["wavelength_nm"], row["eqe"] * 100]
            for row in rows
            if row.get("eqe") is not None and (not self.eqe_log.value or row["eqe"] > 0)
        ]
        for chart, data, log in (
            (self.current_chart, current, self.current_log.value),
            (self.eqe_chart, eqe, self.eqe_log.value),
        ):
            chart.options["xAxis"].update(min=low, max=high)
            chart.options["yAxis"]["type"] = "log" if log else "value"
            chart.options["series"][0]["data"] = data
        self.eqe_chart.options["title"]["subtext"] = (
            "Reference scan: EQE not calculated" if run["kind"] == "reference" else ""
        )
        self.current_chart.update()
        self.eqe_chart.update()
        if rows:
            last = rows[-1]
            text = (
                f"Last point: {format_value(last['wavelength_nm'], 'nm')}, "
                f"{format_value(last.get('current_a'), 'A')}"
            )
            if last.get("eqe") is not None:
                text += f", EQE {last['eqe'] * 100:.3g} %"
            self.readout.set_text(text)
        else:
            self.readout.set_text("Waiting for the first point")


class ControlPage:
    """The whole page for one browser tab.

    Parameters
    ----------
    link : BackendLink
        Shared connection to the server.
    """

    def __init__(self, link: BackendLink) -> None:
        self.link = link
        self.config: dict[str, Any] = {}
        self._built_config: dict[str, Any] | None = None
        self._seen_version = -1
        self._notice_index = len(link.notices)
        self._last_outcome: str | None = None
        self.scan: ScanPanel
        self.utilities: list[UtilityPanel] = []
        self.run: RunPanel
        self.root = ui.column().classes("w-full max-w-screen-2xl mx-auto p-4")
        with self.root:
            ui.label("Connecting to the experiment server…").mark("connecting")
        ui.timer(REFRESH_INTERVAL, self.tick)

    # Requests ----------------------------------------------------------------

    async def get_json(self, path: str) -> Any:
        """GET a path, returning its JSON or None on failure.

        Parameters
        ----------
        path : str
            Request path.

        Returns
        -------
        object or None
            Decoded response.
        """
        try:
            status, data = await self.link.request("GET", path)
        except BackendUnavailable:
            return None
        return data if status == 200 else None

    async def post(self, path: str, body: object | None = None) -> tuple[int, Any]:
        """POST to the server, reporting an unreachable server.

        Parameters
        ----------
        path : str
            Request path.
        body : object or None, optional
            JSON body.

        Returns
        -------
        tuple
            Status code (0 when unreachable) and decoded JSON.
        """
        try:
            return await self.link.request("POST", path, body)
        except BackendUnavailable as error:
            ui.notify(f"Server unreachable: {error}", type="negative")
            return 0, None

    # Building and refreshing -------------------------------------------------

    def build(self) -> None:
        """Build every control from the server's description."""
        self.config = self.link.config or {}
        self._built_config = self.link.config
        self.root.clear()
        with self.root:
            with ui.row().classes("w-full items-center"):
                ui.label("EQE experiment control").classes("text-2xl font-medium")
                ui.space()
                self.connection = ui.badge().mark("connection")
                self.busy = ui.badge().mark("busy")
                self.stop_button = (
                    ui.button("Stop", on_click=self.stop, color="negative")
                    .props("icon=stop")
                    .mark("stop")
                )
            self.step = ui.label().classes("text-sm text-grey-8").mark("step")
            self.disconnected = (
                ui.label()
                .classes("w-full p-3 bg-red-2 text-negative font-medium")
                .mark("disconnected")
            )
            with ui.card().classes("w-full bg-red-1") as self.alert_card:
                self.alert_text = (
                    ui.label().classes("text-negative font-medium").mark("alert")
                )
                self.alert_failures = ui.column().classes("gap-0")
                ui.button("Acknowledge", on_click=self.acknowledge).mark("acknowledge")
            self.outcome = ui.label().classes("text-sm").mark("outcome")
            with ui.row().classes("w-full no-wrap items-start gap-4"):
                with ui.column().classes("w-1/3 min-w-96"):
                    self.scan = ScanPanel(self)
                with ui.column().classes("grow"):
                    self.run = RunPanel(self)
                    ui.label("Utilities").classes("text-xl font-medium")
                    with ui.row().classes("w-full"):
                        self.utilities = [
                            UtilityPanel(self, utility)
                            for utility in self.config.get("utilities", [])
                        ]
        background_tasks.create(self.scan.load_users(), name="eqe-gui users")
        self.scan.changed()

    async def tick(self) -> None:
        """Rebuild or refresh when the mirrored server state changes."""
        if self.link.config is not None and self.link.config != self._built_config:
            self.build()
            self._seen_version = -1
        if self._built_config is None or self.link.version == self._seen_version:
            return
        self._seen_version = self.link.version
        self.refresh()

    def refresh(self) -> None:
        """Show the mirrored state."""
        state = self.link.state or {}
        connected = self.link.connected
        operation = state.get("operation")
        busy = bool(state.get("busy"))
        self.connection.set_text("Connected" if connected else "Server unreachable")
        self.connection.props["color"] = "positive" if connected else "negative"
        self.busy.set_text("Busy" if busy else "Idle")
        self.busy.props["color"] = "warning" if busy else "grey"
        self.disconnected.set_text(
            ""
            if connected
            else f"Server unreachable ({self.link.error}). Controls, including "
            "Stop, are disabled until the connection returns; use the "
            "instruments' own controls in an emergency."
        )
        self.disconnected.set_visibility(not connected)
        if operation:
            what = (
                "Scan"
                if operation["kind"] == "scan"
                else f"Utility {operation['utility']}"
            )
            by = f" by {operation['user_name']}" if operation.get("user_name") else ""
            stopping = " — stopping…" if operation.get("stopping") else ""
            self.step.set_text(f"{what}{by}: {operation['step']}{stopping}")
        else:
            self.step.set_text("")
        alert = state.get("alert")
        self.alert_card.set_visibility(alert is not None)
        if alert is not None:
            self.alert_text.set_text(alert["message"])
            self.alert_failures.clear()
            with self.alert_failures:
                for line in alert["failures"]:
                    ui.label(line).classes("text-sm")
        outcome = state.get("outcome")
        if outcome is not None:
            label = (
                "Scan" if outcome["kind"] == "scan" else f"Utility {outcome['utility']}"
            )
            _, verb = _OUTCOME_NOTICES.get(
                outcome["result"], ("info", outcome["result"])
            )
            message = f" — {outcome['message']}" if outcome.get("message") else ""
            self.outcome.set_text(f"{label} {verb} at {_time(outcome['at'])}{message}")
        self.run.refresh()
        for panel in self.utilities:
            panel.refresh()
        self._notify()
        if outcome is not None and outcome.get("at") != self._last_outcome:
            # New folders or references may exist after an operation.
            first = self._last_outcome is None
            self._last_outcome = outcome.get("at")
            if not first:
                background_tasks.create(self.scan.load_users(), name="eqe-gui users")
                self.scan.changed()
        self.refresh_controls()

    def refresh_controls(self) -> None:
        """Enable controls according to connection and busy state."""
        if self._built_config is None:
            return
        state = self.link.state or {}
        connected = self.link.connected
        busy = bool(state.get("busy"))
        operation = state.get("operation") or {}
        editable = connected and not busy
        self.scan.set_enabled(editable)
        for panel in self.utilities:
            panel.set_enabled(editable)
        stoppable = connected and busy and not operation.get("stopping")
        self.stop_button.set_enabled(stoppable)
        # A disabled red button still looks active, so grey it out.
        self.stop_button.props["color"] = "negative" if stoppable else "grey"

    def _notify(self) -> None:
        """Pop up warnings and outcomes that arrived since the last refresh."""
        for notice in self.link.notices[self._notice_index :]:
            if notice["notice"] == "warning":
                ui.notify(notice["message"], type="warning", timeout=10000)
                continue
            kind, verb = _OUTCOME_NOTICES.get(
                notice["result"], ("info", notice["result"])
            )
            label = (
                "Scan" if notice["kind"] == "scan" else f"Utility {notice['utility']}"
            )
            ui.notify(f"{label} {verb}", type=kind)
        self._notice_index = len(self.link.notices)

    # Actions ---------------------------------------------------------------

    async def stop(self) -> None:
        """Request the running operation to stop."""
        status, _ = await self.post("/stop")
        if status == 202:
            ui.notify("Stopping…", type="warning")

    async def acknowledge(self) -> None:
        """Acknowledge the cleanup-failure alert."""
        alert = (self.link.state or {}).get("alert")
        if alert is not None:
            await self.post(f"/alerts/{alert['id']}/ack")


def _values(select: Any) -> set[str]:
    """Return a select's current value as a set, for keeping typed entries.

    Parameters
    ----------
    select : nicegui.ui.select
        Select element.

    Returns
    -------
    set of str
        The value, or empty.
    """
    return {select.value} if select.value else set()


def build_root(link: BackendLink) -> Callable[[], None]:
    """Return the root page function for ui.run.

    Parameters
    ----------
    link : BackendLink
        Shared connection, started when the first page opens.

    Returns
    -------
    callable
        Builds one ControlPage per browser tab.
    """

    def root() -> None:
        """Build the page for one browser tab."""
        link.start(
            lambda coroutine: background_tasks.create(coroutine, name="eqe-link")
        )
        ui.page_title("EQE experiment control")
        ControlPage(link)

    return root
