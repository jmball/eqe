"""The experiment-control page, generated from the server's description.

Layout: an app bar with the run status and Stop; a sidebar with a Measure tab
(run identity, device, collapsible settings sections, and a sticky Start
footer) and an Instruments tab (utilities); and a main area with the live run
summary and the current and EQE plots.

Nothing here knows specific setting names. Inputs come from GET /config, and
every change is checked by the server (POST /scan/check, debounced), which
decides which fields are active and reports all errors. Errors about missing
names or devices appear once the user has touched them or tried to start, so a
fresh page is not covered in warnings; Start always says what it still needs.
Controls are disabled while an operation runs or the server is unreachable;
Stop stays available whenever an operation runs and the server can be reached.
"""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import PurePath
from typing import Any

from nicegui import background_tasks, ui

from .backend import BackendUnavailable
from .charts import AXIS_COLOR, line_chart
from .fields import FieldInput
from .format import format_value
from .link import BackendLink
from .theme import apply_theme

CHECK_DELAY = 0.3
"""Seconds of inactivity before a changed form is checked."""

REFRESH_INTERVAL = 0.2
"""Seconds between checks for new server state."""

RESULTS = {
    "running": ("Running", "primary", "autorenew"),
    "completed": ("Completed", "positive", "check_circle"),
    "stopped": ("Stopped", "warning", "pause_circle"),
    "failed": ("Failed", "negative", "error"),
    "cleanup_failed": ("Cleanup failed", "negative", "report"),
}
"""Label, colour, and icon for each run or operation result."""

NOTICES = {
    "completed": ("positive", "finished", "check_circle"),
    "stopped": ("warning", "stopped", "pause_circle"),
    "failed": ("negative", "failed", "error"),
    "cleanup_failed": ("negative", "failed to clean up", "report"),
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


def _duration(seconds: float) -> str:
    """Format a duration as m:ss or h:mm:ss.

    Parameters
    ----------
    seconds : float
        Duration in seconds.

    Returns
    -------
    str
        Formatted duration.
    """
    total = max(0, int(round(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _section(title: str) -> Any:
    """Create a titled sidebar section.

    Parameters
    ----------
    title : str
        Section title shown in small capitals.

    Returns
    -------
    nicegui.ui.column
        Column to fill with the section's content.
    """
    column = ui.column().classes("w-full gap-3")
    with column:
        ui.label(title).classes("eqe-overline")
    return column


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
        self.attempted = False
        self.touched: set[str] = set()
        self.user_names: list[str] = []
        self.experiment_names: list[str] = []
        self.references = {
            item["sample_name"]: item for item in config["devices"]["reference_samples"]
        }
        self.inputs: dict[str, FieldInput] = {}
        self.slots: dict[str, tuple[Any, Any, Any]] = {}
        self.groups: list[tuple[Any, list[FieldInput]]] = []

        with ui.column().classes("w-full gap-6 p-5"):
            with _section("Run"):
                self.user = self._name_select("User name", "person", "user_name")
                self.user.on_value_change(self._user_changed)
                self.user_hint = ui.label().classes("text-xs eqe-muted -mt-2")
                self.experiment = self._name_select(
                    "Experiment ID", "folder", "experiment_id"
                )
                self.experiment.on_value_change(lambda _: self._touch("experiment"))
                self.experiment_hint = ui.label().classes("text-xs eqe-muted -mt-2")
                self.name_errors = ui.label().classes("text-negative text-xs -mt-2")

            with _section("Device"):
                for slot, numbers in config["devices"]["slots"].items():
                    self._slot_row(slot, numbers)
                self.device_errors = ui.label().classes("text-negative text-xs")

            with _section("Settings"):
                with ui.row().classes("w-full items-center -mt-1"):
                    self.changed_count = ui.label().classes("text-xs eqe-muted")
                    ui.space()
                    self.reset_all = (
                        ui.button(
                            "Reset all",
                            icon="restart_alt",
                            on_click=self.reset_settings,
                        )
                        .props("flat dense size=sm color=grey-8")
                        .mark("reset_settings")
                    )
                for group in config["settings"]:
                    expansion = (
                        ui.expansion(group["label"])
                        .classes("w-full eqe-section eqe-expansion")
                        .props("dense-toggle")
                    )
                    fields = []
                    with expansion, ui.column().classes("w-full gap-3 px-4 pb-4 pt-1"):
                        for field in group["fields"]:
                            item = FieldInput(field, self.changed)
                            self.inputs[field["path"]] = item
                            fields.append(item)
                    self.groups.append((expansion, fields))
        self._update_summaries()

    def _name_select(self, label: str, icon: str, marker: str) -> Any:
        """Create a select of existing names that also accepts new ones.

        Parameters
        ----------
        label : str
            Field label.
        icon : str
            Material icon shown before the value.
        marker : str
            Test marker.

        Returns
        -------
        nicegui.ui.select
            The select.
        """
        select = (
            ui.select(
                [],
                label=label,
                with_input=True,
                new_value_mode="add-unique",
                clearable=True,
            )
            .props("outlined dense hide-dropdown-icon input-debounce=0")
            .classes("w-full")
            .mark(marker)
        )
        with select.add_slot("prepend"):
            ui.icon(icon, size="20px").classes("eqe-muted")
        return select

    def _slot_row(self, slot: str, numbers: list[int]) -> None:
        """Create the sample and device controls for one mounting slot.

        Parameters
        ----------
        slot : str
            Slot letter.
        numbers : list of int
            Device numbers available in the slot.
        """
        with ui.column().classes("w-full gap-2"):
            sample = (
                ui.select(
                    {name: name for name in self.references},
                    label=f"Sample in slot {slot}",
                    with_input=True,
                    new_value_mode="add-unique",
                    clearable=True,
                    on_change=lambda event, slot=slot: self._sample_changed(
                        slot, event.value
                    ),
                )
                .props("outlined dense input-debounce=0")
                .classes("w-full")
                .mark(f"sample_{slot}")
            )
            with sample.add_slot("prepend"):
                ui.icon("grid_view", size="20px").classes("eqe-muted")
            with ui.row().classes("w-full items-center no-wrap gap-3"):
                ui.label("Device").classes("text-sm eqe-muted w-14")
                device = (
                    ui.toggle(numbers, on_change=lambda _: self._touch("device"))
                    .props("flat toggle-color=primary spread")
                    .classes("grow eqe-device-toggle")
                    .mark(f"device_{slot}")
                )
            note = ui.label().classes("text-xs eqe-muted -mt-1")
            note.set_visibility(False)
            self.slots[slot] = (sample, device, note)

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
            "New user — a folder will be created"
            if user and user not in self.user_names
            else ""
        )
        if unreachable:
            user_hint = (user_hint + " · " if user_hint else "") + (
                "Unreachable: " + ", ".join(unreachable)
            )
        self.user_hint.set_text(user_hint)
        self.user_hint.set_visibility(bool(user_hint))
        experiment_hint = (
            "New experiment — a folder will be created"
            if experiment and experiment not in self.experiment_names
            else ""
        )
        self.experiment_hint.set_text(experiment_hint)
        self.experiment_hint.set_visibility(bool(experiment_hint))

    async def _user_changed(self, _: object) -> None:
        """Reload experiments for the newly selected user.

        Parameters
        ----------
        _ : object
            Change event.
        """
        await self.load_experiments()
        self._touch("user")

    def _touch(self, name: str) -> None:
        """Note that the user has edited a part of the form, then check it.

        Parameters
        ----------
        name : str
            user, experiment, or device.
        """
        self.touched.add(name)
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
        _, device, note = self.slots[slot]
        if sample:
            for other, (other_sample, _, _) in self.slots.items():
                if other != slot and other_sample.value:
                    other_sample.value = None
        reference = self.references.get(sample or "")
        if reference is not None:
            device.value = reference["device_number"]
            note.set_text(
                f"Reference detector {reference['detector']} — device "
                f"{reference['device_number']} is fixed"
            )
        note.set_visibility(reference is not None)
        self.page.refresh_controls()
        self._touch("device")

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
        sample, _, _ = self.slots[slot]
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
            for slot, (sample, device, _) in self.slots.items()
            if sample.value
        ]
        if not chosen:
            return None, "Choose a sample"
        slot, sample, number = chosen[0]
        if number is None:
            return None, f"Choose a device in slot {slot}"
        return {"sample_name": sample, "device_number": number, "slot": slot}, None

    # Footer ------------------------------------------------------------------

    def build_footer(self) -> None:
        """Create the sticky summary and Start button."""
        with ui.row().classes("w-full items-center gap-2"):
            self.kind_chip = ui.chip("", icon="science").props(
                "outline dense square color=primary"
            )
            self.kind_chip.set_visibility(False)
            self.summary = (
                ui.label().classes("text-sm font-medium").mark("scan_summary")
            )
        self.reference_list = ui.column().classes("w-full gap-1").mark("references")
        self.form_errors = ui.column().classes("w-full gap-1")
        self.start_label = "Start scan"
        self.start = (
            ui.button(self.start_label, icon="play_arrow", on_click=self.start_scan)
            .props("unelevated")
            .classes("w-full eqe-start")
            .mark("start")
        )
        self.start_hint = (
            ui.label()
            .classes("text-xs eqe-muted text-center w-full")
            .mark("start_hint")
        )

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
        self._update_summaries()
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
        """Show a check result on the generated inputs and the footer.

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
        names = []
        if self.attempted or "user" in self.touched:
            names += errors.get("user_name", [])
        if self.attempted or "experiment" in self.touched:
            names += errors.get("experiment_id", [])
        self.name_errors.set_text("; ".join(names))
        self.name_errors.set_visibility(bool(names))
        devices = (
            errors.get("devices", [])
            if self.attempted or "device" in self.touched
            else []
        )
        self.device_errors.set_text("; ".join(devices))
        self.device_errors.set_visibility(bool(devices))
        self.form_errors.clear()
        with self.form_errors:
            for message in errors.get("request", []):
                with ui.row().classes("w-full items-start no-wrap gap-1"):
                    ui.icon("error_outline", size="18px", color="negative")
                    ui.label(message).classes("text-sm text-negative")
        self._show_summary(result)
        self._update_summaries()
        self.page.refresh_controls()

    def _show_summary(self, result: dict[str, Any]) -> None:
        """Describe what Start will do and which references it will use.

        Parameters
        ----------
        result : dict
            Check result.
        """
        points = result.get("points")
        kind = result.get("kind")
        label = {"reference": "Reference scan", "eqe": "EQE scan"}.get(kind or "", "")
        self.kind_chip.set_text(label)
        self.kind_chip.set_visibility(bool(label))
        self.summary.set_text("" if points is None else f"{points} wavelengths")
        self.start_label = {
            "reference": "Start reference scan",
            "eqe": "Start EQE scan",
        }.get(kind or "", "Start scan")
        self.start.set_text(self.start_label)
        self.reference_list.clear()
        with self.reference_list:
            for item in result.get("references", []):
                when = _time(item.get("started_at")) or item.get("folder") or ""
                if not item["available"]:
                    icon, color, text = (
                        "cancel",
                        "negative",
                        f"No {item['detector']} reference yet",
                    )
                elif not item.get("usable", True):
                    icon, color, text = (
                        "warning",
                        "warning",
                        f"{item['detector']} reference from {when} is out of range",
                    )
                else:
                    icon, color, text = (
                        "check_circle",
                        "positive",
                        f"Uses the {item['detector']} reference from {when}",
                    )
                with ui.row().classes("w-full items-center no-wrap gap-2"):
                    ui.icon(icon, size="18px", color=color)
                    ui.label(text).classes("text-sm")
        self.start_hint.set_text(self._start_hint(result))

    def _start_hint(self, result: dict[str, Any]) -> str:
        """Say what Start still needs, in plain words.

        Parameters
        ----------
        result : dict
            Check result.

        Returns
        -------
        str
            Empty when ready.
        """
        if result.get("ok"):
            return ""
        errors = result.get("errors", {})
        needs = []
        for key in ("devices", "user_name", "experiment_id"):
            for message in errors.get(key, []):
                needs.append(message[0].lower() + message[1:])
        if any(item.errors for item in self.inputs.values()):
            needs.append("correct the highlighted settings")
        if errors.get("request"):
            needs.append("resolve the problems above")
        return ("To start, " + ", ".join(needs) + ".") if needs else ""

    def _update_summaries(self) -> None:
        """Show each settings section's values and which ones were changed."""
        changed_total = 0
        for expansion, fields in self.groups:
            changed = [item for item in fields if item.changed]
            changed_total += len(changed)
            errors = any(item.errors for item in fields)
            caption = " · ".join(item.summary() for item in fields)
            prefix = f"{len(changed)} changed · " if changed else ""
            expansion.props["caption"] = prefix + caption
            # Mark only sections that need attention or differ from defaults.
            expansion.props.set_optional(
                "icon", "error" if errors else "edit" if changed else None
            )
            expansion.props.set_optional(
                "header-class",
                "text-negative" if errors else "text-primary" if changed else None,
            )
            if errors:
                expansion.value = True
        self.changed_count.set_text(
            f"{changed_total} changed from the defaults"
            if changed_total
            else "All at configured defaults"
        )
        self.reset_all.set_visibility(changed_total > 0)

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
        self.attempted = True
        body, problem = self.body()
        if problem is not None:
            if self.check_result is not None:
                self.show(self.check_result)
            ui.notify(problem, type="warning", position="bottom-right")
            return
        status, result = await self.page.post("/scan", body)
        if status == 202:
            ui.notify("Scan started", type="info", position="bottom-right")
        elif status == 422 and isinstance(result, dict):
            self.show(result.get("detail", {}))
            ui.notify(
                "Some settings need attention", type="warning", position="bottom-right"
            )
        elif status == 409:
            ui.notify(
                "Another operation is running", type="warning", position="bottom-right"
            )

    def reset_settings(self) -> None:
        """Restore every setting to its configured default."""
        for item in self.inputs.values():
            item.value = item.default
        self.changed()

    def set_enabled(self, editable: bool, busy: bool) -> None:
        """Enable inputs that may be edited now.

        Parameters
        ----------
        editable : bool
            Whether an operation may be started.
        busy : bool
            Whether an operation is running.
        """
        self.user.set_enabled(editable)
        self.experiment.set_enabled(editable)
        for slot, (sample, device, _) in self.slots.items():
            sample.set_enabled(editable)
            device.set_enabled(editable and not self.device_locked(slot))
        for path, item in self.inputs.items():
            item.set_enabled(editable and self.is_active(path))
        self.reset_all.set_enabled(editable)
        self.start.set_enabled(editable and self.ready)
        if busy:
            self.start.set_text("Instruments in use")
            self.start.props["icon"] = "hourglass_top"
            self.start_hint.set_text("Settings are locked while an operation runs.")
        else:
            self.start.set_text(self.start_label)
            self.start.props["icon"] = "play_arrow"
            if self.check_result is not None:
                self.start_hint.set_text(self._start_hint(self.check_result))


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
        with ui.column().classes("w-full eqe-section p-4 gap-3"):
            with ui.row().classes("w-full items-center"):
                ui.label(utility["label"]).classes("text-base font-semibold")
                ui.space()
                self.state_chip = ui.chip("", icon="sync").props("dense square outline")
            for field in utility["fields"]:
                self.inputs[field["path"]] = FieldInput(field, self.refresh)
            self.pending = ui.label().classes("text-xs text-warning")
            self.status = (
                ui.label().classes("text-xs eqe-muted").mark(f"status_{self.name}")
            )
            with ui.row().classes("w-full items-center justify-end no-wrap gap-2"):
                ui.button("Defaults", on_click=self.reset).props(
                    "flat no-caps color=grey-7"
                )
                self.apply_button = (
                    ui.button("Apply", icon="check", on_click=self.apply)
                    .props("unelevated no-caps")
                    .classes("px-4")
                    .mark(f"apply_{self.name}")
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
                f"{item.field['label']} {format_value(values.get(path), item.unit)}"
                for path, item in self.inputs.items()
                if path in values
            ]
            by = applied.get("by") or "unknown"
            self.status.set_text(
                f"Last applied: {', '.join(parts)} · {by} · {_time(applied.get('at'))}"
            )
            pending = any(
                path in values and item.value != values[path]
                for path, item in self.inputs.items()
            )
        self.pending.set_text("Not applied yet" if pending else "")
        self.pending.set_visibility(pending)
        self.state_chip.set_text("Changes pending" if pending else "Applied")
        self.state_chip.props["color"] = "warning" if pending else "positive"
        self.state_chip.props["icon"] = "edit" if pending else "check"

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
            ui.notify(f"Applying {self.name}…", type="info", position="bottom-right")
        elif status == 422 and isinstance(result, dict):
            detail = result.get("detail", {})
            ui.notify(
                "; ".join(detail.get("errors", [])),
                type="warning",
                position="bottom-right",
            )
        elif status == 409:
            ui.notify(
                "Another operation is running", type="warning", position="bottom-right"
            )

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


class RunPanel:
    """Live summary and plots of the current or last scan.

    Parameters
    ----------
    page : ControlPage
        Owning page.
    """

    def __init__(self, page: "ControlPage") -> None:
        self.page = page
        self._run_id: str | None = None
        with ui.column().classes("w-full eqe-card p-6 gap-4"):
            self.empty = ui.column().classes("w-full items-center eqe-empty gap-2")
            with self.empty:
                ui.icon("insights", size="48px").classes("eqe-muted")
                ui.label("No measurement yet").classes("text-lg font-semibold")
                ui.label(
                    "Choose a sample and check the settings, then start a scan. "
                    "Measured current and EQE appear here as each point is saved."
                ).classes("eqe-muted text-center max-w-md")
            self.details = ui.column().classes("w-full gap-4")
            with self.details:
                with ui.row().classes("w-full items-start no-wrap gap-3"):
                    with ui.column().classes("gap-0 grow min-w-0"):
                        self.overline = ui.label().classes("eqe-overline")
                        self.title = (
                            ui.label()
                            .classes("text-xl font-semibold")
                            .mark("run_title")
                        )
                        self.subtitle = ui.label().classes("text-sm eqe-muted")
                    self.kind_chip = ui.chip("", icon="science").props(
                        "outline square color=primary"
                    )
                    self.result_chip = ui.chip("").props("square").mark("run_result")
                with ui.column().classes("w-full gap-1"):
                    with ui.row().classes("w-full items-center text-sm gap-4"):
                        self.points = ui.label().classes("font-medium").mark("progress")
                        ui.space()
                        self.timing = ui.label().classes("eqe-muted").mark("timing")
                    self.progress = ui.linear_progress(
                        0, show_value=False, size="8px"
                    ).props("rounded")
                with ui.grid(columns=4).classes("w-full gap-3").mark("readout"):
                    self.metrics = {
                        name: self._metric(label)
                        for name, label in (
                            ("wavelength", "Wavelength"),
                            ("current", "Current"),
                            ("eqe", "EQE"),
                            ("phase", "Phase"),
                        )
                    }
                self.outcome = ui.label().classes("text-sm").mark("outcome")
                with ui.row().classes(
                    "w-full items-center no-wrap gap-2"
                ) as self.saved:
                    ui.icon("folder_open", size="18px").classes("eqe-muted")
                    ui.label("Saved to").classes("text-sm eqe-muted whitespace-nowrap")
                    self.saved_path = ui.label().classes("eqe-mono truncate grow")
                    with self.saved_path:
                        self.saved_tooltip = ui.tooltip("")
                    copy = ui.button(icon="content_copy", on_click=self._copy).props(
                        "flat round dense size=sm color=grey-7"
                    )
                    with copy:
                        ui.tooltip("Copy the folder path")
        with ui.grid().classes("w-full gap-4 grid-cols-1 xl:grid-cols-2"):
            self.current_chart, self.current_scale = self._chart_card(
                "Photocurrent", "Current", "A", 0, "current_scale"
            )
            self.eqe_chart, self.eqe_scale = self._chart_card(
                "External quantum efficiency", "EQE", "%", 1, "eqe_scale"
            )

    def _metric(self, label: str) -> Any:
        """Create one value tile.

        Parameters
        ----------
        label : str
            Quantity name.

        Returns
        -------
        nicegui.ui.label
            The tile's value label.
        """
        with ui.column().classes("eqe-metric gap-0"):
            ui.label(label).classes("eqe-metric-label")
            return ui.label("—").classes("eqe-metric-value")

    def _chart_card(
        self, title: str, label: str, unit: str, color: int, marker: str
    ) -> tuple[Any, Any]:
        """Create a titled chart card with a linear/log switch.

        Parameters
        ----------
        title : str
            Card title.
        label : str
            Quantity name for axes and tooltips.
        unit : str
            Quantity unit.
        color : int
            Series colour index.
        marker : str
            Test marker of the scale toggle.

        Returns
        -------
        tuple
            Chart and scale toggle.
        """
        with ui.column().classes("w-full eqe-card p-4 gap-1"):
            with ui.row().classes("w-full items-center"):
                ui.label(title).classes("text-base font-semibold")
                ui.space()
                scale = (
                    ui.toggle(
                        ["Linear", "Log"],
                        value="Linear",
                        on_change=lambda _: self.refresh(),
                    )
                    .props("dense flat no-caps toggle-color=primary")
                    .classes("eqe-scale")
                    .mark(marker)
                )
            chart = line_chart(label, unit, color)
        return chart, scale

    def _copy(self) -> None:
        """Copy the saved folder path to the clipboard."""
        run = (self.page.link.state or {}).get("run") or {}
        if run.get("directories"):
            ui.clipboard.write(run["directories"][-1])
            ui.notify("Folder path copied", position="bottom-right")

    def refresh(self) -> None:
        """Show the mirrored run."""
        state = self.page.link.state or {}
        run = state.get("run")
        self.empty.set_visibility(run is None)
        self.details.set_visibility(run is not None)
        if run is None:
            self._plot(None)
            return
        device = run["device"]
        rows = run["rows"]
        total = len(run["wavelengths"])
        result = run.get("result") or "running"
        running = result == "running"
        self.overline.set_text("Current measurement" if running else "Last measurement")
        self.title.set_text(
            f"{device['sample_name']} · device {device['device_number']}"
        )
        self.subtitle.set_text(
            f"Slot {device['slot']} · {run.get('user_name', '')} / "
            f"{run.get('experiment_id', '')}"
        )
        self.kind_chip.set_text(
            "Reference scan" if run["kind"] == "reference" else "EQE scan"
        )
        label, color, icon = RESULTS.get(result, (result, "grey", "info"))
        operation = state.get("operation") or {}
        if running and operation.get("stopping"):
            label, color, icon = "Stopping…", "warning", "hourglass_top"
        self.result_chip.set_text(label)
        self.result_chip.props["color"] = color
        self.result_chip.props["icon"] = icon
        self.result_chip.props["text-color"] = "white"
        self.progress.value = len(rows) / total if total else 0
        self.progress.props["color"] = color
        self.points.set_text(f"{len(rows)} of {total} points")
        self.tick()
        last = rows[-1] if rows else {}
        self.metrics["wavelength"].set_text(
            format_value(last.get("wavelength_nm"), "nm") if rows else "—"
        )
        self.metrics["current"].set_text(format_value(last.get("current_a"), "A"))
        eqe = last.get("eqe")
        self.metrics["eqe"].set_text(
            "n/a"
            if run["kind"] == "reference"
            else "—"
            if eqe is None
            else f"{eqe * 100:.3g} %"
        )
        phase = last.get("phase_deg")
        self.metrics["phase"].set_text("—" if phase is None else f"{phase:.1f}°")
        outcome = state.get("outcome") or {}
        if not running and outcome.get("operation_id") == run.get("operation_id"):
            text = f"{label} at {_time(outcome.get('at'))}"
            if outcome.get("message"):
                text += f" — {outcome['message']}"
            self.outcome.set_text(text)
            self.outcome.set_visibility(True)
        else:
            self.outcome.set_visibility(False)
        directories = run.get("directories") or []
        self.saved.set_visibility(bool(directories))
        if directories:
            path = PurePath(directories[-1])
            self.saved_path.set_text(str(PurePath(*path.parts[-3:])))
            self.saved_tooltip.set_text(directories[-1])
        self._plot(run)

    def tick(self) -> None:
        """Update elapsed and remaining time for a running scan."""
        state = self.page.link.state or {}
        run = state.get("run")
        operation = state.get("operation") or {}
        if not run or run.get("result") or operation.get("kind") != "scan":
            self.timing.set_text("")
            return
        started = operation.get("started_at")
        if not started:
            return
        elapsed = (datetime.now(UTC) - datetime.fromisoformat(started)).total_seconds()
        done, total = len(run["rows"]), len(run["wavelengths"])
        text = f"Elapsed {_duration(elapsed)}"
        if done:
            text += f" · About {_duration(elapsed / done * (total - done))} left"
        self.timing.set_text(text)

    def _plot(self, run: dict[str, Any] | None) -> None:
        """Draw the run's points on both charts.

        Parameters
        ----------
        run : dict or None
            Mirrored run, or None before any scan.
        """
        rows = [] if run is None else run["rows"]
        wavelengths = (run or {}).get("wavelengths") or []
        current_log = self.current_scale.value == "Log"
        eqe_log = self.eqe_scale.value == "Log"
        current = [
            [row["wavelength_nm"], row["current_a"]]
            for row in rows
            if row.get("current_a") is not None
            and (not current_log or row["current_a"] > 0)
        ]
        eqe = [
            [row["wavelength_nm"], row["eqe"] * 100]
            for row in rows
            if row.get("eqe") is not None and (not eqe_log or row["eqe"] > 0)
        ]
        reference = run is not None and run["kind"] == "reference"
        for chart, data, log, empty in (
            (self.current_chart, current, current_log, "Waiting for data"),
            (
                self.eqe_chart,
                eqe,
                eqe_log,
                "EQE is not calculated for reference scans"
                if reference
                else "Waiting for data",
            ),
        ):
            if wavelengths:
                low, high = min(wavelengths), max(wavelengths)
                if low == high:
                    low, high = low - 1, high + 1
                chart.options["xAxis"].update(min=low, max=high)
            chart.options["yAxis"]["type"] = "log" if log else "value"
            chart.options["series"][0]["data"] = data
            # Markers help on short scans and clutter long ones.
            chart.options["series"][0]["showSymbol"] = len(data) <= 120
            chart.options["graphic"] = (
                []
                if data
                else [
                    {
                        "type": "text",
                        "left": "center",
                        "top": "middle",
                        "style": {
                            "text": "No measurement yet" if run is None else empty,
                            "fill": AXIS_COLOR,
                            "fontSize": 14,
                        },
                    }
                ]
            )
            chart.update()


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
        apply_theme()
        self.dark = ui.dark_mode(None)
        self._header()
        self.disconnected = (
            ui.row()
            .classes("w-full items-center no-wrap gap-3 px-6 py-2 eqe-banner-warning")
            .style("border-radius: 0")
        )
        with self.disconnected:
            ui.icon("cloud_off", color="warning")
            self.disconnected_text = (
                ui.label().classes("text-sm font-medium").mark("disconnected")
            )
            with self.disconnected_text:
                self.disconnected_detail = ui.tooltip("")
        self.disconnected.set_visibility(False)
        self.shell = ui.row().classes("eqe-shell no-wrap gap-0")
        with self.shell, ui.column().classes("w-full items-center justify-center p-16"):
            ui.spinner(size="lg")
            ui.label("Connecting to the experiment server…").classes("eqe-muted").mark(
                "connecting"
            )
        ui.timer(REFRESH_INTERVAL, self.tick)
        ui.timer(1.0, self._clock)

    def _header(self) -> None:
        """Create the app bar: product name, status, connection, theme, Stop."""
        with ui.header(elevated=False).classes(
            "eqe-header items-center px-6 gap-4 h-16"
        ):
            with ui.row().classes("items-center gap-3 no-wrap"):
                ui.icon("insights", size="28px", color="primary")
                with ui.column().classes("gap-0"):
                    ui.label("EQE Control").classes("text-lg font-bold leading-tight")
                    ui.label("External quantum efficiency").classes(
                        "text-xs eqe-muted leading-tight"
                    )
            ui.separator().props("vertical").classes("mx-2 h-8")
            self.pill = ui.element("div").classes("eqe-pill eqe-pill-idle")
            with self.pill:
                self.pill_spinner = ui.spinner(size="14px", color="primary")
                self.pill_icon = ui.icon("circle", size="10px")
                self.busy = ui.label("Connecting…").mark("busy")
            self.step = ui.label().classes("text-sm eqe-muted truncate").mark("step")
            ui.space()
            with ui.row().classes("items-center gap-2 no-wrap"):
                self.connection_dot = ui.element("span").classes("eqe-dot")
                self.connection = (
                    ui.label("Connecting…")
                    .classes("text-sm eqe-muted")
                    .mark("connection")
                )
            self.theme_button = ui.button(
                icon="brightness_auto", on_click=self._cycle_theme
            ).props("flat round color=grey-7")
            with self.theme_button:
                self.theme_tooltip = ui.tooltip("Theme: follow the system")
            self.stop_button = (
                ui.button("Stop", icon="stop_circle", on_click=self.stop)
                .props("outline color=grey-6")
                .classes("eqe-stop")
                .mark("stop")
            )
            self.stop_button.set_enabled(False)

    def _cycle_theme(self) -> None:
        """Switch between system, dark, and light themes."""
        order = [None, True, False]
        self.dark.value = order[(order.index(self.dark.value) + 1) % 3]
        icon, text = {
            None: ("brightness_auto", "Theme: follow the system"),
            True: ("dark_mode", "Theme: dark"),
            False: ("light_mode", "Theme: light"),
        }[self.dark.value]
        self.theme_button.props["icon"] = icon
        self.theme_tooltip.set_text(text)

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
            ui.notify(
                f"Server unreachable: {error}", type="negative", position="bottom-right"
            )
            return 0, None

    # Building and refreshing -------------------------------------------------

    def build(self) -> None:
        """Build every control from the server's description."""
        self.config = self.link.config or {}
        self._built_config = self.link.config
        self.shell.clear()
        with self.shell:
            with ui.element("div").classes("eqe-sidebar"):
                with (
                    ui.tabs()
                    .classes("w-full")
                    .style("border-bottom: 1px solid var(--eqe-border)")
                    .props(
                        "inline-label align=justify active-color=primary "
                        "indicator-color=primary no-caps"
                    ) as tabs
                ):
                    measure = ui.tab("measure", "Measure", icon="science")
                    instruments = ui.tab("instruments", "Instruments", icon="tune")
                with ui.tab_panels(tabs, value=measure).props("keep-alive"):
                    with ui.tab_panel(measure):
                        with ui.column().classes("w-full h-full no-wrap gap-0"):
                            with ui.scroll_area().classes("grow min-h-0"):
                                self.scan = ScanPanel(self)
                            with ui.column().classes("w-full eqe-footer p-4 gap-2"):
                                self.scan.build_footer()
                    with ui.tab_panel(instruments):
                        with ui.scroll_area().classes("h-full"):
                            with ui.column().classes("w-full gap-4 p-5"):
                                ui.label("Instruments").classes("eqe-overline")
                                ui.label(
                                    "Move the monochromator or run the chopper "
                                    "for alignment. Changes take effect when you "
                                    "apply them; after every scan the instruments "
                                    "return to their rest state."
                                ).classes("text-sm eqe-muted")
                                self.utilities = [
                                    UtilityPanel(self, utility)
                                    for utility in self.config.get("utilities", [])
                                ]
            with ui.element("div").classes("eqe-main"):
                with ui.column().classes("w-full gap-4 max-w-[1500px] mx-auto"):
                    self.alert = ui.column().classes(
                        "w-full eqe-banner eqe-banner-negative gap-2"
                    )
                    with self.alert:
                        with ui.row().classes("w-full items-center no-wrap gap-3"):
                            ui.icon("report", color="negative", size="28px")
                            with ui.column().classes("gap-0 grow"):
                                self.alert_text = (
                                    ui.label()
                                    .classes("font-semibold text-negative")
                                    .mark("alert")
                                )
                                ui.label(
                                    "Check the instruments by hand before "
                                    "continuing; switch outputs off with their own "
                                    "controls if needed."
                                ).classes("text-sm")
                            ui.button("Acknowledge", on_click=self.acknowledge).props(
                                "outline color=negative"
                            ).mark("acknowledge")
                        self.alert_failures = ui.column().classes("gap-0 pl-10")
                    self.alert.set_visibility(False)
                    self.run = RunPanel(self)
        background_tasks.create(self.scan.load_users(), name="eqe-gui users")
        self.scan.changed()

    async def tick(self) -> None:
        """Rebuild or refresh when the mirrored server state changes."""
        if self.link.config is not None and self.link.config != self._built_config:
            self.build()
            self._seen_version = -1
        if self.link.version == self._seen_version:
            return
        self._seen_version = self.link.version
        self._refresh_header()
        if self._built_config is not None:
            self.refresh()

    def _clock(self) -> None:
        """Advance elapsed and remaining times once a second."""
        if self._built_config is not None:
            self.run.tick()

    def _refresh_header(self) -> None:
        """Show connection, status, the current step, and Stop."""
        state = self.link.state or {}
        connected = self.link.connected
        operation = state.get("operation") or {}
        busy = bool(state.get("busy"))
        stopping = bool(operation.get("stopping"))
        self.connection.set_text("Connected" if connected else "Server unreachable")
        self.connection_dot.style(
            f"background: {'#16a34a' if connected else '#dc2626'}"
        )
        if not connected:
            text, style, icon = "Offline", "offline", "cloud_off"
        elif stopping:
            text, style, icon = "Stopping…", "stopping", ""
        elif busy and operation.get("kind") == "scan":
            run = state.get("run") or {}
            done, total = len(run.get("rows", [])), len(run.get("wavelengths", []))
            text, style, icon = f"Scanning · {done}/{total}", "busy", ""
        elif busy:
            text, style, icon = f"Applying {operation.get('utility')}", "busy", ""
        else:
            text, style, icon = "Idle", "idle", "circle"
        self.busy.set_text(text)
        self.pill.classes(
            replace=f"eqe-pill eqe-pill-{style}",
        )
        self.pill_spinner.set_visibility(not icon)
        self.pill_icon.set_visibility(bool(icon))
        if icon:
            self.pill_icon.props["name"] = icon
        self.step.set_text(operation.get("step", "") if busy else "")
        server = getattr(self.link.backend, "base_url", "the experiment server")
        self.disconnected_text.set_text(
            ""
            if connected
            else f"Server unreachable: can't reach {server}, reconnecting… Every "
            "control, including Stop, is disabled until it returns; use the "
            "instruments' own controls in an emergency."
        )
        self.disconnected_detail.set_text(self.link.error or "")
        self.disconnected.set_visibility(not connected)
        stoppable = connected and busy and not stopping
        self.stop_button.set_enabled(stoppable)
        # A disabled red button still looks active, so show an outline instead.
        self.stop_button.props["color"] = "negative" if stoppable else "grey-6"
        self.stop_button.props.set_bool("outline", not stoppable)
        self.stop_button.props.set_bool("unelevated", stoppable)

    def refresh(self) -> None:
        """Show the mirrored state."""
        state = self.link.state or {}
        alert = state.get("alert")
        self.alert.set_visibility(alert is not None)
        if alert is not None:
            self.alert_text.set_text(alert["message"])
            self.alert_failures.clear()
            with self.alert_failures:
                for line in alert["failures"]:
                    ui.label(line).classes("eqe-mono")
        self.run.refresh()
        for panel in self.utilities:
            panel.refresh()
        self._notify()
        outcome = state.get("outcome")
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
        busy = bool(state.get("busy"))
        editable = self.link.connected and not busy
        self.scan.set_enabled(editable, busy)
        for panel in self.utilities:
            panel.set_enabled(editable)
        self._refresh_header()

    def _notify(self) -> None:
        """Pop up warnings and outcomes that arrived since the last refresh."""
        for notice in self.link.notices[self._notice_index :]:
            if notice["notice"] == "warning":
                ui.notify(
                    notice["message"],
                    type="warning",
                    position="bottom-right",
                    timeout=10000,
                    multi_line=True,
                )
                continue
            kind, verb, icon = NOTICES.get(
                notice["result"], ("info", notice["result"], "info")
            )
            label = (
                "Scan" if notice["kind"] == "scan" else f"Utility {notice['utility']}"
            )
            ui.notify(f"{label} {verb}", type=kind, position="bottom-right", icon=icon)
        self._notice_index = len(self.link.notices)

    # Actions ---------------------------------------------------------------

    async def stop(self) -> None:
        """Request the running operation to stop."""
        status, _ = await self.post("/stop")
        if status == 202:
            ui.notify(
                "Stopping — the current instrument step finishes first",
                type="warning",
                position="bottom-right",
            )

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
        ui.page_title("EQE Control")
        ControlPage(link)

    return root
