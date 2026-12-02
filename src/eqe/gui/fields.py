"""Generated inputs for fields described by the server.

A field description has a path, label, unit, type, default, limits, and
choices. Fields with choices become selects whose options show their values in
engineering units; booleans become switches; everything else becomes a number
input with its unit as a suffix and its allowed range as a hint shown while
editing. Every input offers a reset to its configured default when changed.
"""

from collections.abc import Callable
from typing import Any

from nicegui import ui

from .format import format_value


def range_hint(field: dict[str, Any]) -> str:
    """Describe a field's allowed range.

    Parameters
    ----------
    field : dict
        Field description.

    Returns
    -------
    str
        Such as "Allowed 300 nm – 1.5 µm"; empty without limits.
    """
    unit = field.get("unit") or ""
    low, high = field.get("minimum"), field.get("maximum")
    if low is not None and high is not None:
        return f"Allowed {format_value(low, unit)} – {format_value(high, unit)}"
    if low is not None:
        return f"At least {format_value(low, unit)}"
    if high is not None:
        return f"At most {format_value(high, unit)}"
    return ""


class FieldInput:
    """One generated input with reset-to-default and server-reported errors.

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
        self.path: str = field["path"]
        self.kind: str = field["type"]
        self.default = field["default"]
        self.unit: str = field.get("unit") or ""
        self._on_change = on_change
        self._errors: list[str] = []
        self.element: Any
        self.message: Any = None
        if self.kind == "bool":
            with ui.row().classes("w-full items-center no-wrap gap-1 min-h-[40px]"):
                self.element = ui.switch(
                    field["label"], value=bool(self.default), on_change=self._changed
                ).classes("grow")
                self.reset_button = self._reset_button()
            self.message = ui.label().classes("text-negative text-xs")
            self.message.set_visibility(False)
        elif field["choices"]:
            options = {
                choice: format_value(choice, self.unit) for choice in field["choices"]
            }
            self.element = (
                ui.select(
                    options,
                    label=field["label"],
                    value=self.default,
                    on_change=self._changed,
                )
                .props("outlined dense options-dense hide-bottom-space")
                .classes("w-full")
            )
            with self.element.add_slot("append"):
                self.reset_button = self._reset_button()
        else:
            self.element = (
                ui.number(
                    label=field["label"],
                    value=self.default,
                    suffix=self.unit or None,
                    precision=0 if self.kind == "int" else None,
                    on_change=self._changed,
                )
                .props("outlined dense hide-hint hide-bottom-space")
                .classes("w-full")
            )
            hint = range_hint(field)
            if hint:
                self.element.props["hint"] = hint
            with self.element.add_slot("append"):
                self.reset_button = self._reset_button()
        self.element.mark(self.path)
        self._update_reset()

    def _reset_button(self) -> Any:
        """Create the hidden reset-to-default button.

        Returns
        -------
        nicegui.ui.button
            Small icon button with a tooltip naming the default.
        """
        button = (
            ui.button(icon="restart_alt", on_click=self.reset)
            .props("flat round dense size=sm color=grey-7")
            .mark(f"reset:{self.path}")
        )
        with button:
            ui.tooltip(f"Reset to {format_value(self.default, self.unit)}")
        return button

    def _changed(self, _: object) -> None:
        """Update the reset control and notify the owner.

        Parameters
        ----------
        _ : object
            Change event.
        """
        self._update_reset()
        self._on_change()

    def _update_reset(self) -> None:
        """Show the reset control only when the value differs from default."""
        self.reset_button.set_visibility(self.changed)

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
        self._update_reset()

    @property
    def changed(self) -> bool:
        """Report whether the value differs from the configured default.

        Returns
        -------
        bool
            True if the value would be sent as an override.
        """
        return self.value != self.default

    def reset(self) -> None:
        """Restore the configured default."""
        self.value = self.default

    def summary(self) -> str:
        """Describe the current value briefly, for collapsed sections.

        Returns
        -------
        str
            Such as "Time constant 10 ms" or "Automatic settling on".
        """
        return f"{self.field['label']} {format_value(self.value, self.unit)}"

    def show_errors(self, errors: list[str]) -> None:
        """Mark the input invalid with the server's messages, or clear it.

        Parameters
        ----------
        errors : list of str
            Messages; empty clears the error.
        """
        self._errors = list(errors)
        text = "; ".join(errors)
        if self.message is not None:
            self.message.set_text(text)
            self.message.set_visibility(bool(errors))
        else:
            self.element.props.set_bool("error", bool(errors))
            self.element.props.set_optional("error-message", text or None)

    @property
    def errors(self) -> list[str]:
        """Return the messages currently shown.

        Returns
        -------
        list of str
            Server-reported errors for this field.
        """
        return list(self._errors)

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable the input and its reset control.

        Parameters
        ----------
        enabled : bool
            Whether the input accepts changes.
        """
        self.element.set_enabled(enabled)
        self.reset_button.set_enabled(enabled)
