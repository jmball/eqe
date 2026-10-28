"""Shared lifecycle and configuration validation, without hardware dependencies."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

from .attributes import AttributeInfo, discover_attributes
from .config import Mode


class Resource(ABC):
    """Connection owned by a session, never by its borrowing adapters.

    Construction must not perform I/O. Disconnect must tolerate partial connection
    and repeated calls. Adapters sharing a resource must coordinate driver access.
    """

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...


class Instrument(ABC):
    """Base for logical instruments; construction never connects or enables outputs."""

    def __init__(self, name: str, mode: Mode, *, capabilities_complete: bool = True):
        self._name = name
        self._mode = mode
        self._attributes = dict(discover_attributes(type(self)))
        self.capabilities_complete = capabilities_complete

    @property
    def name(self) -> str:
        return self._name

    @property
    def mode(self) -> Mode:
        return self._mode

    @property
    def attributes(self) -> Mapping[str, AttributeInfo]:
        """Metadata inspection never reads hardware."""
        return MappingProxyType(self._attributes)

    def update_attribute(self, name: str, **constraints: object) -> None:
        """Set instance-specific limits/choices after config or hardware discovery.

        Access and dtype come from the descriptor and cannot be overridden.
        """
        allowed = {"minimum", "maximum", "choices", "requires_connection"}
        if unknown := constraints.keys() - allowed:
            raise ValueError(f"Unsupported metadata overrides: {sorted(unknown)}")
        self._attributes[name] = replace(self._attributes[name], **constraints)

    def omit_attribute(self, name: str) -> None:
        """Remove an optional capability after discovery, including property access."""
        self._attributes.pop(name, None)

    def validate_settings(
        self, settings: Mapping[str, object], *, connected: bool = False
    ) -> dict[str, object]:
        """Validate requirements without writing; defer connection-dependent values.

        Adapters needing discovery explicitly opt into capabilities_complete=False.
        Call again with connected=True before applying settings. Returned enum
        values are normalized for Python use.
        """
        result: dict[str, object] = {}
        for name, value in settings.items():
            info = self.attributes.get(name)
            if info is None:
                if connected or self.capabilities_complete:
                    raise ValueError(f"{self.name}.{name}: unsupported attribute")
                result[name] = value
                continue
            try:
                checked = info.validate(value, from_config=True)
                defer_read = info.requires_connection and not connected
                if (
                    not info.writable
                    and not defer_read
                    and getattr(self, name) != checked
                ):
                    raise ValueError("Requested value differs from the fixed value")
            except (TypeError, ValueError) as error:
                raise type(error)(f"{self.name}.{name}: {error}") from error
            result[name] = checked
        return result

    @abstractmethod
    def initialize(self) -> None:
        """Initialize using connected resources; do not apply measurement settings."""

    def cleanup(self) -> None:
        """Idempotently release this adapter's outputs, not its borrowed resources.

        Passive adapters may do nothing. Concrete adapters must tolerate partially
        completed initialization and implement cleanup for any additional outputs.
        """

    def _cleanup_values(self, values: Mapping[str, object]) -> None:
        errors: list[Exception] = []
        for name, value in values.items():
            info = self.attributes.get(name)
            if info is not None and info.writable:
                try:
                    setattr(self, name, value)
                except Exception as error:
                    error.add_note(f"Cleaning up {self.name}.{name}")
                    errors.append(error)
        if errors:
            raise ExceptionGroup(f"Cleanup failed for {self.name}", errors)
