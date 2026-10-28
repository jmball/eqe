"""Shared lifecycle and configuration validation, without hardware dependencies."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

from .attributes import AttributeInfo, discover_attributes
from .config import Mode


class Resource(ABC):
    """Define how to connect and disconnect a physical instrument or controller.

    A concrete resource can hold a complete driver instance and its connection
    arguments. Its connect() and disconnect() methods delegate to that driver;
    the driver can continue to own the underlying serial or VISA connection.
    Resources do not have to expose or manage raw transport handles themselves.

    Instrument adapters borrow a resource to issue device commands. Several
    logical adapters, such as LED outputs on one power supply, can share the
    same resource. The session connects it once before initializing adapters
    and disconnects it after adapter cleanup. Adapters do not disconnect a
    borrowed resource and must coordinate access when sharing one.

    Subclasses implement both lifecycle methods. Construction must not perform
    I/O, and disconnect() must tolerate partial connection and repeated calls.
    """

    @abstractmethod
    def connect(self) -> None:
        """Open communication without enabling outputs or applying settings."""
        ...

    @abstractmethod
    def disconnect(self) -> None:
        """Release communication, tolerating partial connection and repeated calls."""
        ...


class Instrument(ABC):
    """Provide identity, attribute metadata, and lifecycle hooks for adapters.

    An adapter presents one instrument function to the experiment, such as a
    lock-in amplifier or one LED output. Role-specific subclasses define that
    function's interface, and concrete adapters translate it into driver calls.
    This base supplies the logical name, implementation mode, property metadata,
    and validation of requested settings without applying them.

    Concrete adapters implement initialize() and declare their supported
    properties with instrument_attribute. They may borrow a Resource to access
    hardware; passive adapters may need none. The session connects resources
    before initialization and calls cleanup() before disconnecting resources.
    Adapters override cleanup() when they have outputs or state to release.

    Construction never connects, applies measurement settings, or enables outputs.
    """

    def __init__(self, name: str, mode: Mode, *, capabilities_complete: bool = True):
        """Record identity and discover declared attributes without performing I/O.

        Parameters
        ----------
        name : str
            Logical instrument name used in configuration and diagnostics.
        mode : Mode
            Hardware, virtual, or disabled implementation mode.
        capabilities_complete : bool, optional
            Whether all supported attributes are known at construction. If false,
            unknown settings are deferred until post-connection validation.
        """
        self._name = name
        self._mode = mode
        self._attributes = dict(discover_attributes(type(self)))
        self.capabilities_complete = capabilities_complete

    @property
    def name(self) -> str:
        """Return the logical configuration identity.

        Returns
        -------
        str
            Name used for settings, role references, and diagnostics.
        """
        return self._name

    @property
    def mode(self) -> Mode:
        """Return the implementation mode without inspecting hardware.

        Returns
        -------
        Mode
            Hardware, virtual, or disabled mode declared at construction.
        """
        return self._mode

    @property
    def attributes(self) -> Mapping[str, AttributeInfo]:
        """Inspect supported attribute metadata without reading hardware.

        Returns
        -------
        Mapping[str, AttributeInfo]
            Read-only view of this instance's supported attributes.
        """
        return MappingProxyType(self._attributes)

    def update_attribute(self, name: str, **constraints: object) -> None:
        """Set instance-specific limits/choices after config or hardware discovery.

        Access and dtype come from the descriptor and cannot be overridden.

        Parameters
        ----------
        name : str
            Existing attribute whose metadata should be replaced.
        **constraints : object
            Overrides for minimum, maximum, or choices.

        Raises
        ------
        KeyError
            If the attribute does not exist.
        ValueError
            If a metadata field is unsupported or bounds are invalid.
        """
        allowed = {"minimum", "maximum", "choices"}
        if unknown := constraints.keys() - allowed:
            raise ValueError(f"Unsupported metadata overrides: {sorted(unknown)}")
        self._attributes[name] = replace(self._attributes[name], **constraints)

    def omit_attribute(self, name: str) -> None:
        """Remove an optional capability after discovery, including property access.

        Parameters
        ----------
        name : str
            Attribute to remove. An already absent attribute is ignored.
        """
        self._attributes.pop(name, None)

    def validate_settings(
        self, settings: Mapping[str, object], *, connected: bool = False
    ) -> dict[str, object]:
        """Validate requirements without writing; defer unresolved capabilities.

        Adapters needing discovery explicitly opt into capabilities_complete=False.
        Call again with connected=True before applying settings. Returned enum
        values are normalized for Python use.

        Parameters
        ----------
        settings : Mapping[str, object]
            Requested attribute values in the documented units. Enum strings
            from configuration are accepted and normalized.
        connected : bool, optional
            Whether initialization has completed, requiring all requested
            attributes to be supported. Defaults to false. Known fixed values
            are compared immediately regardless of connection state.

        Returns
        -------
        dict[str, object]
            Validated values with enum strings converted to enum members. Values
            requiring unresolved capabilities may remain pending before connection.

        Raises
        ------
        TypeError
            If a known attribute's value has an incompatible type.
        ValueError
            If a requirement is unsupported, outside constraints, or conflicts
            with a known fixed value.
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
                if not info.writable and getattr(self, name) != checked:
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
        """Attempt ordered shutdown writes for supported, writable attributes.

        Parameters
        ----------
        values : Mapping[str, object]
            Shutdown values in the order they should be applied. Unsupported
            and read-only attributes are skipped.

        Raises
        ------
        ExceptionGroup
            If any write fails, after all eligible writes have been attempted.
        """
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
