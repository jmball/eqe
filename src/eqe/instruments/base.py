"""Shared instrument identity, attribute metadata, and lifecycle contracts."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Any, ClassVar, Self

from .attributes import AttributeInfo, discover_attributes
from .config import Mode


class Resource(ABC):
    """Define connection, explicit reset, and disconnection of a physical controller.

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
    Override reset() when supported; its default raises NotImplementedError.
    Sessions never call reset automatically. A reset affects all logical adapters
    sharing this physical resource and may invalidate their initialized state.
    Resources used by factories declare driver_id and own their constructor
    property validation; from_properties() is the TOML construction boundary.
    """

    driver_id: ClassVar[str] = ""

    @classmethod
    def from_properties(cls, properties: Mapping[str, object]) -> Self:
        """Construct using this resource's own connection-property schema.

        Concrete constructors validate their arguments without I/O. Override
        this method if configuration needs conversion before construction.

        Parameters
        ----------
        properties : mapping
            Resource-specific installation fields from TOML.

        Returns
        -------
        Resource
            Disconnected instance of the selected concrete class.
        """
        arguments: dict[str, Any] = dict(properties)
        return cls(**arguments)

    @abstractmethod
    def connect(self) -> None:
        """Open communication without enabling outputs, settings writes, or reset.

        Disable a native driver's reset-on-connect option where one exists.
        Whole-instrument reset is a separate explicit operation.
        """
        ...

    @abstractmethod
    def disconnect(self) -> None:
        """Release communication, tolerating partial connection and repeated calls."""
        ...

    def reset(self) -> None:
        """Explicitly restore documented native defaults on the connected instrument.

        Concrete implementations delegate to the driver's whole-instrument reset,
        reject disconnected requests, and wait for completion before returning.
        Document the defaults and effects on outputs, settings, and stored data.
        Keep the resource connected or report a failure; never silently reconnect.
        Restore any required adapter initialization and experiment configuration
        explicitly afterward. All logical channels sharing the resource are affected.

        This is not acquisition-buffer clearing. Acquisition may clear or discard
        stale samples internally without changing the instrument configuration.
        Resource.connect() never resets. A session can explicitly request reset
        through resource configuration before adapter initialization. No reset occurs
        implicitly during acquisition or cleanup. Unsupported resources must fail rather than imply success.

        Raises
        ------
        NotImplementedError
            If this resource does not implement native instrument reset.
        RuntimeError
            If a supporting implementation is called while disconnected.
            Native driver and communication failures propagate.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support instrument reset"
        )


class Instrument(ABC):
    """Provide identity, attribute metadata, and lifecycle hooks for adapters.

    An adapter presents one instrument function to the experiment, such as a
    lock-in amplifier or one LED output. Role-specific subclasses define that
    function's interface, and concrete adapters translate it into driver calls.
    This base supplies the logical name, implementation mode, property metadata,
    and lifecycle hooks. Settings are validated when properties are assigned.

    Concrete adapters implement initialize() and declare their supported
    properties with instrument_attribute. They may borrow a Resource to access
    hardware; passive adapters may need none. The session connects resources
    before initialization and calls cleanup() before disconnecting resources.
    Adapters override cleanup() when they have outputs or state to release.

    Construction never connects, applies measurement settings, or enables outputs.
    Hardware-backed setters must reject writes while their resource/driver is
    disconnected. They must not queue writes or cache them for later application.
    Passive installation-fixed properties may be readable without a connection.
    """

    def __init__(self, name: str, mode: Mode, resource: Resource | None = None):
        """Record identity and discover declared attributes without performing I/O.

        Parameters
        ----------
        name : str
            Logical instrument name used in configuration and diagnostics.
        mode : Mode
            Hardware, virtual, or disabled implementation mode.
        resource : Resource or None, optional
            Borrowed controller; None for passive or resource-free adapters.
            The session owns its connection, and this reference is read-only.
        """
        self._resource = resource
        self._name = name
        self._mode = mode
        self._attributes = dict(discover_attributes(type(self)))

    @property
    def resource(self) -> Resource | None:
        """Return the borrowed controller without transferring ownership.

        Returns
        -------
        Resource or None
            Shared controller, or None for an adapter without one.
        """
        return self._resource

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
