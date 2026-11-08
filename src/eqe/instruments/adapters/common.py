"""Connection ownership for installed drivers that manage their own VISA sessions."""

from collections.abc import Callable, Mapping
from typing import Any, Generic, Protocol, TypeVar

from ..base import Resource


class NativeDriver(Protocol):
    """Describe only the connection lifecycle shared by the current native drivers."""

    def connect(self, resource_name: str, **options: Any) -> None:
        """Open the native connection.

        Parameters
        ----------
        resource_name : str
            Native resource address.
        **options : object
            Native connection keyword arguments.
        """
        ...

    def disconnect(self) -> None:
        """Release the native connection, tolerating partial connection."""
        ...


DriverT = TypeVar("DriverT", bound=NativeDriver, covariant=True)


class DriverResource(Resource, Generic[DriverT]):
    """Own one driver connection shared by logical instrument adapters.

    Driver construction and imports are lazy. native_driver allows adapters to
    inspect fixed driver metadata before connecting, without instrument I/O. Disconnect
    delegates to the driver, which owns its transport. VISA managers passed in
    connect_options remain caller-owned, following the native drivers' policy.

    Parameters
    ----------
    resource_name : str
        VISA resource address or alias.
    driver_factory : callable
        Construct a disconnected installed driver without arguments.
    connect_options : mapping, optional
        Keyword arguments passed unchanged to the native connect method.
    """

    def __init__(
        self,
        resource_name: str,
        *,
        driver_factory: Callable[[], DriverT],
        connect_options: Mapping[str, Any] | None = None,
    ):
        if not isinstance(resource_name, str) or not resource_name.strip():
            raise ValueError("resource_name must be a nonempty VISA address")
        if connect_options is not None and not isinstance(connect_options, Mapping):
            raise TypeError("connect_options must be a mapping")
        if connect_options is not None and any(
            not isinstance(key, str) for key in connect_options
        ):
            raise TypeError("connect_options keys must be strings")
        if connect_options is not None and "resource_name" in connect_options:
            raise ValueError("connect_options must not override resource_name")
        self.resource_name = resource_name
        self._factory = driver_factory
        self._options = dict(connect_options or {})
        self._driver: DriverT | None = None
        self._connected = False

    @property
    def connected(self) -> bool:
        """Return whether this resource has completed connection.

        Returns
        -------
        bool
            True until disconnection starts after a successful connect.
        """
        return self._connected

    @property
    def native_driver(self) -> DriverT:
        """Construct the owned driver on demand without opening a connection.

        Use this to read installation-independent metadata explicitly documented
        by the native driver as requiring no connection. Hardware operations use
        driver instead, which enforces the connected state. The resource owns
        this instance; callers must not connect or disconnect it directly.

        Returns
        -------
        object
            Native driver instance, reused by connect().
        """
        if self._driver is None:
            try:
                self._driver = self._factory()
            except ImportError as error:
                raise ImportError(
                    f"{type(self).__name__} requires an unavailable driver dependency "
                    f"({error.name or error}); install eqe[hardware]"
                ) from error
        return self._driver

    @property
    def driver(self) -> DriverT:
        """Return the connected native driver or reject disconnected access.

        Returns
        -------
        object
            Borrowed driver; adapters must not close it themselves.
        """
        if not self.connected:
            raise RuntimeError("Instrument resource is disconnected")
        return self.native_driver

    def connect(self) -> None:
        """Construct and connect the driver once, cleaning up partial failures."""
        if self.connected:
            raise RuntimeError("Instrument resource is already connected")
        driver = self.native_driver
        try:
            driver.connect(self.resource_name, **self._options)
        except BaseException as error:
            self._driver = None
            try:
                driver.disconnect()
            except Exception as cleanup_error:
                error.add_note(f"Partial connection cleanup failed: {cleanup_error}")
            raise
        self._connected = True

    def disconnect(self) -> None:
        """Release the driver connection; repeated calls are harmless."""
        self._connected = False
        driver, self._driver = self._driver, None
        if driver is not None:
            driver.disconnect()
