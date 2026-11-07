"""Connection ownership for installed drivers that manage their own VISA sessions."""

from collections.abc import Callable, Mapping
from typing import Any

from ..base import Resource


class DriverResource(Resource):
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
    reset_method, completion_method : str or None, optional
        Native explicit reset and completion methods. Omit reset_method for
        instruments without a documented whole-instrument reset.
    """

    def __init__(
        self,
        resource_name: str,
        *,
        driver_factory: Callable[[], Any],
        connect_options: Mapping[str, Any] | None = None,
        reset_method: str | None = None,
        completion_method: str | None = None,
    ):
        if not isinstance(resource_name, str) or not resource_name.strip():
            raise ValueError("resource_name must be a nonempty VISA address")
        self.resource_name = resource_name
        self._factory = driver_factory
        self._options = dict(connect_options or {})
        self._reset_method = reset_method
        self._completion_method = completion_method
        self._driver: Any = None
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
    def native_driver(self) -> Any:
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
    def driver(self) -> Any:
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

    def reset(self) -> None:
        """Reset all shared channels explicitly and wait for native completion.

        This restores native defaults, including output and acquisition settings.
        Reinitialize adapters and reapply experiment settings afterward.
        """
        if self._reset_method is None:
            return super().reset()
        driver = self.driver
        getattr(driver, self._reset_method)()
        if self._completion_method is not None:
            result = getattr(driver, self._completion_method)()
            if result is not None and result != 1:
                raise RuntimeError("Instrument did not confirm reset completion")
