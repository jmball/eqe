"""Hardware-free tests for the shared native-driver resource lifecycle."""

import pytest

from eqe.instruments.adapters.common import DriverResource


class FakeDriver:
    """Record driver lifecycle calls and optionally fail selected operations."""

    def __init__(self, *, fail_connect=False, fail_disconnect=False, complete=True):
        """Initialize call history and configured failure behavior."""
        self.fail_connect = fail_connect
        self.fail_disconnect = fail_disconnect
        self.complete = complete
        self.calls = []

    def connect(self, resource_name, **options):
        """Record connection arguments and optionally fail after partial setup."""
        self.calls.append(("connect", resource_name, options))
        if self.fail_connect:
            raise OSError("partial connection failure")

    def disconnect(self):
        """Record disconnection and optionally fail."""
        self.calls.append(("disconnect",))
        if self.fail_disconnect:
            raise OSError("disconnect failure")

    def reset(self):
        """Record native reset."""
        self.calls.append(("reset",))

    def wait_complete(self):
        """Record a native operation-completion barrier."""
        self.calls.append(("wait_complete",))
        return self.complete


class FakeResetResource(DriverResource):
    """Provide explicit reset behavior for the fake reset-capable driver."""

    def reset(self):
        """Reset the connected fake and wait for its completion result."""
        driver = self.driver
        driver.reset()
        if not driver.wait_complete():
            raise RuntimeError("Instrument did not confirm reset completion")


class DriverResourceTests:
    """Check lazy ownership, cleanup, reset, and connection guards."""

    def setup_method(self):
        """Create an unconstructed fake driver and lazy resource."""
        self.driver = FakeDriver()
        self.factory_calls = []

        def factory():
            self.factory_calls.append("factory")
            return self.driver

        self.resource = FakeResetResource(
            "GPIB0::12::INSTR",
            driver_factory=factory,
            connect_options={"timeout": 2500},
        )

    def test_construction_is_lazy_and_connect_forwards_options(self):
        """Resource construction performs no driver creation or connection."""
        assert self.factory_calls == []
        assert not self.resource.connected
        with pytest.raises(RuntimeError, match="disconnected"):
            _ = self.resource.driver

        self.resource.connect()
        assert self.factory_calls == ["factory"]
        assert self.resource.connected
        assert self.resource.driver is self.driver
        assert self.driver.calls == [("connect", "GPIB0::12::INSTR", {"timeout": 2500})]

    def test_disconnected_native_metadata_reuses_driver_at_connection(self):
        """Inspecting the native instance constructs once without opening hardware."""
        assert self.resource.native_driver is self.driver
        assert self.resource.native_driver is self.driver
        assert self.factory_calls == ["factory"]
        assert not self.resource.connected
        assert self.driver.calls == []
        with pytest.raises(RuntimeError, match="disconnected"):
            _ = self.resource.driver
        self.resource.connect()
        assert self.factory_calls == ["factory"]
        assert self.resource.connected
        assert self.resource.driver is self.driver

    def test_disconnect_releases_a_metadata_only_driver(self):
        """A constructed native instance can be released without ever connecting."""
        _ = self.resource.native_driver
        self.resource.disconnect()
        self.resource.disconnect()
        assert not self.resource.connected
        assert self.driver.calls == [("disconnect",)]

    def test_repeated_connect_is_rejected_and_disconnect_is_idempotent(self):
        """Only one native connection is owned and disconnected once."""
        self.resource.connect()
        with pytest.raises(RuntimeError, match="already connected"):
            self.resource.connect()
        self.resource.disconnect()
        self.resource.disconnect()
        assert not self.resource.connected
        assert self.driver.calls == [
            ("connect", "GPIB0::12::INSTR", {"timeout": 2500}),
            ("disconnect",),
        ]

    def test_partial_connection_failure_attempts_native_cleanup(self):
        """A failed connect leaves the resource disconnected after cleanup."""
        self.driver.fail_connect = True
        with pytest.raises(OSError, match="partial connection failure"):
            self.resource.connect()
        assert not self.resource.connected
        assert self.driver.calls == [
            ("connect", "GPIB0::12::INSTR", {"timeout": 2500}),
            ("disconnect",),
        ]

    def test_partial_failure_notes_cleanup_error_without_hiding_original(self):
        """Native cleanup failure is noted while the connect error propagates."""
        self.driver.fail_connect = True
        self.driver.fail_disconnect = True
        with pytest.raises(OSError, match="partial connection failure") as caught:
            self.resource.connect()
        assert any(
            "Partial connection cleanup failed" in note
            for note in caught.value.__notes__
        )

    def test_reset_uses_native_completion_barrier(self):
        """Explicit reset waits for the configured native completion method."""
        self.resource.connect()
        self.resource.reset()
        assert self.driver.calls[-2:] == [("reset",), ("wait_complete",)]

    def test_reset_requires_connection_and_rejects_unconfirmed_completion(self):
        """Reset rejects disconnected access and a false completion response."""
        with pytest.raises(RuntimeError, match="disconnected"):
            self.resource.reset()
        self.resource.connect()
        self.driver.complete = False
        with pytest.raises(RuntimeError, match="did not confirm"):
            self.resource.reset()
        assert self.driver.calls[-2:] == [("reset",), ("wait_complete",)]

    def test_unsupported_reset_propagates_not_implemented(self):
        """A resource without a configured native reset reports unsupported."""
        resource = DriverResource(
            "GPIB0::12::INSTR", driver_factory=lambda: self.driver
        )
        with pytest.raises(NotImplementedError):
            resource.reset()
