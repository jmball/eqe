"""Hardware-free tests for shared instrument session lifecycle."""

import unittest

from eqe.instruments.assembly import Instruments
from eqe.instruments.attributes import instrument_attribute
from eqe.instruments.base import Instrument, Resource
from eqe.instruments.config import Mode
from eqe.instruments.session import InstrumentSession


class FakeResource(Resource):
    """Resource fake that records lifecycle events and optional failures."""

    def __init__(
        self,
        name: str,
        events: list[str],
        *,
        connect_error=None,
        disconnect_error=None,
    ):
        """Store lifecycle events and optional connection failures.

        Parameters
        ----------
        name : str
            Resource name.
        events : list of str
            List receiving lifecycle event records.
        connect_error : Exception or None
            Optional exception raised after recording a connection attempt.
        disconnect_error : Exception or None
            Optional exception raised after recording disconnection.
        """
        self.connected = False
        self.name = name
        self.events = events
        self.connect_error = connect_error
        self.disconnect_error = disconnect_error

    def connect(self) -> None:
        """Record a resource connection attempt and raise its configured failure."""
        self.events.append(f"connect:{self.name}")
        if self.connect_error:
            raise self.connect_error
        self.connected = True

    def disconnect(self) -> None:
        """Record a resource disconnection and raise its configured failure."""
        self.connected = False
        self.events.append(f"disconnect:{self.name}")
        if self.disconnect_error:
            raise self.disconnect_error

    def reset(self) -> None:
        """Record an explicitly requested whole-instrument reset while connected.

        Raises
        ------
        RuntimeError
            If the fake resource is disconnected.
        """
        if not self.connected:
            raise RuntimeError("Resource is disconnected")
        self.events.append(f"reset:{self.name}")


class FakeInstrument(Instrument):
    """Instrument fake that records lifecycle events and optional failures."""

    def __init__(
        self,
        name: str,
        resource: Resource,
        events: list[str],
        *,
        initialize_error=None,
        cleanup_error=None,
    ):
        """Store the resource and configured lifecycle failures.

        Parameters
        ----------
        name : str
            Adapter name.
        resource : Resource
            Backing resource.
        events : list of str
            List receiving lifecycle event records.
        initialize_error : Exception or None
            Optional exception raised during initialization.
        cleanup_error : Exception or None
            Optional exception raised during cleanup.
        """
        super().__init__(name, Mode.HARDWARE, resource=resource)
        self.events = events
        self.initialize_error = initialize_error
        self.cleanup_error = cleanup_error

    def initialize(self) -> None:
        """Record initialization and raise any configured startup failure."""
        self.events.append(f"initialize:{self.name}")
        if self.initialize_error:
            raise self.initialize_error

    def cleanup(self) -> None:
        """Record adapter cleanup and raise its configured failure."""
        self.events.append(f"cleanup:{self.name}")
        if self.cleanup_error:
            raise self.cleanup_error


def make_instruments(adapters=(), resources=(), reset_resources=()) -> Instruments:
    """Build an instrument collection from named adapters and resources.

    Parameters
    ----------
    adapters : iterable of (str, Instrument)
        Named adapters to include.
    resources : iterable of (str, Resource)
        Named resources to include.
    reset_resources : iterable of str
        Resource names that the session should reset after connecting all resources.

    Returns
    -------
    Instruments
        Collection containing the supplied adapters, resources, and settings.
    """
    adapters = dict(adapters)
    return Instruments(
        adapters,
        dict(resources),
        {},
        {},
        tuple(reset_resources),
    )


class InstrumentSessionTests(unittest.TestCase):
    """Checks shared resource session startup and cleanup behavior."""

    def test_discovered_constraints_are_checked_only_on_explicit_assignment(self):
        """Connect independently of input settings and check discovered limits on write."""
        events: list[str] = []
        resource = FakeResource("r", events)

        class DiscoveringInstrument(FakeInstrument):
            """Instrument fake that exposes a sensitivity limit after initialization."""

            @instrument_attribute(float)
            def sensitivity(self) -> float:
                """Return the fixed sensitivity reading used to validate discovered limits.

                Returns
                -------
                float
                    Discovered maximum sensitivity.
                """
                return 1.0

            @sensitivity.setter
            def sensitivity(self, value: float) -> None:
                """Record an unexpected sensitivity setting attempt.

                Parameters
                ----------
                value : float
                    Requested sensitivity.
                """
                if not resource.connected:
                    raise RuntimeError("Resource is disconnected")
                events.append("write")

            def initialize(self) -> None:
                """Record initialization and discover a maximum sensitivity of one.

                The setting constraint becomes available only after startup.
                """
                super().initialize()
                self.update_attribute("sensitivity", maximum=1.0)

        adapter = DiscoveringInstrument("a", resource, events)
        instruments = make_instruments([("a", adapter)], [("r", resource)])
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            adapter.sensitivity = 0.5
        with InstrumentSession(instruments):
            self.assertEqual(events, ["connect:r", "initialize:a"])
            with self.assertRaisesRegex(ValueError, "<= 1.0"):
                adapter.sensitivity = 2.0
            self.assertNotIn("write", events)
            adapter.sensitivity = 0.5
            self.assertEqual(events[-1], "write")
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            adapter.sensitivity = 0.5
        self.assertEqual(
            events, ["connect:r", "initialize:a", "write", "cleanup:a", "disconnect:r"]
        )

    def test_resource_reset_is_explicit_and_preserves_connection(self):
        """Never reset during session lifecycle; reset only on an explicit call."""
        events: list[str] = []
        resource = FakeResource("shared", events)
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            resource.reset()
        with InstrumentSession(make_instruments(resources=[("r", resource)])):
            self.assertEqual(events, ["connect:shared"])
            resource.reset()
            self.assertTrue(resource.connected)
            self.assertEqual(events, ["connect:shared", "reset:shared"])
        self.assertEqual(
            events, ["connect:shared", "reset:shared", "disconnect:shared"]
        )
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            resource.reset()

    def test_requested_resource_reset_happens_after_all_connects_before_initialize(
        self,
    ):
        """Reset a shared requested resource once after connections and before init."""
        events: list[str] = []
        first_resource = FakeResource("first", events)
        shared = FakeResource("shared", events)
        first = FakeInstrument("first_adapter", shared, events)
        second = FakeInstrument("second_adapter", shared, events)
        session = InstrumentSession(
            make_instruments(
                [("first", first), ("second", second)],
                [("first", first_resource), ("shared", shared)],
                reset_resources=("shared",),
            )
        )

        session.connect()

        self.assertEqual(
            events,
            [
                "connect:first",
                "connect:shared",
                "reset:shared",
                "initialize:first_adapter",
                "initialize:second_adapter",
            ],
        )
        session.close()

    def test_omitted_reset_policy_skips_reset(self):
        """Skip native reset unless the resource name is explicitly selected."""
        events: list[str] = []
        resource = FakeResource("r", events)
        adapter = FakeInstrument("a", resource, events)

        with InstrumentSession(make_instruments([("a", adapter)], [("r", resource)])):
            self.assertEqual(events, ["connect:r", "initialize:a"])

    def test_requested_reset_failure_disconnects_all_resources_without_init(self):
        """Disconnect all attempted resources after reset fails, without adapter init."""
        events: list[str] = []
        failure = OSError("native reset failed")

        class FailingResetResource(FakeResource):
            """Resource whose native reset fails after connection."""

            def reset(self) -> None:
                """Raise the configured native reset failure."""
                events.append(f"reset:{self.name}")
                raise failure

        first = FakeResource("first", events)
        failing = FailingResetResource("failing", events)
        adapter = FakeInstrument("a", failing, events)
        session = InstrumentSession(
            make_instruments(
                [("a", adapter)],
                [("first", first), ("failing", failing)],
                reset_resources=("failing",),
            )
        )
        with self.assertRaises(OSError) as caught:
            session.connect()
        self.assertIs(caught.exception, failure)
        self.assertEqual(
            events,
            [
                "connect:first",
                "connect:failing",
                "reset:failing",
                "disconnect:failing",
                "disconnect:first",
            ],
        )

    def test_unsupported_reset_is_not_a_silent_noop(self):
        """Keep existing resources constructible while explicitly rejecting reset."""

        class UnsupportedResource(Resource):
            """Minimal resource implementing no native reset operation."""

            def connect(self) -> None:
                """Provide a no-I/O connection for the unsupported-reset test."""

            def disconnect(self) -> None:
                """Provide a no-I/O disconnection for the unsupported-reset test."""

        with self.assertRaisesRegex(
            NotImplementedError, "does not support instrument reset"
        ):
            UnsupportedResource().reset()

    def test_unsupported_requested_reset_disconnects_without_adapter_init(self):
        """Disconnect attempted resources when an explicitly requested reset is unsupported."""
        events: list[str] = []

        class UnsupportedResource(FakeResource):
            """Connected fake resource that does not provide native reset."""

            reset = Resource.reset

        first = FakeResource("first", events)
        unsupported = UnsupportedResource("unsupported", events)
        adapter = FakeInstrument("a", unsupported, events)
        session = InstrumentSession(
            make_instruments(
                [("a", adapter)],
                [("first", first), ("unsupported", unsupported)],
                reset_resources=("unsupported",),
            )
        )

        with self.assertRaisesRegex(NotImplementedError, "does not support"):
            session.connect()

        self.assertEqual(
            events,
            [
                "connect:first",
                "connect:unsupported",
                "disconnect:unsupported",
                "disconnect:first",
            ],
        )

    def test_startup_failure_preserves_primary_and_all_cleanup_failures(self):
        """Preserve startup and cleanup failures together, then make close idempotent."""
        events: list[str] = []
        primary = ValueError("initialize")
        cleanup = RuntimeError("cleanup")
        disconnect = RuntimeError("disconnect")
        resource = FakeResource("r", events, disconnect_error=disconnect)
        adapter = FakeInstrument(
            "a", resource, events, initialize_error=primary, cleanup_error=cleanup
        )
        session = InstrumentSession(
            make_instruments([("a", adapter)], [("r", resource)])
        )
        with self.assertRaises(ExceptionGroup) as caught:
            session.connect()
        self.assertEqual(caught.exception.exceptions, (primary, cleanup, disconnect))
        session.close()
        self.assertEqual(
            events, ["connect:r", "initialize:a", "cleanup:a", "disconnect:r"]
        )

    def test_shared_resource_connected_once_and_cleanup_precedes_reverse_disconnect(
        self,
    ):
        """Connect a shared resource once and clean adapters before disconnecting it."""
        events: list[str] = []
        resource = FakeResource("shared", events)
        first = FakeInstrument("first", resource, events)
        second = FakeInstrument("second", resource, events)
        session = InstrumentSession(
            make_instruments(
                [("first", first), ("second", second)], [("shared", resource)]
            )
        )

        session.connect()
        session.close()

        self.assertEqual(
            events,
            [
                "connect:shared",
                "initialize:first",
                "initialize:second",
                "cleanup:second",
                "cleanup:first",
                "disconnect:shared",
            ],
        )

    def test_close_is_idempotent_and_connect_after_close_is_rejected(self):
        """Make close idempotent and reject reconnecting a closed session."""
        events: list[str] = []
        resource = FakeResource("r", events)
        session = InstrumentSession(make_instruments(resources=[("r", resource)]))
        session.connect()
        session.close()
        session.close()
        with self.assertRaisesRegex(RuntimeError, "cannot be reconnected"):
            session.connect()
        self.assertEqual(events, ["connect:r", "disconnect:r"])

    def test_repeat_connect_is_noop(self):
        """Make repeated connect calls a no-op, including requested resets."""
        events: list[str] = []
        resource = FakeResource("r", events)
        adapter = FakeInstrument("a", resource, events)
        session = InstrumentSession(
            make_instruments(
                [("a", adapter)], [("r", resource)], reset_resources=("r",)
            )
        )
        session.connect()
        session.connect()
        self.assertEqual(events, ["connect:r", "reset:r", "initialize:a"])

    def test_failed_resource_connect_still_disconnects_partial_resource(self):
        """Disconnect a resource even when its connection attempt fails."""
        events: list[str] = []
        error = RuntimeError("connect failed")
        resource = FakeResource("r", events, connect_error=error)
        session = InstrumentSession(make_instruments(resources=[("r", resource)]))
        with self.assertRaises(RuntimeError) as caught:
            session.connect()
        self.assertIs(caught.exception, error)
        self.assertEqual(events, ["connect:r", "disconnect:r"])

    def test_failed_adapter_initialize_is_cleaned_and_resource_disconnected(self):
        """Clean up a failed adapter initialization and disconnect its resource."""
        events: list[str] = []
        resource = FakeResource("r", events)
        error = RuntimeError("initialization failed")
        adapter = FakeInstrument("a", resource, events, initialize_error=error)
        session = InstrumentSession(
            make_instruments([("a", adapter)], [("r", resource)])
        )
        with self.assertRaises(RuntimeError) as caught:
            session.connect()
        self.assertIs(caught.exception, error)
        self.assertEqual(
            events,
            ["connect:r", "initialize:a", "cleanup:a", "disconnect:r"],
        )

    def test_cleanup_and_disconnect_errors_do_not_stop_remaining_cleanup(self):
        """Continue all cleanup after adapter and resource failures."""
        events: list[str] = []
        r1 = FakeResource("r1", events, disconnect_error=RuntimeError("d1"))
        r2 = FakeResource("r2", events, disconnect_error=RuntimeError("d2"))
        a1 = FakeInstrument("a1", r1, events, cleanup_error=RuntimeError("c1"))
        a2 = FakeInstrument("a2", r2, events, cleanup_error=RuntimeError("c2"))
        session = InstrumentSession(
            make_instruments([("a1", a1), ("a2", a2)], [("r1", r1), ("r2", r2)])
        )
        session.connect()
        with self.assertRaises(ExceptionGroup) as caught:
            session.close()
        self.assertEqual(len(caught.exception.exceptions), 4)
        self.assertEqual(
            events,
            [
                "connect:r1",
                "connect:r2",
                "initialize:a1",
                "initialize:a2",
                "cleanup:a2",
                "cleanup:a1",
                "disconnect:r2",
                "disconnect:r1",
            ],
        )

    def test_context_preserves_body_and_cleanup_errors_together(self):
        """Preserve both context body and cleanup errors."""
        events: list[str] = []
        resource = FakeResource("r", events)
        adapter = FakeInstrument(
            "a", resource, events, cleanup_error=RuntimeError("cleanup")
        )
        session = InstrumentSession(
            make_instruments([("a", adapter)], [("r", resource)])
        )
        body_error = ValueError("body")
        with self.assertRaises(BaseExceptionGroup) as caught:
            with session:
                raise body_error
        self.assertIs(caught.exception.exceptions[0], body_error)
        self.assertEqual(len(caught.exception.exceptions), 2)

    def test_successful_context_connects_and_cleans_up(self):
        """Connect and clean up in a context without resetting resources."""
        events: list[str] = []
        resource = FakeResource("r", events)
        adapter = FakeInstrument("a", resource, events)
        session = InstrumentSession(
            make_instruments([("a", adapter)], [("r", resource)])
        )
        with session as active:
            self.assertIs(active, session)
        self.assertEqual(
            events,
            ["connect:r", "initialize:a", "cleanup:a", "disconnect:r"],
        )


if __name__ == "__main__":
    unittest.main()
