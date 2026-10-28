"""Hardware-free tests for shared instrument session lifecycle."""

import unittest

from eqe.instruments.assembly import Instruments
from eqe.instruments.attributes import instrument_attribute
from eqe.instruments.base import Instrument, Resource
from eqe.instruments.config import Mode
from eqe.instruments.session import InstrumentSession


class FakeResource(Resource):
    def __init__(
        self,
        name: str,
        events: list[str],
        *,
        connect_error=None,
        disconnect_error=None,
    ):
        self.name = name
        self.events = events
        self.connect_error = connect_error
        self.disconnect_error = disconnect_error

    def connect(self) -> None:
        self.events.append(f"connect:{self.name}")
        if self.connect_error:
            raise self.connect_error

    def disconnect(self) -> None:
        self.events.append(f"disconnect:{self.name}")
        if self.disconnect_error:
            raise self.disconnect_error


class FakeInstrument(Instrument):
    def __init__(
        self,
        name: str,
        resource: Resource,
        events: list[str],
        *,
        initialize_error=None,
        cleanup_error=None,
    ):
        super().__init__(name, Mode.HARDWARE)
        self.resource = resource
        self.events = events
        self.initialize_error = initialize_error
        self.cleanup_error = cleanup_error

    def initialize(self) -> None:
        self.events.append(f"initialize:{self.name}")
        if self.initialize_error:
            raise self.initialize_error

    def cleanup(self) -> None:
        self.events.append(f"cleanup:{self.name}")
        if self.cleanup_error:
            raise self.cleanup_error


def make_instruments(adapters=(), resources=(), requested=None) -> Instruments:
    adapters = dict(adapters)
    return Instruments(
        adapters,
        dict(resources),
        {},
        {},
        requested or {name: {} for name in adapters},
    )


class InstrumentSessionTests(unittest.TestCase):
    def test_discovered_constraint_failure_cleans_up_without_applying_setting(self):
        events: list[str] = []
        resource = FakeResource("r", events)

        class DiscoveringInstrument(FakeInstrument):
            @instrument_attribute(float)
            def sensitivity(self) -> float:
                return 1.0

            @sensitivity.setter
            def sensitivity(self, value: float) -> None:
                events.append("unexpected-write")

            def initialize(self) -> None:
                super().initialize()
                self.update_attribute("sensitivity", maximum=1.0)

        adapter = DiscoveringInstrument("a", resource, events)
        instruments = make_instruments(
            [("a", adapter)], [("r", resource)], {"a": {"sensitivity": 2.0}}
        )
        with self.assertRaisesRegex(ValueError, "a.sensitivity"):
            InstrumentSession(instruments).connect()
        self.assertEqual(
            events, ["connect:r", "initialize:a", "cleanup:a", "disconnect:r"]
        )

    def test_startup_failure_preserves_primary_and_all_cleanup_failures(self):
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
        events: list[str] = []
        resource = FakeResource("r", events)
        adapter = FakeInstrument("a", resource, events)
        session = InstrumentSession(
            make_instruments([("a", adapter)], [("r", resource)])
        )
        session.connect()
        session.connect()
        self.assertEqual(events, ["connect:r", "initialize:a"])

    def test_failed_resource_connect_still_disconnects_partial_resource(self):
        events: list[str] = []
        error = RuntimeError("connect failed")
        resource = FakeResource("r", events, connect_error=error)
        session = InstrumentSession(make_instruments(resources=[("r", resource)]))
        with self.assertRaises(RuntimeError) as caught:
            session.connect()
        self.assertIs(caught.exception, error)
        self.assertEqual(events, ["connect:r", "disconnect:r"])

    def test_failed_adapter_initialize_is_cleaned_and_resource_disconnected(self):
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

    def test_successful_context_does_not_apply_settings(self):
        events: list[str] = []
        resource = FakeResource("r", events)
        adapter = FakeInstrument("a", resource, events)
        session = InstrumentSession(
            make_instruments([("a", adapter)], [("r", resource)], {"a": {}})
        )
        with session as active:
            self.assertIs(active, session)
        self.assertEqual(
            events,
            ["connect:r", "initialize:a", "cleanup:a", "disconnect:r"],
        )


if __name__ == "__main__":
    unittest.main()
