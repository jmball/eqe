"""Hardware-free tests for Snaith mux resources and routing."""

import unittest
from unittest.mock import patch

from eqe.instruments.adapters.snaith_mux import (
    SnaithMuxMultiplexor,
    SnaithMuxResource,
    VirtualSnaithMuxResource,
)
from eqe.instruments.config import Mode
from tests.support.snaith_mux import FakeSnaithMux


class SnaithMuxTests(unittest.TestCase):
    """Check disconnected resource lifecycle and explicit route commands."""

    def setUp(self):
        """Inject a repo-owned fake in place of the optional native SDK."""
        self.native = FakeSnaithMux()
        self.factory = patch.object(
            SnaithMuxResource, "_create_driver", return_value=self.native
        )
        self.factory.start()
        self.addCleanup(self.factory.stop)
        self.resource = SnaithMuxResource("mux.example", port=4321, timeout=2.5)

    def test_resource_construction_has_no_io_and_connect_delegates_options(self):
        """Construct without I/O and forward configured connection fields."""
        self.assertEqual(self.native.calls, [])
        self.assertFalse(self.resource.connected)
        self.resource.connect()
        self.assertEqual(self.native.calls, [("connect", "mux.example", 4321, 2.5)])
        self.assertTrue(self.resource.connected)
        self.resource.disconnect()
        self.assertEqual(self.native.calls[-1], ("close",))
        self.assertFalse(self.resource.connected)

    def test_reset_is_explicitly_unsupported(self):
        """Reject reset because closing the native transport is not completion."""
        with self.assertRaises(NotImplementedError):
            self.resource.reset()

    def test_virtual_resource_is_passive_and_has_factory_identity(self):
        """Expose virtual resource metadata without connecting hardware."""
        with patch.object(
            VirtualSnaithMuxResource,
            "_create_driver",
            return_value=FakeSnaithMux(),
        ):
            virtual = VirtualSnaithMuxResource("virtual", slots=("A", "B"))
        self.assertEqual(virtual.driver_id, "virtual_snaith_mux")
        self.assertFalse(virtual.connected)

    def test_routes_validate_before_hardware_commands(self):
        """Reject invalid route definitions during construction."""
        for routes in (
            {},
            {"": {"slot": "A", "pixel": 1}},
            {"red": {"slot": "a", "pixel": 1}},
            {"red": {"slot": "A", "pixel": 0}},
            {
                "red": {"slot": "A", "pixel": 1},
                "blue": {"slot": "A", "pixel": 1},
            },
        ):
            with (
                self.subTest(routes=routes),
                patch(
                    "eqe.instruments.adapters.snaith_mux._pixel_masks",
                    return_value={1: 259, 2: 515},
                ),
                self.assertRaises((TypeError, ValueError)),
            ):
                SnaithMuxMultiplexor(
                    "mux", self.resource, routes=routes, mode=Mode.HARDWARE
                )
        self.assertEqual(self.native.calls, [])

    def test_selection_deselects_before_selecting_and_getter_maps_native_state(self):
        """Issue all-off first and derive the selected logical name from native state."""
        with patch(
            "eqe.instruments.adapters.snaith_mux._pixel_masks",
            return_value={1: 259, 2: 515},
        ):
            mux = SnaithMuxMultiplexor(
                "mux",
                self.resource,
                routes={"red": {"slot": "A", "pixel": 1}},
            )
        self.resource.connect()
        mux.initialize()
        mux.selection = "red"
        self.assertEqual(
            self.native.calls[-2:],
            [("deselect_all",), ("select_pixel", "A", 1)],
        )
        self.assertEqual(mux.selection, "red")
        self.assertEqual(mux.attributes["selection"].choices, ("red",))

    def test_unknown_selection_fails_before_write_and_all_off_has_no_logical_name(self):
        """Reject unconfigured values and report native all-off without a cache."""
        with patch(
            "eqe.instruments.adapters.snaith_mux._pixel_masks",
            return_value={1: 259},
        ):
            mux = SnaithMuxMultiplexor(
                "mux", self.resource, routes={"red": {"slot": "A", "pixel": 1}}
            )
        self.resource.connect()
        before = list(self.native.calls)
        with self.assertRaises((ValueError, KeyError)):
            mux.selection = "blue"
        self.assertEqual(self.native.calls, before)
        with self.assertRaises(RuntimeError):
            _ = mux.selection

    def test_native_selection_failure_invalidates_connection_and_getter_state(self):
        """Do not report a successful route after a driver command failure."""
        with patch(
            "eqe.instruments.adapters.snaith_mux._pixel_masks",
            return_value={1: 259},
        ):
            mux = SnaithMuxMultiplexor(
                "mux", self.resource, routes={"red": {"slot": "A", "pixel": 1}}
            )
        self.resource.connect()
        self.native.fail_select = True
        with self.assertRaises(OSError):
            mux.selection = "red"
        self.assertFalse(self.resource.connected)
        self.assertEqual(
            self.native.calls[-2:],
            [("deselect_all",), ("select_pixel", "A", 1)],
        )
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            _ = mux.selection

    def test_cleanup_deselects_when_connected_and_is_safe_when_disconnected(self):
        """Deselect the borrowed controller without closing it."""
        with patch(
            "eqe.instruments.adapters.snaith_mux._pixel_masks",
            return_value={1: 259},
        ):
            mux = SnaithMuxMultiplexor(
                "mux", self.resource, routes={"red": {"slot": "A", "pixel": 1}}
            )
        mux.cleanup()
        self.resource.connect()
        mux.cleanup()
        self.assertEqual(self.native.calls[-1], ("deselect_all",))
        self.assertTrue(self.resource.connected)


if __name__ == "__main__":
    unittest.main()
