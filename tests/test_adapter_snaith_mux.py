"""Hardware-free tests for Snaith mux resources and physical selection."""

import unittest
from typing import cast
from unittest.mock import patch

from eqe.instruments.adapters.snaith_mux import (
    SnaithMuxDeviceSelector,
    SnaithMuxResource,
    VirtualSnaithMuxResource,
)
from tests.support.snaith_mux import FakeSnaithMux


class SnaithMuxTests(unittest.TestCase):
    """Check disconnected resource lifecycle and explicit relay commands."""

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

    def test_selection_is_validated_against_native_choices_before_io(self):
        """Reject malformed and unsupported physical selections without commands."""
        with patch(
            "eqe.instruments.adapters.snaith_mux._pixel_masks",
            return_value={1: 259, 2: 515},
        ):
            mux = SnaithMuxDeviceSelector(
                "mux", self.resource, mapping={"A": {1: ("A", 1), 2: ("A", 2)}}
            )
            for invalid in (("a", 1), ("AA", 1), ("A", 0), ("A", True), ("A", 3)):
                with (
                    self.subTest(selection=invalid),
                    self.assertRaises((TypeError, ValueError)),
                ):
                    mux.selection = invalid
            with self.assertRaises(TypeError):
                mux.validate_selection("0:0")
        self.assertEqual(self.native.calls, [])

    def test_selection_deselects_first_and_getter_derives_physical_state(self):
        """Issue all-off first and derive slot and pixel from native state."""
        with patch(
            "eqe.instruments.adapters.snaith_mux._pixel_masks",
            return_value={1: 259, 2: 515},
        ):
            mux = SnaithMuxDeviceSelector(
                "mux", self.resource, mapping={"B": {1: ("C", 1)}}
            )
            self.resource.connect()
            mux.initialize()
            mux.selection = ("B", 1)
            self.assertEqual(mux.selection, ("B", 1))
        self.assertEqual(
            self.native.calls[-2:],
            [("deselect_all",), ("select_pixel", "C", 1)],
        )

    def test_all_off_and_unknown_native_selection_raise(self):
        """Do not expose a cached selection when native state is all-off or unknown."""
        with patch(
            "eqe.instruments.adapters.snaith_mux._pixel_masks",
            return_value={1: 259},
        ):
            mux = SnaithMuxDeviceSelector(
                "mux", self.resource, mapping={"A": {1: ("A", 1)}}
            )
            self.resource.connect()
            with self.assertRaises(RuntimeError):
                _ = mux.selection
            self.native.commanded_selection = ("A", 999)
            with self.assertRaises(RuntimeError):
                _ = mux.selection

    def test_native_selection_failure_invalidates_connection_and_getter_state(self):
        """Do not report a successful selection after a native command failure."""
        with patch(
            "eqe.instruments.adapters.snaith_mux._pixel_masks",
            return_value={1: 259},
        ):
            mux = SnaithMuxDeviceSelector(
                "mux", self.resource, mapping={"A": {1: ("A", 1)}}
            )
            self.resource.connect()
            self.native.fail_select = True
            with self.assertRaises(OSError):
                mux.selection = ("A", 1)
        self.assertFalse(self.resource.connected)
        self.assertEqual(
            self.native.calls[-2:],
            [("deselect_all",), ("select_pixel", "A", 1)],
        )
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            _ = mux.selection

    def test_cleanup_deselects_when_connected_and_is_safe_when_disconnected(self):
        """Deselect the borrowed controller without closing it."""
        mux = SnaithMuxDeviceSelector(
            "mux", self.resource, mapping={"A": {1: ("A", 1)}}
        )
        mux.cleanup()
        self.resource.connect()
        mux.cleanup()
        self.assertEqual(self.native.calls[-1], ("deselect_all",))
        self.assertTrue(self.resource.connected)

    def test_mapping_accepts_toml_keys_and_is_copied(self):
        """Normalize TOML keys and keep route configuration immutable."""
        mapping: dict[object, object] = {
            "A": {"1": ["A", 1], "2": ["A", 2]},
            "B": {"1": ["C", 3]},
        }
        mux = SnaithMuxDeviceSelector("mux", self.resource, mapping=mapping)
        sample_mapping = cast(dict[str, object], mapping["A"])
        cast(list[object], sample_mapping["1"])[1] = 2
        with self.assertRaises(TypeError):
            cast(dict[int, tuple[str, int]], mux._mapping["A"])[1] = ("A", 2)
        self.assertEqual(mux._mapping["A"][1], ("A", 1))
        self.assertEqual(mux.validate_selection(("B", 1)), ("B", 1))

    def test_mapping_rejects_duplicate_targets_and_conflicting_keys(self):
        """Reject ambiguous logical indexes and duplicate physical destinations."""
        with self.assertRaises(ValueError):
            SnaithMuxDeviceSelector("mux", self.resource, mapping={"a": {1: ("A", 1)}})
        with self.assertRaises(ValueError):
            SnaithMuxDeviceSelector(
                "mux", self.resource, mapping={"A": {1: ("A", 1), 2: ("A", 1)}}
            )


if __name__ == "__main__":
    unittest.main()
