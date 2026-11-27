"""Configuration dispatch and session ownership for physical Snaith mux selection."""

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from eqe.instruments import InstrumentSession, Mode, Resource, build_instruments
from eqe.instruments.adapters import snaith_mux
from eqe.instruments.config import ResourceConfig, load_config
from eqe.instruments.factories import create_device_selector
from tests.support.snaith_mux import FakeSnaithMux


class MuxAssemblyTests(unittest.TestCase):
    """Check the TCP controller through the same factory/session path as other roles."""

    def setUp(self):
        """Load the documented installation and replace native I/O with owned fakes."""
        self.config = load_config(
            Path(__file__).parents[1] / "examples/device_selector.toml"
        )
        self.native = FakeSnaithMux(slots=("A", "B"))
        patches = (
            patch.object(
                snaith_mux, "_pixel_masks", return_value={0: 0, 1: 259, 2: 515}
            ),
            patch.object(
                snaith_mux.SnaithMuxResource, "_create_driver", return_value=self.native
            ),
            patch.object(
                snaith_mux.VirtualSnaithMuxResource,
                "_create_driver",
                return_value=self.native,
            ),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_template_builds_mux_without_connections(self):
        """The role factory constructs the TCP resource from host-based properties."""
        setup = build_instruments(self.config)
        mux = setup.device_selector
        assert isinstance(mux, snaith_mux.SnaithMuxDeviceSelector)
        self.assertIsInstance(mux, snaith_mux.SnaithMuxDeviceSelector)
        self.assertIs(mux.resource, setup.resources["device_selector"])
        self.assertFalse(mux.resource.connected)
        self.assertEqual(self.native.calls, [])
        self.assertIs(mux.attributes["selection"].dtype, tuple)

    def test_session_selects_physical_pixels_then_cleans_up(self):
        """DUT selection is explicit; shutdown acknowledges all-off before closure."""
        setup = build_instruments(self.config)
        mux = setup.device_selector
        assert isinstance(mux, snaith_mux.SnaithMuxDeviceSelector)
        with InstrumentSession(setup):
            self.assertEqual(
                self.native.calls, [("connect", "placeholder.example", 23, 5.0)]
            )
            mux.selection = ("A", 1)
            self.assertEqual(mux.selection, ("A", 1))
            mux.selection = ("B", 2)
            self.assertEqual(mux.selection, ("B", 2))
            self.assertEqual(mux.validate_selection(("A", 1)), ("A", 1))
        self.assertEqual(self.native.calls[-2:], [("deselect_all",), ("close",)])
        self.assertFalse(mux.resource.connected)

    def test_logical_selection_rejects_invalid_samples_and_devices(self):
        """Validate uppercase sample letters and positive one-based devices."""
        setup = build_instruments(self.config)
        mux = setup.device_selector
        assert isinstance(mux, snaith_mux.SnaithMuxDeviceSelector)
        for selection in (("a", 1), ("AA", 1), (1, 1), ("A", 0), ("A", True)):
            with (
                self.subTest(selection=selection),
                self.assertRaises((TypeError, ValueError)),
            ):
                mux.validate_selection(selection)

    def test_virtual_implementation_uses_the_same_role_factory(self):
        """Selecting the virtual identifier creates its resource without fallback."""
        item = replace(
            self.config.instruments["device_selector"],
            driver="virtual_snaith_mux",
            mode=Mode.VIRTUAL,
        )
        controller = ResourceConfig(
            "virtual_snaith_mux", {"host": "virtual", "slots": ["A", "B"]}
        )
        config = replace(
            self.config,
            instruments={"device_selector": item},
            resources={"device_selector": controller},
        )
        setup = build_instruments(config)
        assert setup.device_selector is not None
        self.assertIs(
            type(setup.resources["device_selector"]),
            snaith_mux.VirtualSnaithMuxResource,
        )
        self.assertTrue(setup.contains_simulation)
        with InstrumentSession(setup):
            setup.device_selector.selection = ("A", 1)
            self.assertEqual(setup.device_selector.selection, ("A", 1))

    def test_hardware_dispatch_rejects_a_cached_virtual_resource(self):
        """Resource subclasses with a different physical identifier cannot be borrowed."""
        cache: dict[str, Resource] = {
            "device_selector": snaith_mux.VirtualSnaithMuxResource("virtual")
        }
        with self.assertRaisesRegex(TypeError, "expected resource SnaithMuxResource"):
            create_device_selector(
                "mux",
                self.config.instruments["device_selector"],
                self.config.resources["device_selector"],
                resources=cache,
            )
