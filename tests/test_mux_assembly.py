"""Configuration dispatch and session ownership for named Snaith DUT routes."""

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from eqe.instruments import InstrumentSession, Mode, Resource, build_instruments
from eqe.instruments.adapters import snaith_mux
from eqe.instruments.config import ResourceConfig, load_config
from eqe.instruments.factories import create_multiplexor
from tests.support.snaith_mux import FakeSnaithMux


class MuxAssemblyTests(unittest.TestCase):
    """Check the TCP controller through the same factory/session path as other roles."""

    def setUp(self):
        """Load the documented installation and replace native I/O with owned fakes."""
        self.config = load_config(
            Path(__file__).parents[1] / "examples/multiplexor.toml"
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

    def test_template_builds_named_mux_without_connections(self):
        """The role factory constructs the TCP resource from host-based properties."""
        setup = build_instruments(self.config)
        mux = setup.multiplexor
        assert isinstance(mux, snaith_mux.SnaithMuxMultiplexor)
        self.assertIsInstance(mux, snaith_mux.SnaithMuxMultiplexor)
        self.assertIs(mux.resource, setup.resources["multiplexor"])
        self.assertFalse(mux.resource.connected)
        self.assertEqual(self.native.calls, [])
        self.assertEqual(mux.attributes["selection"].choices, ("dut_a", "dut_b"))

    def test_session_routes_then_cleans_up_before_disconnecting(self):
        """DUT selection is explicit; shutdown acknowledges all-off before closure."""
        setup = build_instruments(self.config)
        mux = setup.multiplexor
        assert isinstance(mux, snaith_mux.SnaithMuxMultiplexor)
        with InstrumentSession(setup):
            self.assertEqual(
                self.native.calls, [("connect", "placeholder.example", 23, 5.0)]
            )
            mux.selection = "dut_a"
            self.assertEqual(mux.selection, "dut_a")
            mux.selection = "dut_b"
            self.assertEqual(mux.selection, "dut_b")
        self.assertEqual(self.native.calls[-2:], [("deselect_all",), ("close",)])
        self.assertFalse(mux.resource.connected)

    def test_virtual_implementation_uses_the_same_role_factory(self):
        """Selecting the virtual identifier creates its resource without fallback."""
        item = replace(
            self.config.instruments["multiplexor"],
            driver="virtual_snaith_mux",
            mode=Mode.VIRTUAL,
        )
        controller = ResourceConfig(
            "virtual_snaith_mux", {"host": "virtual", "slots": ["A", "B"]}
        )
        config = replace(
            self.config,
            instruments={"multiplexor": item},
            resources={"multiplexor": controller},
        )
        setup = build_instruments(config)
        assert setup.multiplexor is not None
        self.assertIs(
            type(setup.resources["multiplexor"]), snaith_mux.VirtualSnaithMuxResource
        )
        self.assertTrue(setup.contains_simulation)
        with InstrumentSession(setup):
            setup.multiplexor.selection = "dut_b"
            self.assertEqual(setup.multiplexor.selection, "dut_b")

    def test_hardware_dispatch_rejects_a_cached_virtual_resource(self):
        """Resource subclasses with a different physical identifier cannot be borrowed."""
        cache: dict[str, Resource] = {
            "multiplexor": snaith_mux.VirtualSnaithMuxResource("virtual")
        }
        with self.assertRaisesRegex(TypeError, "expected resource SnaithMuxResource"):
            create_multiplexor(
                "mux",
                self.config.instruments["multiplexor"],
                self.config.resources["multiplexor"],
                resources=cache,
            )
