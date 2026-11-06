"""Hardware-free tests for explicit resource and role dispatch."""

import unittest

from eqe.instruments.adapters.common import DriverResource
from eqe.instruments.adapters.dp800 import DP800Resource, VirtualDP800Resource
from eqe.instruments.adapters.keithley2400 import Keithley2400Resource
from eqe.instruments.adapters.mc2000b import MC2000BResource
from eqe.instruments.adapters.sp2150 import SP2150Resource, VirtualSP2150Resource
from eqe.instruments.adapters.sr830 import SR830Resource, VirtualSR830Resource
from eqe.instruments.config import InstrumentConfig, Mode, ResourceConfig
from eqe.instruments.factories import (
    create_led_driver,
    create_lock_in_amplifier,
    create_resource,
)
from eqe.instruments.roles import LockInAmplifier


def instrument(driver, mode=Mode.HARDWARE, properties=None, resource="resource"):
    """Create a compact instrument configuration for dispatch cases."""
    return InstrumentConfig(driver, mode, properties or {}, {}, resource)


def resource_config(driver):
    """Create an addressable resource configuration without connecting it."""
    return ResourceConfig(driver, {"resource_name": "fake-address"})


class FactoryDispatchTests(unittest.TestCase):
    """Check supported names, modes, limits, and resource compatibility."""

    def test_resource_names_dispatch_to_disconnected_concrete_resources(self):
        """Known hardware and virtual IDs create their specific resource classes."""
        cases = (
            ("srs_sr830", SR830Resource),
            ("virtual_sr830", VirtualSR830Resource),
            ("acton_sp2150", SP2150Resource),
            ("virtual_sp2150", VirtualSP2150Resource),
            ("rigol_dp800", DP800Resource),
            ("virtual_dp800", VirtualDP800Resource),
            ("thorlabs_mc2000b", MC2000BResource),
            ("keithley_2400", Keithley2400Resource),
        )
        for driver, expected_type in cases:
            with self.subTest(driver=driver):
                resource = create_resource("test", resource_config(driver))
                self.assertIs(type(resource), expected_type)
                assert isinstance(resource, DriverResource)
                self.assertFalse(resource.connected)

    def test_unknown_names_modes_and_resource_properties_are_rejected(self):
        """Dispatch rejects unsupported names, modes, and malformed connection data."""
        with self.assertRaisesRegex(ValueError, "unknown resource driver"):
            create_resource("test", resource_config("missing"))
        with self.assertRaisesRegex(ValueError, "requires mode 'virtual'"):
            create_lock_in_amplifier(
                "lock", instrument("virtual_sr830"), VirtualSR830Resource("v")
            )
        with self.assertRaisesRegex(ValueError, "unknown LockInAmplifier driver"):
            create_lock_in_amplifier("lock", instrument("missing"))
        with self.assertRaisesRegex(ValueError, "resource_name"):
            create_resource("test", ResourceConfig("srs_sr830", {}))

    def test_hardware_and_virtual_adapters_reject_the_other_resource_kind(self):
        """Adapters cannot combine virtual mode with hardware resources or vice versa."""
        hardware = SR830Resource("hardware")
        virtual = VirtualSR830Resource("virtual")
        with self.assertRaisesRegex(TypeError, "expected resource SR830Resource"):
            create_lock_in_amplifier("lock", instrument("srs_sr830"), virtual)
        with self.assertRaisesRegex(
            TypeError, "expected resource VirtualSR830Resource"
        ):
            create_lock_in_amplifier(
                "lock", instrument("virtual_sr830", Mode.VIRTUAL), hardware
            )

    def test_installation_limits_are_validated_and_defaults_are_not_applied(self):
        """Lock-in installation limits validate at construction; defaults stay inputs."""
        resource = SR830Resource("lock")
        adapter = create_lock_in_amplifier(
            "lock",
            instrument(
                "srs_sr830", properties={"max_record_samples": 100}, resource="lock"
            ),
            resource,
        )
        self.assertIsInstance(adapter, LockInAmplifier)
        self.assertEqual(adapter.max_record_samples, 100)
        self.assertFalse(resource.connected)
        with self.assertRaises((TypeError, ValueError)):
            create_lock_in_amplifier(
                "lock",
                instrument("srs_sr830", properties={"max_record_samples": -1}),
                resource,
            )
        with self.assertRaises(TypeError):
            create_led_driver(
                "led",
                instrument("rigol_dp800", properties={"channel": "1"}),
                DP800Resource("psu"),
            )


if __name__ == "__main__":
    unittest.main()
