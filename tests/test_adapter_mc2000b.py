"""Hardware-free tests for the MC2000B chopper adapter."""

import sys
import unittest
from enum import Enum, IntEnum
from types import SimpleNamespace
from unittest.mock import patch

from eqe.instruments.adapters.common import DriverResource
from eqe.instruments.adapters.mc2000b import MC2000BChopper
from eqe.instruments.config import Mode


class Blade(IntEnum):
    """Mock public blade enum with blade-dependent semantic choices."""

    MC1F10HP = 6
    MC2F47 = 11

    @property
    def reference_input_modes(self):
        """Return supported semantic inputs for this blade."""
        return (
            (ReferenceInputMode.INTERNAL_OUTER, ReferenceInputMode.INTERNAL_INNER)
            if self is Blade.MC1F10HP
            else (ReferenceInputMode.INTERNAL,)
        )

    @property
    def reference_output_modes(self):
        """Return supported semantic outputs for this blade."""
        return (
            (ReferenceOutputMode.INNER,)
            if self is Blade.MC1F10HP
            else (ReferenceOutputMode.ACTUAL,)
        )


class ReferenceInputMode(str, Enum):
    """Mock semantic input choices."""

    INTERNAL = "internal"
    INTERNAL_OUTER = "internal_outer"
    INTERNAL_INNER = "internal_inner"
    EXTERNAL = "external"


class ReferenceOutputMode(str, Enum):
    """Mock semantic output choices."""

    INNER = "inner"
    ACTUAL = "actual"


class FakeMC2000B:
    """Record adapter-level calls without VISA or a physical device."""

    def __init__(self):
        """Initialize supported reference mode and neutral output state."""
        self.blade = Blade.MC1F10HP
        self.reference_input_mode = ReferenceInputMode.INTERNAL_OUTER
        self.reference_output_mode = ReferenceOutputMode.INNER
        self.frequency_writes = []
        self.enable_writes = []
        self.frequency = 40.0
        self.enable = False
        self.frequency_writes.clear()
        self.enable_writes.clear()

    @property
    def frequency(self):
        """Return native internal frequency."""
        return self._frequency

    @frequency.setter
    def frequency(self, value):
        """Record native frequency writes."""
        self._frequency = value
        self.frequency_writes.append(value)

    @property
    def enable(self):
        """Return motor state."""
        return self._enable

    @enable.setter
    def enable(self, value):
        """Record motor state writes."""
        self._enable = value
        self.enable_writes.append(value)


def mock_native_package():
    """Create the minimal public enum export surface used by the adapter."""
    return SimpleNamespace(
        Blade=Blade,
        ReferenceInputMode=ReferenceInputMode,
        ReferenceOutputMode=ReferenceOutputMode,
    )


class FakeResource(DriverResource):
    """Provide the DriverResource connection and driver surface."""

    def __init__(self, driver):
        """Store a fake driver as connected."""
        self._fake_driver = driver
        self._is_connected = True

    @property
    def driver(self):
        """Return the fake driver."""
        return self._fake_driver

    @property
    def connected(self):
        """Return whether fake resource access is enabled."""
        return self._is_connected


class MC2000BChopperTests(unittest.TestCase):
    """Check read/write mappings, guards, and cleanup semantics."""

    def setUp(self):
        """Create a fake driver and adapter with a 2:1 optical ratio."""
        self.native_package = patch.dict(
            sys.modules, {"thorlabs_mc2000b": mock_native_package()}
        )
        self.native_package.__enter__()
        self.driver = FakeMC2000B()
        self.resource = FakeResource(self.driver)
        self.chopper = MC2000BChopper(
            "chopper", self.resource, optical_frequency_ratio=2.0
        )

    def tearDown(self):
        """Restore the process module table."""
        self.native_package.__exit__(None, None, None)

    def test_frequency_maps_optical_and_native_values(self):
        """Map driver reference Hz through the explicit installation ratio."""
        self.assertEqual(self.chopper.frequency, 80.0)
        self.chopper.frequency = 120.0
        self.assertEqual(self.driver.frequency, 60.0)
        self.assertEqual(self.driver.frequency_writes, [60.0])

    def test_frequency_rejects_unsupported_reference_configuration(self):
        """Reject unknown blade or mode instead of changing native settings."""
        self.driver.reference_output_mode = ReferenceOutputMode.ACTUAL
        with self.assertRaisesRegex(RuntimeError, "expected blade/reference/output"):
            _ = self.chopper.frequency
        self.assertEqual(self.driver.frequency_writes, [])

    def test_enabled_maps_without_automatic_motor_enable(self):
        """Keep construction passive and map explicit enable operations."""
        self.assertEqual(self.driver.enable_writes, [])
        self.chopper.enabled = True
        self.assertTrue(self.chopper.enabled)
        self.assertEqual(self.driver.enable_writes, [True])

    def test_cleanup_disables_without_disconnect(self):
        """Cleanup stops a connected motor and leaves resource ownership intact."""
        self.driver.enable = True
        self.chopper.cleanup()
        self.assertEqual(self.driver.enable_writes, [True, False])
        self.assertTrue(self.resource.connected)

    def test_disconnected_hardware_access_fails(self):
        """Reject reads and writes when the shared resource is disconnected."""
        self.resource._is_connected = False
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            _ = self.chopper.enabled
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            self.chopper.enabled = True

    def test_frequency_ratio_must_be_positive(self):
        """Reject ratios that cannot represent a finite optical mapping."""
        for ratio in (0, -1, float("inf"), float("nan")):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                MC2000BChopper("chopper", self.resource, optical_frequency_ratio=ratio)

    def test_expected_settings_allow_other_blade_and_internal_reference(self):
        """Allow installation-selected internal reference configurations."""
        self.driver.blade = Blade.MC2F47
        self.driver.reference_input_mode = ReferenceInputMode.INTERNAL
        self.driver.reference_output_mode = ReferenceOutputMode.ACTUAL
        adapter = MC2000BChopper(
            "chopper",
            self.resource,
            optical_frequency_ratio=0.5,
            expected_blade="MC2F47",
            expected_reference="internal",
            expected_reference_output="actual",
        )
        adapter.initialize()
        self.assertEqual(adapter.frequency, 20.0)

    def test_expected_settings_validate_names_and_blade_choices(self):
        """Validate semantic names using the selected blade's native choices."""
        with self.assertRaises(ValueError):
            MC2000BChopper(
                "chopper",
                self.resource,
                optical_frequency_ratio=1.0,
                expected_blade="UNKNOWN",
            )
        with self.assertRaises(ValueError):
            MC2000BChopper(
                "chopper",
                self.resource,
                optical_frequency_ratio=1.0,
                expected_reference="external",
            )
        with self.assertRaises(ValueError):
            MC2000BChopper(
                "chopper",
                self.resource,
                optical_frequency_ratio=1.0,
                expected_reference_output="unknown",
            )
        with self.assertRaisesRegex(ValueError, "not available for blade"):
            MC2000BChopper(
                "chopper",
                self.resource,
                optical_frequency_ratio=1.0,
                expected_blade="MC2F47",
                expected_reference="internal_outer",
                expected_reference_output="actual",
            )

    def test_initialize_only_verifies_configuration(self):
        """Initialization neither selects modes nor enables the motor."""
        self.chopper.initialize()
        self.assertEqual(self.driver.frequency_writes, [])
        self.assertEqual(self.driver.enable_writes, [])
        self.assertEqual(self.chopper.mode, Mode.HARDWARE)


if __name__ == "__main__":
    unittest.main()
