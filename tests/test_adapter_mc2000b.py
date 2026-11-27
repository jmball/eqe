"""Hardware-free tests for the MC2000B chopper adapter."""

import sys
import unittest
from typing import cast
from unittest.mock import patch

from eqe.instruments.adapters.common import DriverResource
from eqe.instruments.adapters.mc2000b import MC2000BChopper, VirtualMC2000BResource
from eqe.instruments.config import Mode
from tests.support.mc2000b import (
    Blade,
    ReferenceInputMode,
    ReferenceOutputMode,
    mock_native_package,
)


class FakeMC2000B:
    """Record calls while applying the native driver's enum and range rules."""

    def __init__(self):
        """Initialize supported reference settings and neutral output state."""
        self.blade = Blade.MC1F10HP
        self.reference_input_mode = ReferenceInputMode.INTERNAL_OUTER
        self.reference_output_mode = ReferenceOutputMode.INNER
        self.frequency_writes = []
        self.enable_writes = []
        self._frequency = 40.0
        self._enable = False

    @property
    def frequency(self):
        """Return native internal frequency."""
        return self._frequency

    @frequency.setter
    def frequency(self, value):
        """Validate native whole-Hz settings and record writes."""
        if not float(value).is_integer():
            raise ValueError("frequency must be a whole number of hertz")
        limits = self.blade.frequency_range
        if limits is not None and not limits[0] <= value <= limits[1]:
            raise ValueError("frequency outside blade range")
        self._frequency = value
        self.frequency_writes.append(value)

    @property
    def reference_input_mode(self):
        """Return selected semantic input mode."""
        return self._reference_input_mode

    @reference_input_mode.setter
    def reference_input_mode(self, value):
        """Validate and record native input enum selection."""
        if not isinstance(value, ReferenceInputMode):
            raise TypeError("expected ReferenceInputMode")
        if value not in self.blade.reference_input_modes:
            raise ValueError("input mode unavailable for blade")
        self._reference_input_mode = value

    @property
    def reference_output_mode(self):
        """Return selected semantic output mode."""
        return self._reference_output_mode

    @reference_output_mode.setter
    def reference_output_mode(self, value):
        """Validate and record native output enum selection."""
        if not isinstance(value, ReferenceOutputMode):
            raise TypeError("expected ReferenceOutputMode")
        if value not in self.blade.reference_output_modes:
            raise ValueError("output mode unavailable for blade")
        self._reference_output_mode = value

    @property
    def blade(self):
        """Return the selected blade enum."""
        return self._blade

    @blade.setter
    def blade(self, value):
        """Validate and record a native blade selection."""
        if not isinstance(value, Blade):
            raise TypeError("expected Blade")
        self._blade = value

    @property
    def enable(self):
        """Return motor state."""
        return self._enable

    @enable.setter
    def enable(self, value):
        """Record motor state writes."""
        self._enable = value
        self.enable_writes.append(value)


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


class FakeVirtualMC2000B(FakeMC2000B):
    """Provide the standalone virtual driver's resource lifecycle surface."""

    def __init__(self):
        """Initialize the default preset without opening a connection."""
        super().__init__()
        self.connect_calls = []
        self.disconnect_calls = 0

    def connect(self, resource_name, **options):
        """Record resource connection without hardware access.

        Parameters
        ----------
        resource_name : str
            Simulated connection address.
        **options : object
            Connection arguments forwarded by the resource.
        """
        self.connect_calls.append((resource_name, options))

    def disconnect(self):
        """Record resource disconnection."""
        self.disconnect_calls += 1


class MC2000BChopperTests(unittest.TestCase):
    """Check native property mappings, guards, and cleanup semantics."""

    def setUp(self):
        """Create a connected fake and install its optional native enum package."""
        self.native_package = patch.dict(
            sys.modules, {"thorlabs_mc2000b": mock_native_package()}
        )
        self.native_package.__enter__()
        self.driver = FakeMC2000B()
        self.resource = FakeResource(self.driver)
        self.chopper = MC2000BChopper("chopper", self.resource)

    def tearDown(self):
        """Restore the process module table."""
        self.native_package.__exit__(None, None, None)

    def test_frequency_is_native_internal_hz(self):
        """Read and write frequency without an adapter-side unit conversion."""
        self.assertEqual(self.chopper.frequency, 40.0)
        self.chopper.frequency = 120.0
        self.assertEqual(self.driver.frequency, 120.0)
        self.assertEqual(self.driver.frequency_writes, [120.0])

    def test_frequency_limits_refresh_from_native_blade(self):
        """Publish the selected blade's native range in internal hertz."""
        self.driver.blade = Blade.MC2F47
        adapter = MC2000BChopper("other", self.resource)
        adapter.initialize()
        self.assertEqual(adapter.attributes["frequency"].minimum, 14)
        self.assertEqual(adapter.attributes["frequency"].maximum, 700)
        adapter.frequency = 14
        with self.assertRaisesRegex(ValueError, "Expected value <= 700"):
            adapter.frequency = 701

    def test_frequency_fractional_validation_is_native(self):
        """Pass fractional hertz through so the native driver rejects it."""
        with self.assertRaisesRegex(ValueError, "whole number"):
            self.chopper.frequency = 40.5
        self.assertEqual(self.driver.frequency_writes, [])

    def test_settings_use_strings_and_forward_native_enums(self):
        """Expose blade names and semantic mode values while assigning enums."""
        self.assertEqual(self.chopper.blade, "MC1F10HP")
        self.assertEqual(self.chopper.reference_input_mode, "internal_outer")
        self.assertEqual(self.chopper.reference_output_mode, "inner")
        self.chopper.blade = "MC2F47"
        self.assertIs(self.driver.blade, Blade.MC2F47)
        self.assertEqual(self.chopper.attributes["frequency"].minimum, 14)
        self.chopper.reference_input_mode = "internal"
        self.chopper.reference_output_mode = "actual"
        self.assertIs(self.driver.reference_input_mode, ReferenceInputMode.INTERNAL)
        self.assertIs(self.driver.reference_output_mode, ReferenceOutputMode.ACTUAL)

    def test_native_driver_validates_blade_mode_combinations(self):
        """Let native mode setters enforce current blade support."""
        self.chopper.blade = "MC2F47"
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.chopper.reference_input_mode = "internal_outer"
        self.assertEqual(self.chopper.reference_input_mode, "internal_outer")

    def test_unknown_string_settings_are_rejected(self):
        """Reject misspelled enum values before attempting native assignments."""
        with self.assertRaisesRegex(ValueError, "unknown value"):
            self.chopper.blade = "unknown"
        with self.assertRaisesRegex(ValueError, "unknown value"):
            self.chopper.reference_input_mode = "unknown"

    def test_enabled_maps_without_automatic_motor_enable(self):
        """Keep construction passive and map explicit enable operations."""
        self.assertEqual(self.driver.enable_writes, [])
        self.chopper.enabled = True
        self.assertTrue(self.chopper.enabled)
        self.assertEqual(self.driver.enable_writes, [True])

    def test_cleanup_preserves_motion_without_disconnect(self):
        """Cleanup leaves the motor running for alignment and retains ownership."""
        self.driver.enable = True
        self.chopper.cleanup()
        self.assertEqual(self.driver.enable_writes, [True])
        self.assertTrue(self.resource.connected)

    def test_disconnected_hardware_access_fails(self):
        """Reject reads and writes when the shared resource is disconnected."""
        self.resource._is_connected = False
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            _ = self.chopper.enabled
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            self.chopper.enabled = True

    def test_initialize_refreshes_settings_without_changing_them(self):
        """Initialization discovers metadata without writing instrument state."""
        self.chopper.initialize()
        self.assertEqual(self.driver.frequency_writes, [])
        self.assertEqual(self.driver.enable_writes, [])
        choices = self.chopper.attributes["reference_input_mode"].choices
        self.assertIn("external", choices or ())
        self.assertEqual(self.chopper.mode, Mode.HARDWARE)

    def test_virtual_resource_constructs_lazily_and_guards_disconnected_driver(self):
        """Construct the virtual driver only on demand and preserve resource guards."""
        package = mock_native_package()
        package.VirtualMC2000B = FakeVirtualMC2000B
        with patch.dict(sys.modules, {"thorlabs_mc2000b": package}):
            resource = VirtualMC2000BResource("virtual", connect_options={"unused": 1})
            self.assertFalse(resource.connected)
            with self.assertRaisesRegex(RuntimeError, "disconnected"):
                _ = resource.driver
            driver = cast(FakeVirtualMC2000B, resource.native_driver)
            self.assertIsInstance(driver, FakeVirtualMC2000B)
            self.assertEqual(driver.connect_calls, [])
            self.assertEqual(resource.driver_id, "virtual_thorlabs_mc2000b")


if __name__ == "__main__":
    unittest.main()
