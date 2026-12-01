"""Hardware-free tests for the Keithley 2400 shunt converter adapter."""

import unittest
from typing import cast
from unittest.mock import patch

from eqe.instruments.adapters.common import DriverResource
from eqe.instruments.adapters.keithley2400 import (
    Keithley2400Converter,
    VirtualKeithley2400Resource,
)
from eqe.instruments.config import Mode
from tests.support.assertions import assert_resource_readonly


class FakeKeithley2400:
    """Record source configuration and output changes used by the adapter."""

    def __init__(self):
        """Create neutral source state and an empty write history."""
        self.calls = []
        self._output_enabled = False
        self._output_off_mode = "NORM"
        self._source_function = "CURR"
        self._source_voltage_mode = "SWE"
        self._source_voltage_level = 0.0
        self._current_compliance = 0.0
        self._remote_sense = False
        self._sense_current_range = 0.1
        self._sense_current_auto_range = True
        self.auto_range_sticks = False
        self.range_write_error = None

    @property
    def output_enabled(self):
        """Return whether the source output is active."""
        return self._output_enabled

    @output_enabled.setter
    def output_enabled(self, value):
        """Record explicit source output changes."""
        self.calls.append(("output_enabled", value))
        self._output_enabled = value

    @property
    def output_off_mode(self):
        """Return the configured output-off behavior."""
        return self._output_off_mode

    @output_off_mode.setter
    def output_off_mode(self, value):
        """Record output-off behavior changes."""
        self.calls.append(("output_off_mode", value))
        self._output_off_mode = value

    @property
    def source_function(self):
        """Return the configured source function."""
        return self._source_function

    @source_function.setter
    def source_function(self, value):
        """Record source function changes."""
        self.calls.append(("source_function", value))
        self._source_function = value

    @property
    def source_voltage_mode(self):
        """Return the voltage source mode."""
        return self._source_voltage_mode

    @source_voltage_mode.setter
    def source_voltage_mode(self, value):
        """Record voltage source mode changes."""
        self.calls.append(("source_voltage_mode", value))
        self._source_voltage_mode = value

    @property
    def source_voltage_level(self):
        """Return the programmed voltage bias."""
        return self._source_voltage_level

    @source_voltage_level.setter
    def source_voltage_level(self, value):
        """Record programmed voltage bias independently of output state."""
        self.calls.append(("source_voltage_level", value))
        self._source_voltage_level = value

    @property
    def current_compliance(self):
        """Return the configured current compliance."""
        return self._current_compliance

    @current_compliance.setter
    def current_compliance(self, value):
        """Record current compliance changes."""
        self.calls.append(("current_compliance", value))
        self._current_compliance = value

    @property
    def remote_sense(self):
        """Return whether remote voltage sensing is selected."""
        return self._remote_sense

    @remote_sense.setter
    def remote_sense(self, value):
        """Record remote sensing changes."""
        self.calls.append(("remote_sense", value))
        self._remote_sense = value

    @property
    def sense_current_range(self):
        """Return the native current measurement range."""
        return self._sense_current_range

    @sense_current_range.setter
    def sense_current_range(self, value):
        """Record a range request and model native range quantization."""
        self.calls.append(("sense_current_range", value))
        if self.range_write_error is not None:
            raise self.range_write_error
        self._sense_current_range = max(value, 0.01)

    @property
    def sense_current_auto_range(self):
        """Return current autorange state."""
        return self._sense_current_auto_range

    @sense_current_auto_range.setter
    def sense_current_auto_range(self, value):
        """Record autorange changes, optionally modeling a stuck setting."""
        self.calls.append(("sense_current_auto_range", value))
        if not self.auto_range_sticks:
            self._sense_current_auto_range = value

    def wait_complete(self):
        """Record the driver's operation completion barrier."""
        self.calls.append(("wait_complete",))
        return True

    def check_errors(self):
        """Record the post-barrier native error check."""
        self.calls.append(("check_errors",))


class FakeDriverResource:
    """Expose a guarded native driver through the shared-resource contract."""

    def __init__(self, driver):
        """Store the fake driver and begin disconnected."""
        self._driver = driver
        self.connected = False

    @property
    def driver(self):
        """Return the driver only while connected."""
        if not self.connected:
            raise RuntimeError("Resource is not connected")
        return self._driver


class Keithley2400ConverterTests(unittest.TestCase):
    """Check passive shunt gain and independent bias lifecycle behavior."""

    def setUp(self):
        """Create an unconnected source and its fixed 100 ohm shunt adapter."""
        self.driver = FakeKeithley2400()
        self.resource = FakeDriverResource(self.driver)
        self.adapter = Keithley2400Converter(
            "converter",
            cast(DriverResource, self.resource),
            shunt_resistance=100.0,
        )
        assert_resource_readonly(self, self.adapter, self.resource)

    def connect_fake(self):
        """Allow guarded adapter operations to use the fake driver."""
        self.resource.connected = True

    def test_construction_and_fixed_gain_are_io_free_read_only(self):
        """The shunt gain is installation data and cannot be assigned."""
        self.assertEqual(self.adapter.mode, Mode.HARDWARE)
        self.assertEqual(self.adapter.gain, 100.0)
        self.assertEqual(self.driver.calls, [])
        with self.assertRaisesRegex(AttributeError, "read-only"):
            self.adapter.gain = 200.0
        self.assertEqual(self.driver.calls, [])

    def test_initialization_configures_source_without_compliance_write(self):
        """Initialize source mode and high impedance without changing limits."""
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            self.adapter.initialize()
        self.assertEqual(self.driver.calls, [])

        self.connect_fake()
        self.adapter.initialize()
        self.assertEqual(
            self.driver.calls,
            [
                ("output_off_mode", "HIMP"),
                ("source_function", "VOLT"),
                ("source_voltage_mode", "FIX"),
                ("wait_complete",),
                ("check_errors",),
            ],
        )
        self.assertFalse(self.driver.output_enabled)

    def test_initialize_refuses_to_reconfigure_an_enabled_output(self):
        """Initialization requires an already disabled native source."""
        self.connect_fake()
        self.driver._output_enabled = True
        with self.assertRaisesRegex(RuntimeError, "Disable Keithley output"):
            self.adapter.initialize()
        self.assertEqual(self.driver.calls, [])

    def test_bias_is_programmed_separately_from_enable(self):
        """Bias writes wait for completion but never enable the output."""
        self.connect_fake()
        self.adapter.initialize()
        self.driver.calls.clear()

        self.adapter.bias = 1.25
        self.assertEqual(self.adapter.bias, 1.25)
        self.assertFalse(self.driver.output_enabled)
        self.assertEqual(
            self.driver.calls,
            [
                ("source_voltage_level", 1.25),
                ("wait_complete",),
                ("check_errors",),
            ],
        )

        self.adapter.bias_enabled = True
        self.assertTrue(self.adapter.bias_enabled)
        self.assertEqual(
            self.driver.calls[-4:],
            [
                ("output_off_mode", "HIMP"),
                ("output_enabled", True),
                ("wait_complete",),
                ("check_errors",),
            ],
        )

    def test_bias_requires_fixed_voltage_source_before_write_or_enable(self):
        """Unsupported source configuration rejects changes without queuing."""
        self.connect_fake()
        with self.assertRaisesRegex(RuntimeError, "fixed voltage sourcing"):
            self.adapter.bias = 2.0
        with self.assertRaisesRegex(RuntimeError, "fixed voltage sourcing"):
            self.adapter.bias_enabled = True
        self.assertEqual(self.driver.calls, [])

    def test_current_range_disables_autorange_then_sets_and_reads_native_range(self):
        """Write order fixes measurement range without changing source controls."""
        self.connect_fake()
        self.adapter.current_range = 0.005
        self.assertEqual(self.adapter.current_range, 0.01)
        self.assertEqual(
            self.driver.calls,
            [
                ("sense_current_auto_range", False),
                ("sense_current_range", 0.005),
                ("wait_complete",),
                ("check_errors",),
            ],
        )
        self.assertFalse(self.driver.sense_current_auto_range)
        self.assertEqual(self.driver.current_compliance, 0.0)
        self.assertEqual(self.driver.source_voltage_level, 0.0)
        self.assertFalse(self.driver.output_enabled)

    def test_current_range_rejects_invalid_values_before_driver_access(self):
        """Nonpositive, nonfinite, and boolean range requests perform no I/O."""
        self.connect_fake()
        for value in (0, -1, float("inf"), float("nan"), True):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                self.adapter.current_range = value
            self.assertEqual(self.driver.calls, [])

    def test_current_range_requires_connection_for_read_and_write(self):
        """Range access is hardware backed and never queues a disconnected write."""
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            _ = self.adapter.current_range
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            self.adapter.current_range = 0.01
        self.assertEqual(self.driver.calls, [])

    def test_current_range_propagates_native_write_failure(self):
        """Native range programming errors propagate to the caller."""
        self.connect_fake()
        self.driver.range_write_error = RuntimeError("range rejected")
        with self.assertRaisesRegex(RuntimeError, "range rejected"):
            self.adapter.current_range = 0.02
        self.assertEqual(
            self.driver.calls,
            [
                ("sense_current_auto_range", False),
                ("sense_current_range", 0.02),
            ],
        )

    def test_current_range_verifies_autorange_was_disabled(self):
        """A native driver that leaves autoranging on is reported as an error."""
        self.connect_fake()
        self.driver.auto_range_sticks = True
        with self.assertRaisesRegex(RuntimeError, "autoranging remained enabled"):
            self.adapter.current_range = 0.02
        self.assertEqual(
            self.driver.calls,
            [
                ("sense_current_auto_range", False),
                ("sense_current_range", 0.02),
                ("wait_complete",),
                ("check_errors",),
            ],
        )

    def test_cleanup_zeroes_bias_then_selects_himp_and_disables(self):
        """Cleanup preserves the role contract's safe ordered shutdown."""
        self.connect_fake()
        self.adapter.initialize()
        self.adapter.bias = 2.5
        self.adapter.bias_enabled = True
        self.driver.calls.clear()

        self.adapter.cleanup()
        self.assertEqual(
            self.driver.calls,
            [
                ("source_voltage_level", 0.0),
                ("wait_complete",),
                ("check_errors",),
                ("output_off_mode", "HIMP"),
                ("output_enabled", False),
                ("wait_complete",),
                ("check_errors",),
            ],
        )
        self.assertEqual(self.driver.source_voltage_level, 0.0)
        self.assertFalse(self.driver.output_enabled)

    def test_disconnected_writes_fail_without_queuing(self):
        """Settings assignments reject disconnected access instead of caching."""
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            self.adapter.bias = 1.0
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            self.adapter.bias_enabled = True
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            self.adapter.remote_sense = True
        self.assertEqual(self.driver.calls, [])

    def test_cleanup_is_noop_when_resource_is_disconnected(self):
        """Cleanup does not attempt driver access after resource disconnection."""
        self.adapter.cleanup()
        self.assertEqual(self.driver.calls, [])

    def test_remote_sense_is_independent_and_waited(self):
        """Remote DUT sensing maps to its own native setting."""
        self.connect_fake()
        self.adapter.remote_sense = True
        self.assertTrue(self.adapter.remote_sense)
        self.assertEqual(
            self.driver.calls,
            [("remote_sense", True), ("wait_complete",), ("check_errors",)],
        )

    def test_current_compliance_is_an_explicit_writable_setting(self):
        """Compliance reads native state and writes explicitly with a barrier."""
        self.connect_fake()
        self.assertEqual(self.adapter.current_compliance, 0.0)
        self.adapter.current_compliance = 0.01
        self.assertEqual(self.adapter.current_compliance, 0.01)
        self.assertEqual(
            self.driver.calls,
            [
                ("current_compliance", 0.01),
                ("wait_complete",),
                ("check_errors",),
            ],
        )

    def test_current_compliance_validates_before_driver_access(self):
        """Invalid compliance requests do not access or change the driver."""
        self.connect_fake()
        for value in (0, -1, float("inf"), float("nan"), True):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                self.adapter.current_compliance = value
            self.assertEqual(self.driver.calls, [])

    def test_current_compliance_write_requires_connection(self):
        """Compliance assignment never queues a disconnected value."""
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            self.adapter.current_compliance = 0.01
        self.assertEqual(self.driver.calls, [])

    def test_nonpositive_shunt_resistance_is_rejected(self):
        """The fixed shunt resistance must be positive."""
        for value in (0.0, -1.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Keithley2400Converter(
                    "converter",
                    cast(DriverResource, self.resource),
                    shunt_resistance=value,
                )


class VirtualKeithley2400ResourceTests(unittest.TestCase):
    """Check lazy construction, connection guards, and explicit virtual reset."""

    class Driver(FakeKeithley2400):
        """Provide the connection and reset lifecycle expected by DriverResource."""

        def connect(self, resource_name, **options):
            """Record connection arguments supplied by the resource.

            Parameters
            ----------
            resource_name : str
                Simulated connection address.
            **options : object
                Connection arguments forwarded by the resource.
            """
            self.calls.append(("connect", resource_name, options))

        def disconnect(self):
            """Record resource disconnection."""
            self.calls.append(("disconnect",))

        def reset(self):
            """Record an explicit settings reset."""
            self.calls.append(("reset",))

    def test_resource_constructs_lazily_and_reset_checks_completion(self):
        """Only connect constructs the virtual driver; reset is explicit."""
        driver = self.Driver()
        with patch(
            "eqe.instruments.adapters.keithley2400._create_virtual_driver",
            return_value=driver,
        ) as factory:
            resource = VirtualKeithley2400Resource(
                "virtual", connect_options={"timeout": 3}
            )
            self.assertEqual(resource.driver_id, "virtual_keithley_2400")
            with self.assertRaisesRegex(RuntimeError, "disconnected"):
                _ = resource.driver
            resource.connect()
            factory.assert_called_once_with()
            self.assertEqual(driver.calls, [("connect", "virtual", {"timeout": 3})])
            resource.reset()
            self.assertEqual(
                driver.calls[-3:], [("reset",), ("wait_complete",), ("check_errors",)]
            )
            resource.disconnect()


if __name__ == "__main__":
    unittest.main()
