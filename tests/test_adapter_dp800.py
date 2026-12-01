"""Hardware-free tests for the per-channel DP800 LED adapter."""

import unittest
from typing import TYPE_CHECKING, cast

from eqe.instruments.adapters.common import DriverResource
from eqe.instruments.adapters.dp800 import DP800LEDDriver
from eqe.instruments.config import Mode
from tests.support.assertions import (
    assert_cleanup_idempotent,
    assert_disconnected_write_rejected,
    assert_resource_readonly,
)

if TYPE_CHECKING:
    from dp800 import DP800


class FakeChannel:
    """Store one channel's setpoints and record output writes."""

    def __init__(self, driver, number, current_limits, voltage_limits):
        """Bind the view to its parent fake and physical channel number."""
        self.driver = driver
        self.number = number
        self.current_limits = current_limits
        self.voltage_limits = voltage_limits
        self._current = 0.0
        self._voltage = 0.0
        self._enabled = False
        self._ovp_value = 0.0
        self._ocp_value = 0.0
        self._ovp_enabled = False
        self._ocp_enabled = False
        self.ignore_ovp_enable = False
        self.ignore_ocp_enable = False
        self.fail_ovp_enable = False

    @property
    def current(self):
        """Return the configured current limit."""
        return self._current

    @current.setter
    def current(self, value):
        """Store the current limit and record the selected channel."""
        self._current = value
        self.driver.calls.append(("current", self.number, value))

    @property
    def voltage(self):
        """Return the configured channel voltage."""
        return self._voltage

    @voltage.setter
    def voltage(self, value):
        """Store voltage and record the selected channel."""
        self._voltage = value
        self.driver.calls.append(("voltage", self.number, value))

    @property
    def output_enabled(self):
        """Return this channel's output state."""
        return self._enabled

    @output_enabled.setter
    def output_enabled(self, value):
        """Store output state and record the selected channel."""
        self._enabled = value
        self.driver.calls.append(("enabled", self.number, value))

    @property
    def ovp_value(self):
        return self._ovp_value

    @ovp_value.setter
    def ovp_value(self, value):
        self._ovp_value = value
        self.driver.calls.append(("ovp_value", self.number, value))

    @property
    def ocp_value(self):
        return self._ocp_value

    @ocp_value.setter
    def ocp_value(self, value):
        self._ocp_value = value
        self.driver.calls.append(("ocp_value", self.number, value))

    @property
    def ovp_enabled(self):
        return self._ovp_enabled

    @ovp_enabled.setter
    def ovp_enabled(self, value):
        self.driver.calls.append(("ovp_enabled", self.number, value))
        if self.fail_ovp_enable:
            raise OSError("SCPI failure")
        if not self.ignore_ovp_enable:
            self._ovp_enabled = value

    @property
    def ocp_enabled(self):
        return self._ocp_enabled

    @ocp_enabled.setter
    def ocp_enabled(self, value):
        self.driver.calls.append(("ocp_enabled", self.number, value))
        if not self.ignore_ocp_enable:
            self._ocp_enabled = value


class FakeDP800:
    """Driver fake compatible with the DP800 resource lifecycle."""

    def __init__(self):
        """Create stable channel views without connecting or changing outputs."""
        self.calls = []
        self.connected = False
        self.channels = {
            number: FakeChannel(self, number, (0.0, 5.0), (-32.0, 0.0))
            for number in (1, 2, 3)
        }
        self.model_channels: tuple[int, ...] = (1, 2, 3)

    @property
    def available_channels(self):
        """Return model-dependent physical channel numbers."""
        self.calls.append(("available_channels",))
        return self.model_channels

    def connect(self, resource_name, **options):
        """Mark the fake driver connected."""
        self.connected = True

    def disconnect(self):
        """Mark the fake driver disconnected."""
        self.connected = False

    def wait(self):
        """Record the adapter's operation completion wait."""
        self.calls.append(("wait",))


class TestDP800LEDDriver(unittest.TestCase):
    """Exercise shared-resource behavior without instrument libraries or hardware."""

    def setUp(self):
        """Create one shared, initially disconnected fake supply."""
        self.driver = FakeDP800()
        self.resource = DriverResource(
            "VIRTUAL::DP800", driver_factory=lambda: self.driver
        )

    def make_adapter(self, name, **options):
        """Construct an adapter with the typed boundary for its native fake.

        Parameters
        ----------
        name : str
            Logical adapter name.
        **options : object
            Installation settings forwarded to the adapter.

        Returns
        -------
        DP800LEDDriver
            Adapter borrowing the fake resource.
        """
        return DP800LEDDriver(
            name, cast(DriverResource["DP800"], self.resource), **options
        )

    def test_construction_and_initialization_do_not_write_outputs(self):
        """Construction is passive and initialization only checks connection."""
        first = self.make_adapter("red", channel=1)
        second = self.make_adapter("blue", channel=2, mode=Mode.VIRTUAL)
        assert_resource_readonly(self, first, self.resource)
        self.assertEqual(self.driver.calls, [])
        with self.assertRaises(RuntimeError):
            first.initialize()
        self.resource.connect()
        first.initialize()
        second.initialize()
        self.assertEqual(
            self.driver.calls, [("available_channels",), ("available_channels",)]
        )

    def test_channel_settings_are_independent_and_wait_after_writes(self):
        """Each adapter touches only its mapped physical channel."""
        first = self.make_adapter("red", channel=1)
        second = self.make_adapter("blue", channel=2)
        self.resource.connect()

        first.current = 0.12
        first.voltage_limit = -4.5
        first.enabled = True
        second.current = 0.23

        self.assertEqual(first.current, 0.12)
        self.assertEqual(first.voltage_limit, -4.5)
        self.assertTrue(first.enabled)
        self.assertEqual(second.current, 0.23)
        self.assertEqual(
            self.driver.calls,
            [
                ("current", 1, 0.12),
                ("wait",),
                ("voltage", 1, -4.5),
                ("wait",),
                ("enabled", 1, True),
                ("wait",),
                ("current", 2, 0.23),
                ("wait",),
            ],
        )

    def test_disconnected_writes_fail_without_queuing(self):
        """Hardware-backed properties reject writes while disconnected."""
        led = self.make_adapter("red", channel=1)
        assert_disconnected_write_rejected(
            self, lambda: setattr(led, "current", 0.1), self.driver.calls
        )

    def test_protection_limits_set_threshold_then_enable_without_output(self):
        """Protection applies per channel in threshold, then enable order."""
        first = self.make_adapter("red", channel=1)
        second = self.make_adapter("blue", channel=2)
        self.resource.connect()
        first.overvoltage_limit = 5.5
        first.overcurrent_limit = 0.025
        second.overvoltage_limit = 8.0
        self.assertEqual(first.overvoltage_limit, 5.5)
        self.assertEqual(first.overcurrent_limit, 0.025)
        self.assertEqual(second.overvoltage_limit, 8.0)
        self.assertEqual(
            self.driver.calls,
            [
                ("ovp_value", 1, 5.5),
                ("wait",),
                ("ovp_enabled", 1, True),
                ("wait",),
                ("ocp_value", 1, 0.025),
                ("wait",),
                ("ocp_enabled", 1, True),
                ("wait",),
                ("ovp_value", 2, 8.0),
                ("wait",),
                ("ovp_enabled", 2, True),
                ("wait",),
            ],
        )
        self.assertFalse(self.driver.channels[1].output_enabled)
        self.assertFalse(self.driver.channels[2].output_enabled)

    def test_protection_rejects_invalid_and_disconnected_values_without_io(self):
        """Invalid thresholds fail before access, and disconnected writes reject."""
        led = self.make_adapter("red", channel=1)
        for name in ("overvoltage_limit", "overcurrent_limit"):
            for value in (0.0, -1.0, float("inf"), float("nan")):
                with (
                    self.subTest(attribute=name, value=value),
                    self.assertRaises(ValueError),
                ):
                    setattr(led, name, value)
        self.assertEqual(self.driver.calls, [])
        assert_disconnected_write_rejected(
            self, lambda: setattr(led, "overvoltage_limit", 5.5), self.driver.calls
        )

    def test_protection_enable_is_verified_and_native_errors_propagate(self):
        """Ignored enable commands are detected and native failures propagate."""
        led = self.make_adapter("red", channel=1)
        self.resource.connect()
        channel = self.driver.channels[1]
        channel.ignore_ocp_enable = True
        with self.assertRaisesRegex(RuntimeError, "did not enable"):
            led.overcurrent_limit = 0.02
        channel.ignore_ocp_enable = False

        channel.fail_ovp_enable = True
        with self.assertRaisesRegex(OSError, "SCPI failure"):
            led.overvoltage_limit = 5.0

    def test_cleanup_disables_only_its_channel_and_skips_disconnected_resource(self):
        """Cleanup delegates channel-local disable and is harmless disconnected."""
        first = self.make_adapter("red", channel=1)
        first.cleanup()
        self.assertEqual(self.driver.calls, [])

        self.resource.connect()
        first.initialize()
        self.driver.calls.clear()
        first.cleanup()
        self.assertEqual(
            self.driver.calls,
            [("enabled", 1, False), ("wait",)],
        )
        self.assertFalse(self.driver.channels[1].output_enabled)
        self.assertFalse(self.driver.channels[2].output_enabled)
        assert_cleanup_idempotent(
            self,
            first,
            lambda: self.assertFalse(self.driver.channels[1].output_enabled),
        )

    def test_channel_validation(self):
        """Reject booleans and channels outside the driver's stable view range."""
        for invalid in (True, 0, -1):
            with (
                self.subTest(channel=invalid),
                self.assertRaises((TypeError, ValueError)),
            ):
                self.make_adapter("red", channel=invalid)

        led = self.make_adapter("red", channel=3)
        self.resource.connect()
        self.driver.model_channels = (1, 2)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            led.initialize()
        self.assertEqual(self.driver.calls, [("available_channels",)])

    def test_initialization_discovers_dynamic_ranges_and_cleanup_partial_init(self):
        """Discover signed bounds and disable a valid channel after later failure."""
        led = self.make_adapter("negative", channel=1)
        self.resource.connect()
        channel = self.driver.channels[1]
        channel.current_limits = (0.2, 0.8)
        channel.voltage_limits = (-30.0, -5.0)
        led.initialize()
        self.assertEqual(led.attributes["current"].minimum, 0.2)
        self.assertEqual(led.attributes["current"].maximum, 0.8)
        self.assertEqual(led.attributes["voltage_limit"].minimum, -30.0)
        self.assertEqual(led.attributes["voltage_limit"].maximum, -5.0)
        led.voltage_limit = -8.0
        channel.voltage_limits = (-2.0, 2.0)
        led.initialize()
        with self.assertRaises(ValueError):
            led.voltage_limit = -8.0
        self.assertEqual(channel.voltage, -8.0)
        channel.voltage_limits = (-10.0, 10.0)
        led.initialize()
        led.voltage_limit = 3.0
        self.assertEqual(channel.voltage, 3.0)
        channel.current_limits = (0.3, 0.7)
        led.initialize()
        with self.assertRaises(ValueError):
            led.current = 0.2
        led.cleanup()
        self.assertFalse(channel.output_enabled)


if __name__ == "__main__":
    unittest.main()
