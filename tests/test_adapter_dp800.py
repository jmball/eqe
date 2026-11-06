"""Hardware-free tests for the per-channel DP800 LED adapter."""

import unittest

from eqe.instruments.adapters.common import DriverResource
from eqe.instruments.adapters.dp800 import DP800LEDDriver
from eqe.instruments.config import Mode


class FakeChannel:
    """Store one channel's setpoints and record output writes."""

    def __init__(self, driver, number):
        """Bind the view to its parent fake and physical channel number."""
        self.driver = driver
        self.number = number
        self._current = 0.0
        self._voltage = 0.0
        self._enabled = False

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


class FakeDP800:
    """Driver fake compatible with the DP800 resource lifecycle."""

    def __init__(self):
        """Create stable channel views without connecting or changing outputs."""
        self.calls = []
        self.connected = False
        self.channels = {number: FakeChannel(self, number) for number in (1, 2, 3)}

    def connect(self, resource_name):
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

    def test_construction_and_initialization_do_not_write_outputs(self):
        """Construction is passive and initialization only checks connection."""
        first = DP800LEDDriver("red", self.resource, channel=1)
        second = DP800LEDDriver("blue", self.resource, channel=2, mode=Mode.VIRTUAL)
        self.assertEqual(self.driver.calls, [])
        with self.assertRaises(RuntimeError):
            first.initialize()
        self.resource.connect()
        first.initialize()
        second.initialize()
        self.assertEqual(self.driver.calls, [])

    def test_channel_settings_are_independent_and_wait_after_writes(self):
        """Each adapter touches only its mapped physical channel."""
        first = DP800LEDDriver("red", self.resource, channel=1)
        second = DP800LEDDriver("blue", self.resource, channel=2)
        self.resource.connect()

        first.current = 0.12
        first.voltage_limit = 4.5
        first.enabled = True
        second.current = 0.23

        self.assertEqual(first.current, 0.12)
        self.assertEqual(first.voltage_limit, 4.5)
        self.assertTrue(first.enabled)
        self.assertEqual(second.current, 0.23)
        self.assertEqual(
            self.driver.calls,
            [
                ("current", 1, 0.12),
                ("wait",),
                ("voltage", 1, 4.5),
                ("wait",),
                ("enabled", 1, True),
                ("wait",),
                ("current", 2, 0.23),
                ("wait",),
            ],
        )

    def test_disconnected_writes_fail_without_queuing(self):
        """Hardware-backed properties reject writes while disconnected."""
        led = DP800LEDDriver("red", self.resource, channel=1)
        with self.assertRaises(RuntimeError):
            led.current = 0.1
        self.assertEqual(self.driver.calls, [])

    def test_cleanup_disables_only_its_channel_and_skips_disconnected_resource(self):
        """Cleanup delegates channel-local disable and is harmless disconnected."""
        first = DP800LEDDriver("red", self.resource, channel=1)
        first.cleanup()
        self.assertEqual(self.driver.calls, [])

        self.resource.connect()
        first.cleanup()
        self.assertEqual(self.driver.calls, [("enabled", 1, False), ("wait",)])
        self.assertFalse(self.driver.channels[1].output_enabled)
        self.assertFalse(self.driver.channels[2].output_enabled)

    def test_channel_validation(self):
        """Reject booleans and channels outside the driver's stable view range."""
        for invalid in (True, 0, 4):
            with (
                self.subTest(channel=invalid),
                self.assertRaises((TypeError, ValueError)),
            ):
                DP800LEDDriver("red", self.resource, channel=invalid)


if __name__ == "__main__":
    unittest.main()
