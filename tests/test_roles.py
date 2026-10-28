"""Behavioral checks for role helpers and output cleanup contracts."""

import unittest
from unittest.mock import patch

from eqe.instruments import (
    TIA,
    Chopper,
    LEDOutput,
    LockIn,
    LockInReading,
    Mode,
    instrument_attribute,
    wavelength_position,
)


class TestLockIn(LockIn):
    def __init__(self):
        super().__init__("lockin", Mode.VIRTUAL)
        self._time_constant = 0.1
        self.filter_slope = 24.0
        self.acquisitions = 0
        self.ranges = 0

    @instrument_attribute(float, unit="s")
    def time_constant(self) -> float:
        return self._time_constant

    @property
    def recommended_settling_time_constants(self) -> float:
        return {6.0: 5.0, 24.0: 10.0}[self.filter_slope]

    def initialize(self) -> None:
        pass

    def auto_range(self) -> None:
        self.ranges += 1

    def acquire(self) -> LockInReading:
        self.acquisitions += 1
        return LockInReading(3.0, 4.0, 5.0, 53.13, 80.0)


class TestTIA(TIA):
    def __init__(self):
        super().__init__("tia", Mode.VIRTUAL)
        self.events: list[tuple[str, object]] = []
        self._bias = 0.5
        self._enabled = True
        self.fail_zero = False

    @instrument_attribute(float, unit="V")
    def bias(self) -> float:
        return self._bias

    @bias.setter
    def bias(self, value: float) -> None:
        self.events.append(("bias", value))
        if self.fail_zero and value == 0:
            raise RuntimeError("bias command failed")
        self._bias = value

    @instrument_attribute(bool)
    def bias_enabled(self) -> bool:
        return self._enabled

    @bias_enabled.setter
    def bias_enabled(self, value: bool) -> None:
        self.events.append(("bias_enabled", value))
        self._enabled = value

    def initialize(self) -> None:
        pass


class PassiveTIA(TIA):
    @instrument_attribute(float, unit="V/A")
    def gain(self) -> float:
        return 1e6

    def initialize(self) -> None:
        pass


class TestLED(LEDOutput):
    def __init__(self):
        super().__init__("led", Mode.VIRTUAL)
        self._enabled = True

    @instrument_attribute(bool)
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = value

    def initialize(self) -> None:
        pass


class TestChopper(Chopper):
    def __init__(self):
        super().__init__("chopper", Mode.DISABLED)

    def initialize(self) -> None:
        pass


class RoleTests(unittest.TestCase):
    @patch("eqe.instruments.roles.time.sleep")
    def test_wait_uses_filter_recommendation_or_explicit_multiple(self, sleep):
        lockin = TestLockIn()
        lockin.wait_to_settle()
        sleep.assert_called_with(1.0)
        lockin.filter_slope = 6
        lockin.wait_to_settle()
        sleep.assert_called_with(0.5)
        lockin.wait_to_settle(time_constants=2)
        sleep.assert_called_with(0.2)
        self.assertEqual(lockin.acquisitions, 0)
        self.assertEqual(lockin.ranges, 0)

    @patch("eqe.instruments.roles.time.sleep")
    def test_wait_rejects_invalid_durations_without_sleep(self, sleep):
        lockin = TestLockIn()
        for multiplier in (-1, float("inf"), float("nan"), True):
            with self.subTest(multiplier=multiplier), self.assertRaises(ValueError):
                lockin.wait_to_settle(multiplier)
        lockin._time_constant = float("nan")
        with self.assertRaises(ValueError):
            lockin.wait_to_settle()
        sleep.assert_not_called()

    def test_acquisition_is_one_independent_reading(self):
        lockin = TestLockIn()
        reading = lockin.acquire()
        self.assertEqual(reading.magnitude, 5.0)
        self.assertEqual(lockin.acquisitions, 1)
        self.assertEqual(lockin.ranges, 0)
        self.assertEqual(reading.auxiliary, {})

    def test_wavelength_thresholds_preserve_boundary_behavior(self):
        thresholds = (370.0, 640.0)
        self.assertEqual(wavelength_position(0, thresholds), 1)
        self.assertEqual(wavelength_position(370, thresholds), 1)
        self.assertEqual(wavelength_position(371, thresholds), 2)
        self.assertEqual(wavelength_position(700, thresholds), 3)
        for invalid in ((370.0, 370.0), (640.0, 370.0), (float("nan"),)):
            with self.subTest(thresholds=invalid), self.assertRaises(ValueError):
                wavelength_position(500, invalid)

    def test_open_circuit_is_separate_from_zero_bias(self):
        tia = TestTIA()
        tia.bias_enabled = False
        self.assertEqual(tia.bias, 0.5)
        tia.cleanup()
        self.assertEqual(tia.events[-2:], [("bias", 0.0), ("bias_enabled", False)])
        tia.cleanup()
        self.assertEqual(tia.bias, 0.0)
        self.assertFalse(tia.bias_enabled)

    def test_cleanup_attempts_open_even_if_zero_bias_fails(self):
        tia = TestTIA()
        tia.fail_zero = True
        with self.assertRaises(ExceptionGroup):
            tia.cleanup()
        self.assertFalse(tia.bias_enabled)

    def test_cleanup_skips_absent_controls_and_disables_led(self):
        passive = PassiveTIA("passive", Mode.HARDWARE)
        passive.initialize()
        passive.cleanup()
        passive.cleanup()
        self.assertNotIn("bias_enabled", passive.attributes)
        led = TestLED()
        led.cleanup()
        led.cleanup()
        self.assertFalse(led.enabled)
        TestChopper().cleanup()


if __name__ == "__main__":
    unittest.main()
