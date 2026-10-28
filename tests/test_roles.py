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
    """Lock-in fake that records acquisition and autorange calls."""

    def __init__(self):
        """Initialize the fake instrument state used by these tests."""
        super().__init__("lockin", Mode.VIRTUAL)
        self._time_constant = 0.1
        self.filter_slope = 24.0
        self.acquisitions = 0
        self.ranges = 0

    @instrument_attribute(float, unit="s")
    def time_constant(self) -> float:
        """Return the fake lock-in time constant.

        Returns
        -------
        float
            The time constant in seconds.
        """
        return self._time_constant

    @property
    def recommended_settling_time_constants(self) -> float:
        """Return the settling multiplier selected by the filter slope.

        Returns
        -------
        float
            Recommended number of time constants.
        """
        return {6.0: 5.0, 24.0: 10.0}[self.filter_slope]

    def initialize(self) -> None:
        """Leave the fake adapter unchanged during initialization."""
        pass

    def auto_range(self) -> None:
        """Record one autorange request."""
        self.ranges += 1

    def acquire(self) -> LockInReading:
        """Record an acquisition and return a fixed lock-in reading.

        Returns
        -------
        LockInReading
            A reading containing magnitude, phase, frequency, and auxiliary values.
        """
        self.acquisitions += 1
        return LockInReading(3.0, 4.0, 5.0, 53.13, 80.0)


class TestTIA(TIA):
    """Transimpedance amplifier fake that records bias changes."""

    def __init__(self):
        """Initialize the fake instrument state used by these tests."""
        super().__init__("tia", Mode.VIRTUAL)
        self.events: list[tuple[str, object]] = []
        self._bias = 0.5
        self._enabled = True
        self.fail_zero = False

    @instrument_attribute(float, unit="V")
    def bias(self) -> float:
        """Read the fake TIA bias.

        Returns
        -------
        float
            The bias voltage.
        """
        return self._bias

    @bias.setter
    def bias(self, value: float) -> None:
        """Record and apply the bias voltage, optionally simulating a failed zero command.

        Parameters
        ----------
        value : float
            New bias voltage.
        """
        self.events.append(("bias", value))
        if self.fail_zero and value == 0:
            raise RuntimeError("bias command failed")
        self._bias = value

    @instrument_attribute(bool)
    def bias_enabled(self) -> bool:
        """Read whether the fake TIA bias circuit is enabled.

        Returns
        -------
        bool
            Whether the bias circuit is enabled.
        """
        return self._enabled

    @bias_enabled.setter
    def bias_enabled(self, value: bool) -> None:
        """Record and apply the bias circuit state.

        Parameters
        ----------
        value : bool
            Whether the bias circuit is enabled.
        """
        self.events.append(("bias_enabled", value))
        self._enabled = value

    def initialize(self) -> None:
        """Leave the fake adapter unchanged during initialization."""
        pass


class PassiveTIA(TIA):
    """TIA fake exposing a fixed gain and no bias controls."""

    @instrument_attribute(float, unit="V/A")
    def gain(self) -> float:
        """Read the fake instrument gain.

        Returns
        -------
        float
            Current gain in volts per ampere.
        """
        return 1e6

    def initialize(self) -> None:
        """Leave the fake adapter unchanged during initialization."""
        pass


class TestLED(LEDOutput):
    """LED output fake with a mutable enabled state."""

    def __init__(self):
        """Initialize the fake instrument state used by these tests."""
        super().__init__("led", Mode.VIRTUAL)
        self._enabled = True

    @instrument_attribute(bool)
    def enabled(self) -> bool:
        """Read whether the fake LED output is enabled.

        Returns
        -------
        bool
            Whether the LED output is enabled.
        """
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        """Set the LED output state.

        Parameters
        ----------
        value : bool
            Whether the output is enabled.
        """
        self._enabled = value

    def initialize(self) -> None:
        """Leave the fake adapter unchanged during initialization."""
        pass


class TestChopper(Chopper):
    """Disabled chopper fake for cleanup behavior."""

    def __init__(self):
        """Initialize the fake instrument state used by these tests."""
        super().__init__("chopper", Mode.DISABLED)

    def initialize(self) -> None:
        """Leave the fake adapter unchanged during initialization."""
        pass


class RoleTests(unittest.TestCase):
    """Checks role helpers and output cleanup contracts."""

    def test_concrete_lockin_can_declare_discrete_time_constants(self):
        """Validate a concrete adapter's finite choices before invoking its setter."""

        class SelectableLockIn(TestLockIn):
            """Lock-in fake with a finite set of supported time constants."""

            @instrument_attribute(float, unit="s", choices=(0.01, 0.1, 0.3))
            def time_constant(self) -> float:
                """Read the configured filter time constant.

                Returns
                -------
                float
                    Time constant in seconds.
                """
                return self._time_constant

            @time_constant.setter
            def time_constant(self, value: float) -> None:
                """Store a supported time constant after descriptor validation.

                Parameters
                ----------
                value : float
                    Supported time constant in seconds.
                """
                self._time_constant = value

        lockin = SelectableLockIn()
        lockin.time_constant = 0.3
        self.assertEqual(lockin.time_constant, 0.3)
        self.assertEqual(
            lockin.validate_settings({"time_constant": 0.01}),
            {"time_constant": 0.01},
        )
        for value in (0.0, 0.2):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "one of"),
            ):
                lockin.time_constant = value
        self.assertEqual(lockin.time_constant, 0.3)

    @patch("eqe.instruments.roles.time.sleep")
    def test_wait_uses_filter_recommendation_or_explicit_multiple(self, sleep):
        """Use the filter settling recommendation or an explicit time-constant multiplier.

        Parameters
        ----------
        sleep : unittest.mock.Mock
            Replacement sleep function used to inspect delays without waiting.
        """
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
        """Reject invalid settling durations without sleeping.

        Parameters
        ----------
        sleep : unittest.mock.Mock
            Replacement sleep function used to inspect delays without waiting.
        """
        lockin = TestLockIn()
        for multiplier in (-1, float("inf"), float("nan"), True):
            with self.subTest(multiplier=multiplier), self.assertRaises(ValueError):
                lockin.wait_to_settle(multiplier)
        lockin._time_constant = float("nan")
        with self.assertRaises(ValueError):
            lockin.wait_to_settle()
        sleep.assert_not_called()

    def test_acquisition_is_one_independent_reading(self):
        """Return one reading without triggering autorange or extra acquisition."""
        lockin = TestLockIn()
        reading = lockin.acquire()
        self.assertEqual(reading.magnitude, 5.0)
        self.assertEqual(lockin.acquisitions, 1)
        self.assertEqual(lockin.ranges, 0)
        self.assertEqual(reading.auxiliary, {})

    def test_wavelength_thresholds_preserve_boundary_behavior(self):
        """Map wavelengths at and between thresholds and reject invalid thresholds."""
        thresholds = (370.0, 640.0)
        self.assertEqual(wavelength_position(0, thresholds), 1)
        self.assertEqual(wavelength_position(370, thresholds), 1)
        self.assertEqual(wavelength_position(371, thresholds), 2)
        self.assertEqual(wavelength_position(700, thresholds), 3)
        for invalid in ((370.0, 370.0), (640.0, 370.0), (float("nan"),)):
            with self.subTest(thresholds=invalid), self.assertRaises(ValueError):
                wavelength_position(500, invalid)

    def test_open_circuit_is_separate_from_zero_bias(self):
        """Keep open-circuit state distinct from setting bias to zero."""
        tia = TestTIA()
        tia.bias_enabled = False
        self.assertEqual(tia.bias, 0.5)
        tia.cleanup()
        self.assertEqual(tia.events[-2:], [("bias", 0.0), ("bias_enabled", False)])
        tia.cleanup()
        self.assertEqual(tia.bias, 0.0)
        self.assertFalse(tia.bias_enabled)

    def test_cleanup_attempts_open_even_if_zero_bias_fails(self):
        """Attempt to open the bias circuit even when zeroing bias fails."""
        tia = TestTIA()
        tia.fail_zero = True
        with self.assertRaises(ExceptionGroup):
            tia.cleanup()
        self.assertFalse(tia.bias_enabled)

    def test_cleanup_skips_absent_controls_and_disables_led(self):
        """Skip absent TIA controls and disable LED output during cleanup."""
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
