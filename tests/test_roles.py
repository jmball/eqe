"""Behavioral checks for role helpers and output cleanup contracts."""

import unittest
from dataclasses import replace

from eqe.instruments import (
    Chopper,
    Coupling,
    CurrentToVoltageConverter,
    InputGrounding,
    InputMode,
    LEDDriver,
    LockInAcquisition,
    LockInAmplifier,
    Mode,
    RCFilter,
    ReferenceSource,
    instrument_attribute,
    wavelength_position,
)
from eqe.instruments.attributes import InstrumentAttribute


class TestLockInAmplifier(LockInAmplifier):
    """Lock-in fake that records acquisition and autorange calls."""

    def __init__(self, *, hardware_buffer_capacity=16383, max_record_samples=None):
        """Initialize fake state with construction-time recording limits.

        Parameters
        ----------
        hardware_buffer_capacity : int or None, optional
            Native pair capacity, or None for streaming.
        max_record_samples : int or None, optional
            Optional configured ceiling; required for streaming.
        """
        super().__init__(
            "lock_in_amplifier",
            Mode.VIRTUAL,
            hardware_buffer_capacity=hardware_buffer_capacity,
            max_record_samples=max_record_samples,
        )
        self._sample_rate = 512.0
        self._filter = RCFilter(0.1, 4)
        self.acquisitions = 0
        self.ranges = 0
        self.settling_requests: list[float | None] = []

    @LockInAmplifier.low_pass_filter.getter
    def low_pass_filter(self) -> RCFilter:
        """Read an immutable value of the fake filter.

        Returns
        -------
        RCFilter
            Current filter configuration.
        """
        return self._filter

    @low_pass_filter.setter
    def low_pass_filter(self, value: RCFilter) -> None:
        """Validate discrete hardware choices and apply the filter on assignment.

        Parameters
        ----------
        value : RCFilter
            Complete immutable configuration to validate before changing state.
        """
        if value.time_constant not in (0.01, 0.1, 0.3) or value.order not in (
            1,
            2,
            3,
            4,
        ):
            raise ValueError("Unsupported RC configuration")
        self._filter = value

    @instrument_attribute(
        float, unit="Hz", choices=(0.0625, 1.0, 16.0, 128.0, 256.0, 512.0)
    )
    def sample_rate(self) -> float:
        """Read the explicitly selected fake recording rate.

        Returns
        -------
        float
            Actual samples per second.
        """
        return self._sample_rate

    @sample_rate.setter
    def sample_rate(self, value: float) -> None:
        """Apply a supported fake recording rate.

        Parameters
        ----------
        value : float
            Supported samples per second after descriptor validation.
        """
        self._sample_rate = value

    @property
    def sample_rates(self) -> tuple[float, ...]:
        """Return SR830-like sampling rates.

        Returns
        -------
        tuple of float
            Rates in samples/s.
        """
        return (0.0625, 1.0, 16.0, 128.0, 256.0, 512.0)

    def _wait_to_settle(self, time_constants: float | None = None) -> None:
        """Record settling requests without sleeping in the test double.

        Parameters
        ----------
        time_constants : float or None, optional
            Requested multiplier, or None for the adapter's internal default.
        """
        self.settling_requests.append(time_constants)

    def initialize(self) -> None:
        """Leave the fake adapter unchanged during initialization."""
        pass

    def auto_range(self) -> None:
        """Record one autorange request."""
        self.ranges += 1

    def _read_samples(
        self, sample_count: int, sample_rate: float | None
    ) -> LockInAcquisition:
        """Return fake regular samples without performing I/O or sleeping.

        Parameters
        ----------
        sample_count : int
            Requested pair count.
        sample_rate : float or None
            Recording rate in samples/s, or None for a snapshot.

        Returns
        -------
        LockInAcquisition
            Owned samples with inferred relative times.
        """
        self.acquisitions += 1
        return LockInAcquisition(
            [3.0] * sample_count,
            [4.0] * sample_count,
            [
                index / sample_rate if sample_rate else 0.0
                for index in range(sample_count)
            ],
            sample_rate=sample_rate,
            timestamps_inferred=True,
            reference_frequency=80.0,
        )


class TestConverter(CurrentToVoltageConverter):
    """Transimpedance amplifier fake that records bias changes."""

    def __init__(self):
        """Initialize the fake instrument state used by these tests."""
        super().__init__("current_to_voltage_converter", Mode.VIRTUAL)
        self.events: list[tuple[str, object]] = []
        self._bias = 0.5
        self._enabled = True
        self.fail_zero = False

    @instrument_attribute(float, unit="V")
    def bias(self) -> float:
        """Read the fake converter bias.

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
        """Read whether the fake converter bias circuit is enabled.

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


class PassiveConverter(CurrentToVoltageConverter):
    """Converter fake exposing a fixed gain and no bias controls."""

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


class TestLED(LEDDriver):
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

    def test_lockin_defines_real_optional_properties(self):
        """Keep role declarations discoverable on classes but unsupported on instances."""
        expected = {
            "input_mode": (InputMode, None),
            "input_coupling": (Coupling, None),
            "input_grounding": (InputGrounding, None),
            "reference_source": (ReferenceSource, None),
            "harmonic": (int, None),
            "synchronous_filter_enabled": (bool, None),
            "synchronous_filter_active": (bool, None),
        }
        lockin = TestLockInAmplifier()
        for name, (dtype, unit) in expected.items():
            with self.subTest(name=name):
                declaration = vars(LockInAmplifier)[name]
                self.assertIsInstance(declaration, InstrumentAttribute)
                self.assertIs(declaration.info.dtype, dtype)
                self.assertEqual(declaration.info.unit, unit)
                self.assertNotIn(name, LockInAmplifier.__abstractmethods__)
        self.assertIs(lockin.attributes["low_pass_filter"].dtype, RCFilter)
        self.assertTrue(lockin.attributes["low_pass_filter"].writable)
        for name in expected:
            with self.subTest(unsupported=name):
                self.assertNotIn(name, lockin.attributes)
                self.assertFalse(hasattr(lockin, name))
                with self.assertRaisesRegex(AttributeError, "unsupported"):
                    setattr(lockin, name, 1)
        self.assertIn("low_pass_filter", LockInAmplifier.__abstractmethods__)

    def test_inherited_optional_property_can_have_a_fixed_value(self):
        """Implement a read-only capability without duplicating role metadata."""

        class FundamentalLockInAmplifier(TestLockInAmplifier):
            """Lock-in fake supporting only fundamental-frequency detection."""

            @LockInAmplifier.harmonic.getter
            def harmonic(self) -> int:
                """Read the fixed detection harmonic.

                Returns
                -------
                int
                    One, representing fundamental-frequency detection.
                """
                return 1

        lockin = FundamentalLockInAmplifier()
        self.assertTrue(lockin.attributes["harmonic"].readable)
        self.assertFalse(lockin.attributes["harmonic"].writable)
        with self.assertRaisesRegex(AttributeError, "read-only"):
            lockin.harmonic = 2

    def test_lockin_configuration_uses_optional_property_metadata(self):
        """Validate setup property values and reject unsupported assignments."""

        class ConfiguredLockInAmplifier(TestLockInAmplifier):
            """Lock-in fake with a supported subset of common setup properties."""

            def __init__(self):
                """Initialize input settings without acquiring or ranging."""
                super().__init__()
                self._coupling = Coupling.DC
                self._grounding = InputGrounding.GROUNDED
                self._harmonic = 1

            @instrument_attribute(Coupling)
            def input_coupling(self) -> Coupling:
                """Read the input coupling.

                Returns
                -------
                Coupling
                    Current AC/DC selection.
                """
                return self._coupling

            @input_coupling.setter
            def input_coupling(self, value: Coupling) -> None:
                """Apply the input coupling.

                Parameters
                ----------
                value : Coupling
                    Validated AC/DC selection.
                """
                self._coupling = value

            @instrument_attribute(InputGrounding)
            def input_grounding(self) -> InputGrounding:
                """Read the input shield connection.

                Returns
                -------
                InputGrounding
                    Grounded or floating selection.
                """
                return self._grounding

            @input_grounding.setter
            def input_grounding(self, value: InputGrounding) -> None:
                """Apply the input shield connection.

                Parameters
                ----------
                value : InputGrounding
                    Validated grounding selection.
                """
                self._grounding = value

            @instrument_attribute(int, choices=(1, 2, 3))
            def harmonic(self) -> int:
                """Read the detection harmonic.

                Returns
                -------
                int
                    Current harmonic number.
                """
                return self._harmonic

            @harmonic.setter
            def harmonic(self, value: int) -> None:
                """Apply the detection harmonic.

                Parameters
                ----------
                value : int
                    Supported harmonic number.
                """
                self._harmonic = value

        lockin = ConfiguredLockInAmplifier()
        # Construction does not write settings or initiate ranging/acquisition.
        self.assertIs(lockin.input_coupling, Coupling.DC)
        self.assertEqual(lockin.harmonic, 1)
        lockin.input_coupling = Coupling.AC
        lockin.input_grounding = InputGrounding.FLOATING
        lockin.harmonic = 2
        with self.assertRaises(ValueError):
            lockin.harmonic = 4
        self.assertEqual(lockin.harmonic, 2)
        with self.assertRaisesRegex(AttributeError, "unsupported"):
            lockin.reference_source = ReferenceSource.EXTERNAL
        self.assertEqual(lockin.ranges, 0)
        self.assertEqual(lockin.acquisitions, 0)

    def test_lockin_ranging_is_an_explicit_one_time_command(self):
        """Use ranging without common sensitivity, input-range, or reserve settings."""
        lockin = TestLockInAmplifier()
        before = lockin.acquire()
        lockin.auto_range()
        self.assertEqual(lockin.ranges, 1)
        self.assertEqual(lockin.acquisitions, 1)
        self.assertEqual(lockin.settling_requests, [None])
        self.assertEqual(lockin.acquire().x, before.x)
        self.assertEqual(lockin.ranges, 1)
        for name in ("sensitivity", "input_range", "reserve_mode"):
            with self.subTest(name=name):
                self.assertNotIn(name, LockInAmplifier.__annotations__)
                self.assertNotIn(name, lockin.attributes)
                self.assertFalse(hasattr(lockin, name))

    def test_concrete_lockin_validates_whole_filter_writes(self):
        """Validate hardware choices when assigning replaced or new configurations."""
        lockin = TestLockInAmplifier()
        retained = lockin.low_pass_filter
        lockin.low_pass_filter = replace(retained, time_constant=0.3)
        self.assertEqual(retained, RCFilter(0.1, 4))
        lockin.low_pass_filter = replace(lockin.low_pass_filter, order=2)
        self.assertEqual(lockin.low_pass_filter, RCFilter(0.3, 2))
        for value in (RCFilter(0.2, 2), RCFilter(0.3, 5)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lockin.low_pass_filter = value
        self.assertEqual(lockin.low_pass_filter, RCFilter(0.3, 2))
        self.assertEqual(lockin.acquisitions, 0)

    def test_adapter_implements_settling_without_a_recommendation_property(self):
        """Allow an adapter to own settling without exposing a default multiplier."""
        lockin = TestLockInAmplifier()
        lockin.acquire()
        lockin.acquire(settling_time_constants=2)
        lockin.acquire(settling_time_constants=0)
        self.assertEqual(lockin.settling_requests, [None, 2])
        self.assertFalse(hasattr(lockin, "wait_to_settle"))
        self.assertFalse(hasattr(lockin, "recommended_settling_time_constants"))
        self.assertEqual(lockin.acquisitions, 3)
        self.assertEqual(lockin.ranges, 0)

    def test_acquisition_is_one_independent_reading(self):
        """Return one reading without triggering autorange or extra acquisition."""
        lockin = TestLockInAmplifier()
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
        converter = TestConverter()
        converter.bias_enabled = False
        self.assertEqual(converter.bias, 0.5)
        converter.cleanup()
        self.assertEqual(
            converter.events[-2:], [("bias", 0.0), ("bias_enabled", False)]
        )
        converter.cleanup()
        self.assertEqual(converter.bias, 0.0)
        self.assertFalse(converter.bias_enabled)

    def test_cleanup_attempts_open_even_if_zero_bias_fails(self):
        """Attempt to open the bias circuit even when zeroing bias fails."""
        converter = TestConverter()
        converter.fail_zero = True
        with self.assertRaises(ExceptionGroup):
            converter.cleanup()
        self.assertFalse(converter.bias_enabled)

    def test_cleanup_skips_absent_controls_and_disables_led(self):
        """Skip absent CurrentToVoltageConverter controls and disable LED output during cleanup."""
        passive = PassiveConverter("passive", Mode.HARDWARE)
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
