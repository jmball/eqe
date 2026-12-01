"""Behavioral checks for role helpers and output cleanup contracts."""

from dataclasses import replace

import pytest

from eqe.instruments import (
    Chopper,
    Coupling,
    CurrentToVoltageConverter,
    InputGrounding,
    InputMode,
    LEDDriver,
    LockInAmplifier,
    Mode,
    RCFilter,
    ReferenceSource,
    instrument_attribute,
    wavelength_position,
)
from eqe.instruments.attributes import InstrumentAttribute
from tests.support.lockin import FakeLockInAmplifier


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


class RoleTests:
    """Checks role helpers and output cleanup contracts."""

    def test_lockin_defines_real_optional_properties(self, subtests):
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
        lockin = FakeLockInAmplifier()
        for name, (dtype, unit) in expected.items():
            with subtests.test(name=name):
                declaration = vars(LockInAmplifier)[name]
                assert isinstance(declaration, InstrumentAttribute)
                assert declaration.info.dtype is dtype
                assert declaration.info.unit == unit
                assert name not in LockInAmplifier.__abstractmethods__
        assert lockin.attributes["low_pass_filter"].dtype is RCFilter
        assert lockin.attributes["low_pass_filter"].writable
        for name in expected:
            with subtests.test(unsupported=name):
                assert name not in lockin.attributes
                assert not hasattr(lockin, name)
                with pytest.raises(AttributeError, match="unsupported"):
                    setattr(lockin, name, 1)
        assert "low_pass_filter" in LockInAmplifier.__abstractmethods__

    def test_inherited_optional_property_can_have_a_fixed_value(self):
        """Implement a read-only capability without duplicating role metadata."""

        class FundamentalLockInAmplifier(FakeLockInAmplifier):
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
        assert lockin.attributes["harmonic"].readable
        assert not lockin.attributes["harmonic"].writable
        with pytest.raises(AttributeError, match="read-only"):
            lockin.harmonic = 2

    def test_lockin_configuration_uses_optional_property_metadata(self):
        """Validate setup property values and reject unsupported assignments."""

        class ConfiguredLockInAmplifier(FakeLockInAmplifier):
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
        assert lockin.input_coupling is Coupling.DC
        assert lockin.harmonic == 1
        lockin.input_coupling = Coupling.AC
        lockin.input_grounding = InputGrounding.FLOATING
        lockin.harmonic = 2
        with pytest.raises(ValueError):
            lockin.harmonic = 4
        assert lockin.harmonic == 2
        with pytest.raises(AttributeError, match="unsupported"):
            lockin.reference_source = ReferenceSource.EXTERNAL
        assert lockin.ranges == 0
        assert lockin.acquisitions == 0

    def test_lockin_ranging_is_an_explicit_one_time_command(self, subtests):
        """Use ranging without common sensitivity, input-range, or reserve settings."""
        lockin = FakeLockInAmplifier()
        before = lockin.acquire()
        lockin.auto_range()
        assert lockin.ranges == 1
        assert lockin.acquisitions == 1
        assert lockin.settling_requests == [None]
        assert lockin.acquire().x == before.x
        assert lockin.ranges == 1
        for name in ("sensitivity", "input_range", "reserve_mode"):
            with subtests.test(name=name):
                assert name not in LockInAmplifier.__annotations__
                assert name not in lockin.attributes
                assert not hasattr(lockin, name)

    def test_concrete_lockin_validates_whole_filter_writes(self, subtests):
        """Validate hardware choices when assigning replaced or new configurations."""
        lockin = FakeLockInAmplifier()
        retained = lockin.low_pass_filter
        lockin.low_pass_filter = replace(retained, time_constant=0.3)
        assert retained == RCFilter(0.1, 4)
        lockin.low_pass_filter = replace(lockin.low_pass_filter, order=2)
        assert lockin.low_pass_filter == RCFilter(0.3, 2)
        for value in (RCFilter(0.2, 2), RCFilter(0.3, 5)):
            with subtests.test(value=value), pytest.raises(ValueError):
                lockin.low_pass_filter = value
        assert lockin.low_pass_filter == RCFilter(0.3, 2)
        assert lockin.acquisitions == 0

    def test_adapter_implements_settling_without_a_recommendation_property(self):
        """Allow an adapter to own settling without exposing a default multiplier."""
        lockin = FakeLockInAmplifier()
        lockin.acquire()
        lockin.acquire(settling_time_constants=2)
        lockin.acquire(settling_time_constants=0)
        assert lockin.settling_requests == [None, 2]
        assert not hasattr(lockin, "wait_to_settle")
        assert not hasattr(lockin, "recommended_settling_time_constants")
        assert lockin.acquisitions == 3
        assert lockin.ranges == 0

    def test_acquisition_is_one_independent_reading(self):
        """Return one reading without triggering autorange or extra acquisition."""
        lockin = FakeLockInAmplifier()
        reading = lockin.acquire()
        assert reading.magnitude == 5.0
        assert lockin.acquisitions == 1
        assert lockin.ranges == 0
        assert reading.auxiliary == {}

    def test_wavelength_thresholds_preserve_boundary_behavior(self, subtests):
        """Map wavelengths at and between thresholds and reject invalid thresholds."""
        thresholds = (370.0, 640.0)
        assert wavelength_position(0, thresholds) == 1
        assert wavelength_position(370, thresholds) == 1
        assert wavelength_position(371, thresholds) == 2
        assert wavelength_position(700, thresholds) == 3
        for invalid in ((370.0, 370.0), (640.0, 370.0), (float("nan"),)):
            with subtests.test(thresholds=invalid), pytest.raises(ValueError):
                wavelength_position(500, invalid)

    def test_open_circuit_is_separate_from_zero_bias(self):
        """Keep open-circuit state distinct from setting bias to zero."""
        converter = TestConverter()
        converter.bias_enabled = False
        assert converter.bias == 0.5
        converter.cleanup()
        assert converter.events[-2:] == [("bias", 0.0), ("bias_enabled", False)]
        converter.cleanup()
        assert converter.bias == 0.0
        assert not converter.bias_enabled

    def test_cleanup_attempts_open_even_if_zero_bias_fails(self):
        """Attempt to open the bias circuit even when zeroing bias fails."""
        converter = TestConverter()
        converter.fail_zero = True
        with pytest.raises(ExceptionGroup):
            converter.cleanup()
        assert not converter.bias_enabled

    def test_cleanup_skips_absent_controls_and_disables_led(self):
        """Skip absent CurrentToVoltageConverter controls and disable LED output during cleanup."""
        passive = PassiveConverter("passive", Mode.HARDWARE)
        passive.initialize()
        passive.cleanup()
        passive.cleanup()
        assert "bias_enabled" not in passive.attributes
        led = TestLED()
        led.cleanup()
        led.cleanup()
        assert not led.enabled
        TestChopper().cleanup()
