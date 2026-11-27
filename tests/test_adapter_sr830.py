"""Hardware-free tests for the SR830 lock-in adapter."""

import sys
import unittest
from enum import IntEnum, IntFlag
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

from eqe.instruments.adapters.common import DriverResource
from eqe.instruments.adapters.sr830 import SR830LockInAmplifier
from eqe.instruments.config import Mode
from eqe.instruments.filters import RCFilter

if TYPE_CHECKING:
    from sr830 import SR830


class FakeTimeConstant(IntEnum):
    """Provide deliberately sparse native time-constant codes."""

    SHORT = 11
    MEDIUM = 27
    LONG = 42
    VERY_LONG = 63
    ONE_SECOND = 84

    @property
    def seconds(self) -> float:
        """Return the physical time constant represented by this code."""
        return {
            FakeTimeConstant.SHORT: 30e-6,
            FakeTimeConstant.MEDIUM: 0.1,
            FakeTimeConstant.LONG: 0.3,
            FakeTimeConstant.VERY_LONG: 3.0,
            FakeTimeConstant.ONE_SECOND: 1.0,
        }[self]


class FakeSampleRate(IntEnum):
    """Provide sparse periodic rates and trigger mode."""

    ONE = 2
    FOUR = 9
    EIGHT = 18
    TRIGGER = 31

    @property
    def hertz(self) -> float | None:
        """Return samples per second, or None for trigger mode."""
        return {
            FakeSampleRate.ONE: 1.0,
            FakeSampleRate.FOUR: 4.0,
            FakeSampleRate.EIGHT: 8.0,
            FakeSampleRate.TRIGGER: None,
        }[self]


class FakeLowPassFilterSlope(IntEnum):
    """Provide sparse native low-pass slope codes."""

    DB6 = 5
    DB12 = 14
    DB18 = 26
    DB24 = 39

    @property
    def decibels_per_octave(self) -> int:
        """Return the physical attenuation slope."""
        return {
            FakeLowPassFilterSlope.DB6: 6,
            FakeLowPassFilterSlope.DB12: 12,
            FakeLowPassFilterSlope.DB18: 18,
            FakeLowPassFilterSlope.DB24: 24,
        }[self]


class FakeLiaStatusFlag(IntFlag):
    """Expose native LIAS fault masks to the adapter fake."""

    INPUT_OVERLOAD = 1 << 0
    FILTER_OVERLOAD = 1 << 1
    OUTPUT_OVERLOAD = 1 << 2
    REFERENCE_UNLOCK = 1 << 3


class FakeReferenceTrigger(IntEnum):
    """Provide native external-reference edge choices."""

    ZERO_CROSSING = 0
    TTL_RISING_EDGE = 1
    TTL_FALLING_EDGE = 2


class FakeLineNotchFilter(IntEnum):
    """Provide native line-notch filter choices."""

    OFF = 0
    LINE = 1
    SECOND_HARMONIC = 2
    BOTH = 3


class FakeSensitivity(IntEnum):
    """Provide sparse native sensitivity codes with physical full scales."""

    TENTH = 3
    FIFTH = 12
    TWO_TENTHS = 28
    UNIT = 47

    @property
    def multiplier(self) -> float:
        """Return the physical full-scale multiplier represented by this code."""
        return {
            FakeSensitivity.TENTH: 0.1,
            FakeSensitivity.FIFTH: 0.5,
            FakeSensitivity.TWO_TENTHS: 0.2,
            FakeSensitivity.UNIT: 1.0,
        }[self]


FAKE_SETTINGS = SimpleNamespace(
    TimeConstant=FakeTimeConstant,
    SampleRate=FakeSampleRate,
    LowPassFilterSlope=FakeLowPassFilterSlope,
    LiaStatusFlag=FakeLiaStatusFlag,
    ReferenceTrigger=FakeReferenceTrigger,
    LineNotchFilter=FakeLineNotchFilter,
    Sensitivity=FakeSensitivity,
)


class FakeSR830:
    """Record native SR830 property and action calls."""

    def __init__(self) -> None:
        """Initialize native settings and empty trace state."""
        self.calls: list[tuple[object, ...]] = []
        self.time_constant = int(FakeTimeConstant.MEDIUM)
        self.lowpass_filter_slope = int(FakeLowPassFilterSlope.DB24)
        self.sample_rate = int(FakeSampleRate.ONE)
        self.input_configuration = 0
        self.input_coupling = 0
        self.input_shield_grounding = 0
        self.reference_source = 1
        self.harmonic = 1
        self.buffer_capacity = 97
        self.harmonic_limits = (1, 123)
        self.synchronous_filter_active: bool | None = False
        self.auto_gain_available = True
        self.auto_gain_error: Exception | None = None
        self.sync_filter_status = 0
        self.reference_frequency = 100.0
        self.sensitivity = 6
        self.sensitivity_sequence: list[float] = []
        self.reserve_mode = 0
        self.reference_phase_shift = 12.0
        self.reference_trigger = 1
        self.line_notch_filter_status = 0
        self._lia_status = 0
        self.lia_status_sequence: list[int] = []
        self.data_transfer_mode = 1
        self.trigger_start_mode = 1
        self.end_of_buffer_mode = 1
        self.display_calls: list[tuple[int, int, int]] = []
        self.offset_calls: list[tuple[int, float, int]] = []
        self.buffer_count = 0
        self.buffer_size_reads = 0
        self.fail_status = False
        self.fail_buffer_read = False
        self.connected = False
        self.aux_values = (0.1, 0.2, 0.3, 0.4)

    @property
    def lia_status(self) -> int:
        """Return the next latched fake status, retaining the final value."""
        if self.lia_status_sequence:
            self._lia_status = self.lia_status_sequence.pop(0)
        return self._lia_status

    @lia_status.setter
    def lia_status(self, value: int) -> None:
        """Set the persistent fake status value."""
        self._lia_status = value

    def __setattr__(self, name: str, value: object) -> None:
        """Record native setting writes after the call log is available."""
        object.__setattr__(self, name, value)
        if name in {
            "time_constant",
            "lowpass_filter_slope",
            "sample_rate",
            "sensitivity",
            "reserve_mode",
            "sync_filter_status",
        } and hasattr(self, "calls"):
            self.calls.append((name, value))

    def connect(self, resource_name: str, **options: object) -> None:
        """Record resource connection without using hardware."""
        self.calls.append(("connect", resource_name, options))
        self.connected = True

    def disconnect(self) -> None:
        """Record resource disconnection."""
        self.calls.append(("disconnect",))
        self.connected = False

    def wait_for_settling(self, *, time_constants: float | None = None) -> None:
        """Record an adapter settling request."""
        self.calls.append(("settle", time_constants))

    def measure_multiple(self, parameters: tuple[int, ...]) -> tuple[float, float]:
        """Return a coherent fake X/Y snapshot."""
        self.calls.append(("snapshot", parameters))
        if self.sensitivity_sequence:
            magnitude = self.sensitivity_sequence.pop(0)
            return magnitude, 0.0
        return 1.25, -2.5

    def get_aux_in(self, channel: int) -> float:
        """Return one current auxiliary input reading."""
        self.calls.append(("aux", channel))
        return self.aux_values[channel - 1]

    def pause(self) -> None:
        """Record a storage pause."""
        self.calls.append(("pause",))

    def reset_data_buffers(self) -> None:
        """Clear fake stale samples."""
        self.calls.append(("clear",))
        self.buffer_size_reads = 0

    def set_display(self, parameter: int, display: int, trace: int) -> None:
        """Record trace display configuration."""
        self.display_calls.append((parameter, display, trace))
        self.calls.append(("display", parameter, display, trace))

    def set_output_offset_expand(
        self, parameter: int, offset: float, expand: int
    ) -> None:
        """Record display scaling configuration."""
        self.offset_calls.append((parameter, offset, expand))
        self.calls.append(("offset", parameter, offset, expand))

    def start(self) -> None:
        """Start storage and record the action."""
        self.calls.append(("start",))

    @property
    def buffer_size(self) -> int:
        """Return the configured number of acquired fake samples."""
        self.buffer_size_reads += 1
        return self.buffer_count

    def get_ascii_buffer_data(
        self, channel: int, start_bin: int, bins: int
    ) -> tuple[float, ...]:
        """Return requested channel samples or raise a simulated transfer error."""
        self.calls.append(("read_buffer", channel, start_bin, bins))
        if self.fail_buffer_read:
            raise OSError("simulated transfer failure")
        base = 10.0 * channel
        return tuple(base + index for index in range(bins))

    def auto_gain(self, *, timeout: float = 300) -> None:
        """Record a native auto-gain request and emulate native wait errors.

        Parameters
        ----------
        timeout : float, optional
            Simulated positive completion budget in seconds.
        """
        self.calls.append(("auto_gain",) if timeout == 300 else ("auto_gain", timeout))
        if not self.auto_gain_available:
            raise RuntimeError("native auto gain unavailable")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if self.auto_gain_error is not None:
            raise self.auto_gain_error

    def auto_reserve(self, *, timeout: float = 300) -> None:
        """Record native auto-reserve requests and emulate timeout validation."""
        self.calls.append(
            ("auto_reserve",) if timeout == 300 else ("auto_reserve", timeout)
        )
        if timeout <= 0:
            raise ValueError("timeout must be positive")

    def wait_until_ready(self) -> None:
        """Record completion waiting."""
        self.calls.append(("wait_ready",))


class SR830AdapterTests(unittest.TestCase):
    """Verify native property mappings and fresh acquisition behavior."""

    def setUp(self) -> None:
        """Connect a fake native driver through the shared resource wrapper."""
        package_patch = patch.dict(
            sys.modules,
            {"sr830": SimpleNamespace(InstrumentError=RuntimeError)},
        )
        package_patch.start()
        self.addCleanup(package_patch.stop)
        settings_patch = patch(
            "eqe.instruments.adapters.sr830._settings", return_value=FAKE_SETTINGS
        )
        settings_patch.start()
        self.addCleanup(settings_patch.stop)
        self.driver = FakeSR830()
        self.resource = DriverResource(
            "GPIB0::8::INSTR", driver_factory=lambda: self.driver
        )
        self.lockin = SR830LockInAmplifier(
            "lia", cast(DriverResource["SR830"], self.resource)
        )
        self.resource.connect()
        self.lockin.initialize()
        self.driver.calls.clear()

    def tearDown(self) -> None:
        """Disconnect the borrowed driver resource."""
        self.resource.disconnect()

    def test_filter_and_sample_rate_map_public_enum_values(self) -> None:
        """Map physical settings through public enums with sparse native codes."""
        self.lockin.low_pass_filter = RCFilter(0.1, 2)
        self.assertEqual(
            self.driver.calls,
            [
                ("time_constant", int(FakeTimeConstant.MEDIUM)),
                ("lowpass_filter_slope", int(FakeLowPassFilterSlope.DB12)),
            ],
        )
        self.assertEqual(self.lockin.low_pass_filter, RCFilter(0.1, 2))

        self.lockin.sample_rate = 8.0
        self.assertEqual(self.driver.sample_rate, int(FakeSampleRate.EIGHT))
        self.assertEqual(self.lockin.sample_rate, 8.0)

        self.lockin.low_pass_filter = RCFilter(0.3, 2)
        self.assertEqual(self.driver.time_constant, int(FakeTimeConstant.LONG))
        self.assertEqual(self.lockin.low_pass_filter, RCFilter(0.3, 2))

    def test_invalid_filter_is_rejected_before_any_native_write(self) -> None:
        """Reject unsupported filter values before touching native settings."""
        with self.assertRaises(ValueError):
            self.lockin.low_pass_filter = RCFilter(0.2, 2)
        self.assertEqual(self.driver.calls, [])

    def test_filter_accepts_float_rounding_and_rejects_unsupported_values(self) -> None:
        """Match close physical settings and reject unsupported slopes before writes."""
        self.lockin.low_pass_filter = RCFilter(30e-6 + 1e-18, 1)
        self.assertEqual(self.driver.time_constant, int(FakeTimeConstant.SHORT))
        self.driver.calls.clear()
        with self.assertRaises(ValueError):
            self.lockin.low_pass_filter = RCFilter(0.1, 5)
        self.assertEqual(self.driver.calls, [])

    def test_sample_rate_choices_exclude_trigger_mode_and_validate_before_write(
        self,
    ) -> None:
        """Expose periodic choices and reject trigger selection and invalid writes."""
        self.assertEqual(self.lockin.sample_rates, (1.0, 4.0, 8.0))
        self.assertEqual(self.lockin.attributes["sample_rate"].choices, (1.0, 4.0, 8.0))
        self.driver.sample_rate = int(FakeSampleRate.TRIGGER)
        with self.assertRaisesRegex(ValueError, "periodic"):
            _ = self.lockin.sample_rate
        self.driver.calls.clear()
        with self.assertRaises(ValueError):
            self.lockin.sample_rate = 2.0
        self.assertEqual(self.driver.calls, [])

    def test_native_enum_settings_are_discoverable_and_writable(self) -> None:
        """Expose native enum names and delegate valid setting changes."""
        self.lockin.initialize()
        self.assertEqual(
            self.lockin.attributes["reference_trigger"].choices,
            tuple(item.name for item in FakeReferenceTrigger),
        )
        self.assertEqual(
            self.lockin.attributes["line_notch_filter"].choices,
            tuple(item.name for item in FakeLineNotchFilter),
        )
        self.lockin.reference_trigger = "TTL_FALLING_EDGE"
        self.lockin.line_notch_filter = "BOTH"
        self.assertEqual(self.lockin.reference_trigger, "TTL_FALLING_EDGE")
        self.assertEqual(self.lockin.line_notch_filter, "BOTH")
        with self.assertRaises(ValueError):
            self.lockin.reference_trigger = "unsupported"
        with self.assertRaises(ValueError):
            self.lockin.line_notch_filter = "unsupported"

    def test_snapshot_returns_fresh_coherent_xy_pair(self) -> None:
        """A one-shot acquisition uses the native simultaneous X/Y snapshot."""
        record = self.lockin.acquire(settling_time_constants=0)
        self.assertEqual(
            self.driver.calls,
            [("snapshot", (1, 2)), ("aux", 1), ("aux", 2), ("aux", 3), ("aux", 4)],
        )
        self.assertEqual(tuple(record.x), (1.25,))
        self.assertEqual(tuple(record.y), (-2.5,))
        self.assertIsNone(record.sample_rate)
        self.assertEqual(record.settings["reference_phase_shift_degrees"], 12.0)
        self.assertEqual(record.settings["reference_trigger_code"], 1)
        self.assertEqual(record.settings["line_notch_filter_code"], 0)
        self.assertEqual(tuple(record.time), (0.0,))
        self.assertEqual(
            record.auxiliary,
            {"aux1": 0.1, "aux2": 0.2, "aux3": 0.3, "aux4": 0.4},
        )

    def test_snapshot_checks_each_native_lia_measurement_fault(self) -> None:
        """Discard old LIAS events and catch faults raised during each snapshot."""
        for flag, message in (
            (FakeLiaStatusFlag.INPUT_OVERLOAD, "Input or amplifier overload"),
            (FakeLiaStatusFlag.FILTER_OVERLOAD, "Time constant filter overload"),
            (FakeLiaStatusFlag.OUTPUT_OVERLOAD, "Output overload"),
            (FakeLiaStatusFlag.REFERENCE_UNLOCK, "Reference unlock detected"),
        ):
            with self.subTest(flag=flag):
                self.driver.calls.clear()
                self.driver.lia_status_sequence = [0, flag]
                with self.assertRaisesRegex(RuntimeError, message):
                    self.lockin.acquire(settling_time_constants=0)
                self.assertEqual(self.driver.calls[0], ("snapshot", (1, 2)))
                self.assertEqual(
                    self.driver.calls[-4:],
                    [("aux", 1), ("aux", 2), ("aux", 3), ("aux", 4)],
                )

        self.driver.calls.clear()
        self.driver.lia_status_sequence = [FakeLiaStatusFlag.INPUT_OVERLOAD, 0]
        record = self.lockin.acquire(settling_time_constants=0)
        self.assertEqual(tuple(record.x), (1.25,))
        self.assertEqual(self.driver.calls[0], ("snapshot", (1, 2)))

    def test_buffered_record_clears_starts_pauses_and_reads_exact_count(self) -> None:
        """Timed acquisition returns exact regular samples and pauses storage."""
        self.lockin.sample_rate = 4.0
        self.driver.calls.clear()
        self.driver.buffer_count = 3
        record = self.lockin.acquire(0.51, settling_time_constants=0)

        self.assertEqual(tuple(record.x), (10.0, 11.0, 12.0))
        self.assertEqual(tuple(record.y), (20.0, 21.0, 22.0))
        self.assertEqual(tuple(record.time), (0.0, 0.25, 0.5))
        self.assertEqual(record.sample_rate, 4.0)
        self.assertEqual(record.requested_duration, 0.51)
        self.assertEqual(
            [
                call
                for call in self.driver.calls
                if call[0] in {"clear", "start", "pause"}
            ],
            [("pause",), ("clear",), ("start",), ("pause",), ("pause",)],
        )
        self.assertEqual(
            [call for call in self.driver.calls if call[0] == "read_buffer"],
            [("read_buffer", 1, 0, 3), ("read_buffer", 2, 0, 3)],
        )
        self.assertEqual(self.driver.display_calls, [(1, 0, 0), (2, 0, 0)])
        self.assertEqual(self.driver.offset_calls, [(1, 0.0, 0), (2, 0.0, 0)])

    def test_capacity_limit_does_not_change_rate_or_start_storage(self) -> None:
        """Oversized records fail before clear/start and preserve selected rate."""
        limited = SR830LockInAmplifier(
            "limited",
            cast(DriverResource["SR830"], self.resource),
            max_record_samples=2,
        )
        self.lockin.sample_rate = 4.0
        self.driver.calls.clear()
        with self.assertRaisesRegex(ValueError, "exceeds capacity"):
            limited.acquire(1.0, settling_time_constants=0)
        self.assertEqual(self.driver.sample_rate, int(FakeSampleRate.FOUR))
        self.assertNotIn(("clear",), self.driver.calls)
        self.assertNotIn(("start",), self.driver.calls)

    def test_buffer_failure_still_leaves_storage_paused(self) -> None:
        """A native LIAS overload failure propagates after the finally pause."""
        self.lockin.sample_rate = 1.0
        self.driver.calls.clear()
        self.driver.buffer_count = 1
        self.driver.lia_status_sequence = [0, 1, 1]
        with self.assertRaisesRegex(RuntimeError, "Input or amplifier overload"):
            self.lockin.acquire(1.0, settling_time_constants=0)
        self.assertIn(("pause",), self.driver.calls)

    def test_buffered_acquisition_discards_stale_lia_events(self) -> None:
        """Discard setup events before collection and reject new LIAS faults."""
        self.lockin.sample_rate = 1.0
        self.driver.buffer_count = 1
        self.driver.lia_status_sequence = [FakeLiaStatusFlag.OUTPUT_OVERLOAD, 0]
        record = self.lockin.acquire(1.0, settling_time_constants=0)
        self.assertEqual(tuple(record.x), (10.0,))

        self.driver.lia_status_sequence = [0, FakeLiaStatusFlag.FILTER_OVERLOAD]
        with self.assertRaisesRegex(RuntimeError, "Time constant filter overload"):
            self.lockin.acquire(1.0, settling_time_constants=0)

    def test_sync_filter_activity_comes_from_native_driver(self) -> None:
        """Expose the driver's synchronous-filter activity report."""
        self.lockin.synchronous_filter_enabled = True
        self.driver.synchronous_filter_active = True
        self.assertTrue(self.lockin.synchronous_filter_active)
        self.driver.synchronous_filter_active = False
        self.assertFalse(self.lockin.synchronous_filter_active)
        self.driver.synchronous_filter_active = None
        with self.assertRaisesRegex(RuntimeError, "activity is unknown"):
            _ = self.lockin.synchronous_filter_active

    def test_autorange_uses_native_eligibility_and_completion_wait(
        self,
    ) -> None:
        """Native auto gain owns eligibility checks and completion waiting."""
        self.lockin.low_pass_filter = RCFilter(1.0, 1)
        self.driver.calls.clear()
        self.lockin.auto_range()
        self.assertEqual(self.driver.calls, [("auto_gain",)])

        self.driver.calls.clear()
        self.lockin.auto_range(timeout=None)
        self.assertEqual(self.driver.calls, [("auto_gain",)])

    def test_autorange_timeout_is_forwarded_and_native_errors_propagate(self) -> None:
        """Forward explicit budgets and propagate native validation/wait errors."""
        self.driver.calls.clear()
        self.lockin.auto_range(timeout=0.25)
        self.assertEqual(self.driver.calls, [("auto_gain", 0.25)])

        self.driver.calls.clear()
        with self.assertRaisesRegex(ValueError, "positive"):
            self.lockin.auto_range(timeout=0)
        self.assertEqual(self.driver.calls, [("auto_gain", 0)])

        self.driver.calls.clear()
        self.driver.auto_gain_error = TimeoutError("native wait timed out")
        with self.assertRaisesRegex(TimeoutError, "native wait timed out"):
            self.lockin.auto_range(timeout=0.5)
        self.assertEqual(self.driver.calls, [("auto_gain", 0.5)])
        self.driver.auto_gain_error = None

        self.driver.auto_gain_available = False
        self.driver.calls.clear()
        with self.assertRaisesRegex(RuntimeError, "native auto gain unavailable"):
            self.lockin.auto_range()
        self.assertEqual(self.driver.calls, [("auto_gain",)])
        self.driver.auto_gain_available = True

        self.lockin.low_pass_filter = RCFilter(3.0, 1)
        self.driver.calls.clear()
        self.lockin.auto_range()
        self.assertEqual(self.driver.calls, [("auto_gain",)])

    def test_range_mode_is_validated_and_hardware_backed(self) -> None:
        """Expose native/custom choices and reject invalid or disconnected writes."""
        self.assertEqual(self.lockin.auto_range_mode, "native")
        self.assertEqual(
            self.lockin.attributes["auto_range_mode"].choices, ("native", "custom")
        )
        self.lockin.auto_range_mode = "custom"
        self.assertEqual(self.lockin.auto_range_mode, "custom")
        with self.assertRaises(ValueError):
            self.lockin.auto_range_mode = "unknown"
        self.resource.disconnect()
        with self.assertRaises(RuntimeError):
            self.lockin.auto_range_mode = "native"
        self.resource.connect()
        self.lockin.initialize()

    def test_custom_range_uses_declared_ranges_and_settles_long_filters(self) -> None:
        """Search sparse native ranges and settle using a filter above one second."""
        self.lockin.low_pass_filter = RCFilter(3.0, 1)
        self.lockin.auto_range_mode = "custom"
        self.driver.calls.clear()
        self.driver.sensitivity_sequence = [0.05, 0.05, 0.05]
        self.driver.lia_status_sequence = [
            FakeLiaStatusFlag.OUTPUT_OVERLOAD,  # Cleared before candidate one.
            0,
            0,
            0,
        ]

        self.lockin.auto_range()

        self.assertEqual(
            [call for call in self.driver.calls if call[0] == "sensitivity"],
            [
                ("sensitivity", int(FakeSensitivity.UNIT)),
                ("sensitivity", int(FakeSensitivity.FIFTH)),
                ("sensitivity", int(FakeSensitivity.TWO_TENTHS)),
            ],
        )
        self.assertEqual(
            [call for call in self.driver.calls if call[0] == "auto_reserve"],
            [("auto_reserve",)] * 3,
        )
        self.assertEqual(
            [call for call in self.driver.calls if call[0] == "settle"],
            [("settle", None)] * 3,
        )

    def test_custom_range_accepts_weak_minimum_and_full_scale_signal(self) -> None:
        """Accept weak signals at minimum and valid signals at the largest range."""
        self.lockin.auto_range_mode = "custom"
        self.driver.sensitivity_sequence = [0.0, 0.0, 0.0, 0.0]
        self.lockin.auto_range()
        self.assertEqual(
            [call[1] for call in self.driver.calls if call[0] == "sensitivity"],
            [
                int(FakeSensitivity.UNIT),
                int(FakeSensitivity.FIFTH),
                int(FakeSensitivity.TWO_TENTHS),
                int(FakeSensitivity.TENTH),
            ],
        )
        self.driver.calls.clear()
        self.driver.sensitivity_sequence = [1.0]
        self.lockin.auto_range()
        self.assertEqual(
            [call[1] for call in self.driver.calls if call[0] == "sensitivity"],
            [int(FakeSensitivity.UNIT)],
        )

    def test_custom_range_bounds_reversal_at_conservative_known_safe_range(
        self,
    ) -> None:
        """Stop after one reversal and recheck the larger previously safe range."""
        self.lockin.auto_range_mode = "custom"
        self.driver.sensitivity_sequence = [0.1, 0.45, 0.45]
        self.lockin.auto_range()
        self.assertEqual(
            [call[1] for call in self.driver.calls if call[0] == "sensitivity"],
            [
                int(FakeSensitivity.UNIT),
                int(FakeSensitivity.FIFTH),
                int(FakeSensitivity.UNIT),
            ],
        )
        self.assertEqual(
            len([call for call in self.driver.calls if call[0] == "auto_reserve"]), 3
        )

    def test_custom_range_rejects_reference_loss_and_persistent_overload(self) -> None:
        """Propagate reference loss and fail when overload remains at max range."""
        self.lockin.auto_range_mode = "custom"
        self.driver.lia_status_sequence = [0, FakeLiaStatusFlag.REFERENCE_UNLOCK]
        with self.assertRaisesRegex(RuntimeError, "reference unlocked"):
            self.lockin.auto_range()

        self.driver.lia_status_sequence = [
            0,
            FakeLiaStatusFlag.INPUT_OVERLOAD,
            0,
            FakeLiaStatusFlag.INPUT_OVERLOAD,
            0,
            FakeLiaStatusFlag.INPUT_OVERLOAD,
            0,
            FakeLiaStatusFlag.INPUT_OVERLOAD,
        ]
        with self.assertRaisesRegex(RuntimeError, "overload persists"):
            self.lockin.auto_range()

    def test_custom_range_fails_if_reserve_changes_requested_filter(self) -> None:
        """Detect native reserve changing the requested RC filter before sampling."""
        self.lockin.auto_range_mode = "custom"

        def change_filter(*, timeout: float = 300) -> None:
            """Simulate reserve changing a requested time constant."""
            self.driver.calls.append(("auto_reserve", timeout))
            self.driver.time_constant = int(FakeTimeConstant.LONG)

        with (
            patch.object(self.driver, "auto_reserve", side_effect=change_filter),
            self.assertRaisesRegex(RuntimeError, "changed the requested RC filter"),
        ):
            self.lockin.auto_range()
        self.assertNotIn(("snapshot", (1, 2)), self.driver.calls)

    def test_custom_range_validates_explicit_timeout_before_hardware_io(self) -> None:
        """Reject nonpositive custom budgets before changing sensitivity."""
        self.lockin.auto_range_mode = "custom"
        self.driver.calls.clear()
        with self.assertRaisesRegex(ValueError, "positive"):
            self.lockin.auto_range(timeout=0)
        self.assertEqual(self.driver.calls, [])

        self.driver.sensitivity_sequence = [0.5]
        self.lockin.auto_range(timeout=5.0)
        reserve_calls = [
            call for call in self.driver.calls if call[0] == "auto_reserve"
        ]
        self.assertEqual(len(reserve_calls), 1)
        self.assertGreater(cast(float, reserve_calls[0][1]), 0)
        self.assertLessEqual(cast(float, reserve_calls[0][1]), 5.0)

    def test_adapter_construction_reads_native_capabilities_without_connecting(
        self,
    ) -> None:
        """Adapter construction reads native metadata before any connection."""
        constructed: list[FakeSR830] = []

        def make_driver() -> FakeSR830:
            """Create and record a fake driver only when the resource connects."""
            driver = FakeSR830()
            constructed.append(driver)
            return driver

        resource = DriverResource("GPIB0::8::INSTR", driver_factory=make_driver)
        with patch(
            "eqe.instruments.adapters.sr830._settings",
            return_value=FAKE_SETTINGS,
        ):
            adapter = SR830LockInAmplifier(
                "lazy", cast(DriverResource["SR830"], resource), mode=Mode.VIRTUAL
            )
        self.assertEqual(len(constructed), 1)
        self.assertFalse(resource.connected)
        self.assertEqual(adapter.hardware_buffer_capacity, 97)
        self.assertEqual(adapter.attributes["harmonic"].minimum, 1)
        self.assertEqual(adapter.attributes["harmonic"].maximum, 123)
        self.assertEqual(adapter.mode, Mode.VIRTUAL)


if __name__ == "__main__":
    unittest.main()
