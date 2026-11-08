"""Regression checks for RC configuration, regular records, and saved samples."""

import json
import math
import tempfile
import unittest
from array import array
from dataclasses import FrozenInstanceError, asdict, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, cast

from eqe.instruments import LockInAcquisition, RCFilter
from tests.support.lockin import FakeLockInAmplifier


class FilterTests(unittest.TestCase):
    """Validate immutable RC values and explicit adapter updates."""

    def test_filter_field_units_are_discoverable(self):
        """Expose seconds through field metadata and leave order dimensionless."""
        metadata = {item.name: item.metadata for item in fields(RCFilter)}
        self.assertEqual(metadata["time_constant"]["unit"], "s")
        self.assertNotIn("unit", metadata["order"])

    def test_standalone_values_and_known_rc_response(self):
        """Match single-stage cutoff and four-stage bandwidth analytically."""
        settings = RCFilter(0.1, 1)
        self.assertTrue(is_dataclass(settings))
        self.assertAlmostEqual(settings.bandwidth_3db, 1 / (2 * math.pi * 0.1))
        self.assertAlmostEqual(
            settings.attenuation(settings.bandwidth_3db), 10 * math.log10(2)
        )
        settings = replace(settings, order=4)
        self.assertAlmostEqual(
            settings.bandwidth_3db, math.sqrt(2**0.25 - 1) / (2 * math.pi * 0.1)
        )
        self.assertEqual(settings.attenuation(0), 0)
        for invalid in (True, "0.1"):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                RCFilter(cast(Any, invalid), 1)
        for invalid in (0, -1, math.inf, math.nan):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                replace(settings, time_constant=invalid)
        for invalid in (True, 1.5):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                replace(settings, order=cast(Any, invalid))
        with self.assertRaises(ValueError):
            replace(settings, order=0)

    def test_rc_noise_bandwidth_matches_known_stage_values(self):
        """Match one-sided RC integrals independently of the 3 dB bandwidth."""
        for order, coefficient in (
            (1, 1 / 4),
            (2, 1 / 8),
            (3, 3 / 32),
            (4, 5 / 64),
            (5, 35 / 512),
        ):
            with self.subTest(order=order):
                self.assertAlmostEqual(
                    RCFilter(0.1, order).equivalent_noise_bandwidth, coefficient / 0.1
                )
                self.assertAlmostEqual(
                    RCFilter(0.2, order).equivalent_noise_bandwidth, coefficient / 0.2
                )

    def test_filter_validation_happens_only_on_assignment(self):
        """Keep generic construction separate from instrument-specific validation."""
        lockin = FakeLockInAmplifier()
        unsupported = RCFilter(0.2, 2)
        self.assertEqual(lockin.low_pass_filter, RCFilter(0.1, 4))
        with self.assertRaisesRegex(ValueError, "Unsupported RC"):
            lockin.low_pass_filter = unsupported
        with self.assertRaises(TypeError):
            setattr(
                lockin,
                "low_pass_filter",
                {"type": "rc", "time_constant": 0.3, "order": 2},
            )
        self.assertEqual(lockin.low_pass_filter, RCFilter(0.1, 4))
        lockin.low_pass_filter = RCFilter(0.3, 2)
        self.assertEqual(lockin.low_pass_filter, RCFilter(0.3, 2))
        self.assertEqual(lockin.acquisitions, 0)

    def test_immutable_values_and_replace_do_not_write_until_assigned(self):
        """Keep retained values stable and reject nested assignment explicitly."""
        lockin = FakeLockInAmplifier()
        original = lockin.low_pass_filter
        changed = replace(original, time_constant=0.3)
        self.assertEqual(lockin.low_pass_filter, original)
        self.assertEqual(asdict(original), {"time_constant": 0.1, "order": 4})
        with self.assertRaises(FrozenInstanceError):
            setattr(original, "time_constant", 0.3)
        with self.assertRaises(FrozenInstanceError):
            setattr(original, "order", 2)
        lockin.low_pass_filter = changed
        self.assertEqual(lockin.low_pass_filter, RCFilter(0.3, 4))
        self.assertEqual(original, RCFilter(0.1, 4))

    def test_failed_write_does_not_update_cached_configuration(self):
        """Propagate hardware failures without reporting the requested value as applied."""

        class FailingLockInAmplifier(FakeLockInAmplifier):
            """Fake instrument rejecting all filter writes at the transport layer."""

            @FakeLockInAmplifier.low_pass_filter.setter
            def low_pass_filter(self, value: RCFilter) -> None:
                """Simulate an I/O failure before applying the requested settings.

                Parameters
                ----------
                value : RCFilter
                    Requested configuration, intentionally not applied.
                """
                raise OSError("write failed")

        lockin = FailingLockInAmplifier()
        with self.assertRaises(OSError):
            lockin.low_pass_filter = RCFilter(0.3, 2)
        self.assertEqual(lockin.low_pass_filter, RCFilter(0.1, 4))


class AcquisitionTests(unittest.TestCase):
    """Check shared rate selection, vector averaging, and portable full records."""

    def test_acquisition_uses_explicitly_selected_rate(self):
        """Preserve the selected rate for every timed record without automatic changes."""
        lockin = FakeLockInAmplifier()
        for duration, rate, count in (
            (2, 512, 1024),
            (30, 512, 15360),
            (60, 256, 15360),
        ):
            with self.subTest(duration=duration):
                lockin.sample_rate = rate
                result = lockin.acquire(duration=duration)
                self.assertEqual(result.sample_rate, rate)
                self.assertEqual(len(result.x), count)
                self.assertAlmostEqual(result.duration, duration)
                self.assertEqual(result.requested_duration, duration)
                self.assertEqual(result.time[0], 0)
                self.assertAlmostEqual(result.time[-1], (count - 1) / rate)
                self.assertTrue(result.timestamps_inferred)
                self.assertIsInstance(result.x, array)
                self.assertEqual(result.low_pass_filter, RCFilter(0.1, 4))
                self.assertIsNotNone(result.started_at)
                attenuation = result.nyquist_attenuation_db
                assert attenuation is not None
                self.assertGreater(attenuation, 0)
        self.assertEqual(lockin.ranges, 0)
        self.assertEqual(lockin.settling_requests, [None, None, None])

    def test_unsupported_sample_rate_does_not_change_current_setting(self):
        """Reject invalid rates on assignment and preserve the actual selected value."""
        lockin = FakeLockInAmplifier()
        lockin.sample_rate = 128
        for value in (0, -1, 100, math.inf, math.nan):
            with self.subTest(rate=value), self.assertRaises(ValueError):
                lockin.sample_rate = value
        with self.assertRaises(TypeError):
            setattr(lockin, "sample_rate", True)
        self.assertEqual(lockin.sample_rate, 128)
        record = lockin.acquire(2)
        self.assertEqual(record.sample_rate, 128)
        self.assertEqual(len(record.x), 256)
        self.assertEqual(lockin.sample_rate, 128)

    def test_hardware_and_configured_capacities_are_fixed_construction_values(self):
        """Apply the tighter ceiling and require configuration for streaming."""
        for hardware, configured, expected in (
            (16383, None, 16383),
            (16383, 1000, 1000),
            (16383, 20000, 16383),
            (None, 1000, 1000),
        ):
            with self.subTest(hardware=hardware, configured=configured):
                lockin = FakeLockInAmplifier(
                    hardware_buffer_capacity=hardware, max_record_samples=configured
                )
                self.assertEqual(lockin.hardware_buffer_capacity, hardware)
                self.assertEqual(lockin.max_record_samples, configured)
                self.assertEqual(lockin.buffer_capacity, expected)
                for name in (
                    "hardware_buffer_capacity",
                    "max_record_samples",
                    "buffer_capacity",
                ):
                    with self.assertRaises(AttributeError):
                        setattr(lockin, name, 2000)
        with self.assertRaisesRegex(ValueError, "Streaming adapters require"):
            FakeLockInAmplifier(hardware_buffer_capacity=None)
        for field in ("hardware_buffer_capacity", "max_record_samples"):
            for value in (0, -1):
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaises(ValueError),
                ):
                    FakeLockInAmplifier(**{field: value})
            for value in (True, 1.5, "1000"):
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaises(TypeError),
                ):
                    FakeLockInAmplifier(**{field: value})

    def test_streaming_ceiling_is_a_full_record_limit_not_an_intermediate_buffer(self):
        """Allow finite streaming records without inventing hardware capacity."""
        lockin = FakeLockInAmplifier(
            hardware_buffer_capacity=None, max_record_samples=256
        )
        lockin.sample_rate = 128
        record = lockin.acquire(2)
        self.assertEqual(len(record.x), 256)
        self.assertIsNone(record.settings["hardware_buffer_capacity"])
        self.assertEqual(record.settings["max_record_samples"], 256)
        self.assertEqual(record.settings["buffer_capacity"], 256)
        with self.assertRaisesRegex(ValueError, "exceeds capacity"):
            lockin.acquire(2 + 1 / 128)
        self.assertEqual(lockin.sample_rate, 128)
        self.assertEqual(lockin.acquisitions, 1)
        self.assertEqual(lockin.settling_requests, [None])

    def test_rate_changes_during_settling_or_sampling_are_rejected(self):
        """Do not return a record labeled with a superseded selected rate."""

        class ChangingRateDuringSettling(FakeLockInAmplifier):
            """Fake front-panel rate change while waiting for settling."""

            def _wait_to_settle(self, time_constants=None):
                """Simulate an external rate change instead of waiting.

                Parameters
                ----------
                time_constants : float or None, optional
                    Requested settling override, unused by the fake.
                """
                self._sample_rate = 128

        lockin = ChangingRateDuringSettling()
        with self.assertRaisesRegex(RuntimeError, "while settling"):
            lockin.acquire(0.01)
        self.assertEqual(lockin.acquisitions, 0)

        class ChangingRateDuringRead(FakeLockInAmplifier):
            """Fake external rate change while the record is being collected."""

            def _read_samples(self, sample_count, sample_rate):
                """Collect fake samples then change the native rate.

                Parameters
                ----------
                sample_count : int
                    Requested pairs.
                sample_rate : float or None
                    Selected rate or None for a snapshot.

                Returns
                -------
                LockInAcquisition
                    Fake record collected at the old rate.
                """
                record = super()._read_samples(sample_count, sample_rate)
                self._sample_rate = 128
                return record

        with self.assertRaisesRegex(RuntimeError, "during acquisition"):
            ChangingRateDuringRead().acquire(0.01)

    def test_fractional_duration_and_single_sample_modes(self):
        """Round up timed samples and preserve the distinction from snapshots."""
        lockin = FakeLockInAmplifier()
        timed = lockin.acquire(duration=0.002)
        self.assertEqual(len(timed.x), 2)
        self.assertEqual(timed.duration, 2 / 512)
        one = lockin.acquire(duration=0.001)
        self.assertEqual(len(one.x), 1)
        self.assertEqual(one.sample_rate, 512)
        snapshot = lockin.acquire()
        self.assertEqual(len(snapshot.x), 1)
        self.assertIsNone(snapshot.sample_rate)
        self.assertIsNone(snapshot.requested_duration)
        self.assertIsNone(snapshot.nyquist_attenuation_db)
        self.assertEqual(snapshot.duration, 0)

    def test_invalid_duration_and_capacity_fail_before_sampling(self):
        """Reject invalid requests rather than truncating or switching modes."""
        lockin = FakeLockInAmplifier()
        for value in (0, -1, math.nan, math.inf, 300000):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lockin.acquire(value)
        for value in (False, "2"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                lockin.acquire(cast(Any, value))
        self.assertEqual(lockin.acquisitions, 0)

    def test_exact_capacity_and_overflow_boundary(self):
        """Accept a full one-shot buffer without wrapping or losing oldest data."""
        lockin = FakeLockInAmplifier()
        duration = lockin.buffer_capacity / 512
        self.assertEqual(len(lockin.acquire(duration).x), 16383)
        with self.assertRaisesRegex(ValueError, "exceeds capacity"):
            lockin.acquire(duration + 1 / 512)
        self.assertEqual(lockin.sample_rate, 512)
        lockin.sample_rate = 256
        self.assertEqual(lockin.acquire(duration + 1 / 512).sample_rate, 256)

    def test_incomplete_or_wrong_rate_record_is_rejected(self):
        """Do not treat a partial hardware record as a successful acquisition."""

        class IncompleteLockInAmplifier(FakeLockInAmplifier):
            """Fake driver returning only a snapshot for every request."""

            def _read_samples(self, sample_count, sample_rate):
                """Ignore requested timing and return one pair.

                Parameters
                ----------
                sample_count : int
                    Ignored requested count.
                sample_rate : float or None
                    Ignored requested rate.

                Returns
                -------
                LockInAcquisition
                    Deliberately incorrect snapshot.
                """
                return LockInAcquisition([3], [4], [0])

        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            IncompleteLockInAmplifier().acquire(1)

    def test_configuration_change_during_recording_is_rejected(self):
        """Do not label samples with a filter that changed partway through."""

        class ChangingLockInAmplifier(FakeLockInAmplifier):
            """Fake instrument whose filter changes during sample collection."""

            def _read_samples(self, sample_count, sample_rate):
                """Return samples after simulating an unexpected filter change.

                Parameters
                ----------
                sample_count : int
                    Requested pair count.
                sample_rate : float or None
                    Requested rate in samples/s.

                Returns
                -------
                LockInAcquisition
                    Complete record whose settings are inconsistent.
                """
                result = super()._read_samples(sample_count, sample_rate)
                self.low_pass_filter = replace(self.low_pass_filter, order=2)
                return result

        with self.assertRaisesRegex(RuntimeError, "changed during"):
            ChangingLockInAmplifier().acquire(0.01)

    def test_vector_average_and_owned_samples(self):
        """Calculate R after averaging X/Y, with independent input storage."""
        x, y = [3.0, -3.0], [4.0, -4.0]
        result = LockInAcquisition(x, y, [0, 0.1], sample_rate=10)
        x[0] = 100
        self.assertEqual(result.x[0], 3)
        self.assertEqual(result.mean_x, 0)
        self.assertEqual(result.mean_y, 0)
        self.assertEqual(result.magnitude, 0)
        self.assertTrue(math.isnan(result.phase))
        snapshot = LockInAcquisition([3], [4], [0])
        self.assertEqual(snapshot.magnitude, 5)
        self.assertAlmostEqual(snapshot.phase, math.degrees(math.atan2(4, 3)))

    def test_bad_samples_and_missing_timestamps_are_rejected(self):
        """Reject nonfinite, mismatched, irregular, and out-of-order records."""
        for x, y, times in (
            ([], [], []),
            ([1, 2], [1], [0, 0.1]),
            ([math.nan, 2], [1, 2], [0, 0.1]),
            ([1, 2], [1, 2], [0, 0.2]),
            ([1, 2], [1, 2], [0.1, 0]),
        ):
            with self.subTest(x=x, time=times), self.assertRaises(ValueError):
                LockInAcquisition(x, y, times, sample_rate=10)

    def test_alias_diagnostics_fold_into_dc_to_nyquist(self):
        """Calculate 2f aliases from actual rates, including noninteger frequencies."""
        for detection, expected in (
            (256, 0),
            (257, 2),
            (288, 64),
            (320, 0),
            (256.125, 0.25),
        ):
            with self.subTest(detection=detection):
                result = LockInAcquisition(
                    [3, 3],
                    [4, 4],
                    [0, 1 / 128],
                    sample_rate=128,
                    low_pass_filter=RCFilter(0.1, 2),
                    detection_frequency=detection,
                )
                self.assertEqual(result.nyquist_frequency, 64)
                self.assertEqual(result.twice_detection_alias_frequency, expected)
                bandwidth = result.equivalent_noise_bandwidth
                attenuation = result.twice_detection_attenuation_db
                assert bandwidth is not None and attenuation is not None
                self.assertAlmostEqual(bandwidth, 1.25)
                self.assertAlmostEqual(
                    attenuation,
                    20 * math.log10(1 + (2 * math.pi * 2 * detection * 0.1) ** 2),
                )

    def test_unavailable_diagnostics_do_not_assume_fundamental_detection(self):
        """Keep unknown detection/filter values and snapshots distinguishable."""
        record = LockInAcquisition(
            [3, 3], [4, 4], [0, 1 / 128], sample_rate=128, reference_frequency=256
        )
        self.assertIsNone(record.equivalent_noise_bandwidth)
        self.assertIsNone(record.twice_detection_alias_frequency)
        self.assertIsNone(record.twice_detection_attenuation_db)
        snapshot = LockInAcquisition(
            [3], [4], [0], low_pass_filter=RCFilter(0.1, 2), detection_frequency=256
        )
        self.assertIsNone(snapshot.nyquist_frequency)
        self.assertIsNone(snapshot.twice_detection_alias_frequency)
        self.assertEqual(snapshot.equivalent_noise_bandwidth, 1.25)
        self.assertIsNotNone(snapshot.twice_detection_attenuation_db)
        for invalid in (0, -1, math.nan, math.inf):
            with self.subTest(frequency=invalid), self.assertRaises(ValueError):
                LockInAcquisition([3], [4], [0], detection_frequency=invalid)
        with self.assertRaises(TypeError):
            LockInAcquisition([3], [4], [0], detection_frequency=True)

    def test_acquire_uses_known_harmonic_for_detection_frequency(self):
        """Use measured reference times harmonic, or retain an explicit native value."""

        class HarmonicLockInAmplifier(FakeLockInAmplifier):
            """Fake using third-harmonic detection of its 80 Hz reference."""

            @FakeLockInAmplifier.harmonic.getter
            def harmonic(self) -> int:
                """Read the known detection harmonic.

                Returns
                -------
                int
                    Three, multiplying the measured reference frequency.
                """
                return 3

        record = HarmonicLockInAmplifier().acquire(0.01)
        self.assertEqual(record.reference_frequency, 80)
        self.assertEqual(record.detection_frequency, 240)
        self.assertEqual(record.twice_detection_alias_frequency, 32)
        self.assertIsNone(FakeLockInAmplifier().acquire(0.01).detection_frequency)

        class NativeDetectionLockInAmplifier(HarmonicLockInAmplifier):
            """Fake supplying an explicit native demodulation frequency."""

            def _read_samples(self, sample_count, sample_rate):
                """Add the native detection frequency to the fake samples.

                Parameters
                ----------
                sample_count : int
                    Requested number of pairs.
                sample_rate : float or None
                    Actual samples/s or None for a snapshot.

                Returns
                -------
                LockInAcquisition
                    Complete record with a native detection frequency.
                """
                return replace(
                    super()._read_samples(sample_count, sample_rate),
                    detection_frequency=250,
                )

        native = NativeDetectionLockInAmplifier().acquire(0.01)
        self.assertEqual(native.detection_frequency, 250)
        self.assertEqual(native.twice_detection_alias_frequency, 12)

    def test_json_retains_full_samples_and_experiment_context(self):
        """Keep raw samples and settings available for independent offline analysis."""
        lockin = FakeLockInAmplifier()
        result = lockin.acquire(0.01)
        lockin.low_pass_filter = replace(lockin.low_pass_filter, time_constant=0.3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "point.json"
            result.save(path, metadata={"wavelength_nm": 450, "dut": "cell_1"})
            data = json.loads(path.read_text())
            self.assertEqual(data["x"], list(result.x))
            self.assertEqual(data["y"], list(result.y))
            self.assertEqual(data["time"], list(result.time))
            self.assertEqual(data["low_pass_filter"]["time_constant"], 0.1)
            self.assertEqual(data["metadata"]["wavelength_nm"], 450)
            self.assertEqual(data["sample_rate"], 512)
            self.assertEqual(data["format_version"], 1)
            self.assertEqual(
                data["equivalent_noise_bandwidth"], result.equivalent_noise_bandwidth
            )
            self.assertEqual(data["nyquist_frequency"], 256)
            self.assertIsNone(data["detection_frequency"])
            self.assertIsNone(data["twice_detection_alias_frequency"])
            self.assertEqual(data["units"]["equivalent_noise_bandwidth"], "Hz")
            known = replace(result, detection_frequency=257)
            known_path = Path(directory) / "known.json"
            known.save(known_path)
            known_data = json.loads(known_path.read_text())
            self.assertEqual(known_data["twice_detection_alias_frequency"], 2)
            self.assertEqual(
                known_data["twice_detection_attenuation_db"],
                known.twice_detection_attenuation_db,
            )
            with self.assertRaises(FileExistsError):
                result.save(path)
            invalid = Path(directory) / "invalid.json"
            with self.assertRaises(ValueError):
                result.save(invalid, metadata={"value": math.nan})
            self.assertFalse(invalid.exists())
