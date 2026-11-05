"""Regression checks for RC configuration, regular records, and saved samples."""

import json
import math
import tempfile
import unittest
from array import array
from dataclasses import FrozenInstanceError, asdict, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, cast

from test_roles import TestLockIn

from eqe.instruments import LockInAcquisition, RCFilter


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

    def test_filter_validation_happens_only_on_assignment(self):
        """Keep generic construction separate from instrument-specific validation."""
        lockin = TestLockIn()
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
        lockin = TestLockIn()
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

        class FailingLockIn(TestLockIn):
            """Fake instrument rejecting all filter writes at the transport layer."""

            @TestLockIn.low_pass_filter.setter
            def low_pass_filter(self, value: RCFilter) -> None:
                """Simulate an I/O failure before applying the requested settings.

                Parameters
                ----------
                value : RCFilter
                    Requested configuration, intentionally not applied.
                """
                raise OSError("write failed")

        lockin = FailingLockIn()
        with self.assertRaises(OSError):
            lockin.low_pass_filter = RCFilter(0.3, 2)
        self.assertEqual(lockin.low_pass_filter, RCFilter(0.1, 4))


class AcquisitionTests(unittest.TestCase):
    """Check shared rate selection, vector averaging, and portable full records."""

    def test_rate_selection_uses_highest_fitting_rate(self):
        """Use native maximum for short records and lower rates for longer ones."""
        lockin = TestLockIn()
        for duration, rate, count in (
            (2, 512, 1024),
            (30, 512, 15360),
            (60, 256, 15360),
        ):
            with self.subTest(duration=duration):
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
        self.assertEqual(lockin.settling_requests, [])

    def test_fractional_duration_and_single_sample_modes(self):
        """Round up timed samples and preserve the distinction from snapshots."""
        lockin = TestLockIn()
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
        lockin = TestLockIn()
        for value in (0, -1, math.nan, math.inf, 300000):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lockin.acquire(value)
        for value in (False, "2"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                lockin.acquire(cast(Any, value))
        self.assertEqual(lockin.acquisitions, 0)

    def test_exact_capacity_and_overflow_boundary(self):
        """Accept a full one-shot buffer without wrapping or losing oldest data."""
        lockin = TestLockIn()
        duration = lockin.buffer_capacity / 512
        self.assertEqual(len(lockin.acquire(duration).x), 16383)
        self.assertEqual(lockin.acquire(duration + 1 / 512).sample_rate, 256)

    def test_incomplete_or_wrong_rate_record_is_rejected(self):
        """Do not treat a partial hardware record as a successful acquisition."""

        class IncompleteLockIn(TestLockIn):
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
            IncompleteLockIn().acquire(1)

    def test_configuration_change_during_recording_is_rejected(self):
        """Do not label samples with a filter that changed partway through."""

        class ChangingLockIn(TestLockIn):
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
            ChangingLockIn().acquire(0.01)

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

    def test_json_retains_full_samples_and_experiment_context(self):
        """Keep raw samples and settings available for independent offline analysis."""
        lockin = TestLockIn()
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
            with self.assertRaises(FileExistsError):
                result.save(path)
            invalid = Path(directory) / "invalid.json"
            with self.assertRaises(ValueError):
                result.save(invalid, metadata={"value": math.nan})
            self.assertFalse(invalid.exists())
