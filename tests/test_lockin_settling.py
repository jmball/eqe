"""Settling order and optional synchronous-filter acquisition provenance."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

from eqe.instruments import LockInAcquisition, LockInAmplifier
from tests.support.lockin import FakeLockInAmplifier


class SynchronousLockInAmplifier(FakeLockInAmplifier):
    """Fake native gating distinguishes configured enablement from activity."""

    def __init__(self):
        """Create disabled synchronous filtering and an observable event sequence."""
        super().__init__()
        self._sync_enabled = False
        self.eligible = False
        self.events = []
        self.fail_settling = False
        self.change_activity = False

    @LockInAmplifier.synchronous_filter_enabled.getter
    def synchronous_filter_enabled(self) -> bool:
        """Read the native configured setting.

        Returns
        -------
        bool
            Whether filtering is enabled, independently of eligibility.
        """
        return self._sync_enabled

    @synchronous_filter_enabled.setter
    def synchronous_filter_enabled(self, value: bool) -> None:
        """Record an explicit synchronous-filter configuration write.

        Parameters
        ----------
        value : bool
            Requested enable state.
        """
        self.events.append(("configure", value))
        self._sync_enabled = value

    @LockInAmplifier.synchronous_filter_active.getter
    def synchronous_filter_active(self) -> bool:
        """Read native gating without changing the requested setting.

        Returns
        -------
        bool
            Whether enablement and current frequency eligibility permit filtering.
        """
        return self._sync_enabled and self.eligible

    def _wait_to_settle(self, time_constants: float | None = None) -> None:
        """Observe active filtering during settling, optionally failing the wait.

        Parameters
        ----------
        time_constants : float or None, optional
            Override supplied by acquire, or None for adapter recommendation.
        """
        self.events.append(("settle", time_constants, self.synchronous_filter_active))
        if self.fail_settling:
            raise RuntimeError("settling failed")
        super()._wait_to_settle(time_constants)

    def _read_samples(self, sample_count, sample_rate) -> LockInAcquisition:
        """Record sampling and optionally simulate activity changing mid-record.

        Parameters
        ----------
        sample_count : int
            Requested sample count.
        sample_rate : float or None
            Actual rate in samples/s, or None for a snapshot.

        Returns
        -------
        LockInAcquisition
            Fixed synthetic X/Y samples and relative times.
        """
        self.events.append(("read", sample_count))
        result = super()._read_samples(sample_count, sample_rate)
        if self.change_activity:
            self.eligible = not self.eligible
        return result


class SettlingTests(unittest.TestCase):
    """Exercise the same preparation path for snapshots and timed records."""

    def test_defaults_overrides_and_zero_for_both_acquisition_modes(self):
        """Settle before reading, with zero skipping the hook entirely."""
        for duration in (None, 0.01):
            for override in (None, 2.5, 0):
                with self.subTest(duration=duration, override=override):
                    lockin = SynchronousLockInAmplifier()
                    result = lockin.acquire(duration, settling_time_constants=override)
                    if override == 0:
                        self.assertEqual(lockin.events, [("read", len(result.x))])
                        self.assertEqual(lockin.settling_requests, [])
                    else:
                        self.assertEqual(
                            lockin.events,
                            [("settle", override, False), ("read", len(result.x))],
                        )
                        self.assertEqual(lockin.settling_requests, [override])
                    self.assertEqual(
                        result.settings["settling_time_constants"], override
                    )

    def test_invalid_override_or_capacity_does_not_wait_or_read(self):
        """Reject invalid requests before hardware preparation or sample collection."""
        lockin = SynchronousLockInAmplifier()
        for value in (-1, math.inf, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lockin.acquire(settling_time_constants=value)
        for value in (False, True, "2"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                lockin.acquire(settling_time_constants=cast(Any, value))
        with self.assertRaises(ValueError):
            lockin.acquire(300000)
        self.assertEqual(lockin.events, [])

    def test_failed_settling_never_starts_acquisition(self):
        """Propagate settling failure before reading any samples."""
        lockin = SynchronousLockInAmplifier()
        lockin.fail_settling = True
        with self.assertRaisesRegex(RuntimeError, "settling failed"):
            lockin.acquire(0.01)
        self.assertEqual(lockin.acquisitions, 0)

    def test_enabled_and_active_states_are_recorded_without_automatic_writes(self):
        """Keep enabled-but-inactive state distinct and preserve it in saved data."""
        lockin = SynchronousLockInAmplifier()
        lockin.synchronous_filter_enabled = True
        lockin.events.clear()
        record = lockin.acquire(0.01)
        self.assertEqual(record.settings["synchronous_filter_enabled"], True)
        self.assertEqual(record.settings["synchronous_filter_active"], False)
        self.assertEqual(lockin.events[0], ("settle", None, False))
        self.assertFalse(any(event[0] == "configure" for event in lockin.events))
        lockin.eligible = True
        active_record = lockin.acquire(0.01)
        self.assertTrue(active_record.settings["synchronous_filter_active"])
        self.assertEqual(lockin.events[-2], ("settle", None, True))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "point.json"
            record.save(path)
            saved = json.loads(path.read_text())["settings"]
            self.assertTrue(saved["synchronous_filter_enabled"])
            self.assertFalse(saved["synchronous_filter_active"])
        with self.assertRaisesRegex(AttributeError, "read-only"):
            lockin.synchronous_filter_active = True
        with self.assertRaises(TypeError):
            setattr(lockin, "synchronous_filter_enabled", 1)

    def test_activity_change_invalidates_the_record(self):
        """Reject a record that cannot be described by its initial filter state."""
        lockin = SynchronousLockInAmplifier()
        lockin.synchronous_filter_enabled = True
        lockin.change_activity = True
        with self.assertRaisesRegex(RuntimeError, "state changed"):
            lockin.acquire(0.01)

    def test_unsupported_properties_are_not_fabricated(self):
        """Leave absent synchronous controls out of metadata and saved settings."""
        lockin = FakeLockInAmplifier()
        record = lockin.acquire()
        self.assertNotIn("synchronous_filter_active", lockin.attributes)
        self.assertNotIn("synchronous_filter_active", record.settings)
        self.assertNotIn("synchronous_filter_enabled", record.settings)

    def test_enablement_requires_a_readable_active_state(self):
        """Reject incomplete adapter support before settling or recording."""
        lockin = SynchronousLockInAmplifier()
        lockin.omit_attribute("synchronous_filter_active")
        with self.assertRaisesRegex(RuntimeError, "requires readable active state"):
            lockin.acquire()
        self.assertEqual(lockin.events, [])
