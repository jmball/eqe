"""Hardware-free checks for the Acton SP-2150 monochromator adapter."""

import unittest
from typing import cast

from eqe.instruments.adapters.common import DriverResource
from eqe.instruments.adapters.sp2150 import SP2150Monochromator
from eqe.instruments.config import Mode
from tests.support.assertions import assert_borrowed_resource


class FakeSP2150Driver:
    """Record the monochromator properties used by the adapter."""

    def __init__(self) -> None:
        """Create a fake driver with default positions."""
        self.wavelength = 0.0
        self.grating = 1
        self.filter = 1
        self.calls: list[tuple[str, object]] = []

    def __setattr__(self, name: str, value: object) -> None:
        """Record public property writes while preserving ordinary state."""
        object.__setattr__(self, name, value)
        if name in {"wavelength", "grating", "filter"} and hasattr(self, "calls"):
            self.calls.append((name, value))


class FakeDriverResource:
    """Minimal connected-resource contract for adapter tests."""

    def __init__(self, driver: FakeSP2150Driver) -> None:
        """Store a driver and begin disconnected."""
        self._driver = driver
        self.connected = False

    @property
    def driver(self) -> FakeSP2150Driver:
        """Return the driver only while connected."""
        if not self.connected:
            raise RuntimeError("Resource is not connected")
        return self._driver


class SP2150MonochromatorTests(unittest.TestCase):
    """Exercise SP-2150 routing and resource lifecycle requirements."""

    def setUp(self) -> None:
        """Create a disconnected fake resource and adapter."""
        self.driver = FakeSP2150Driver()
        self.resource = FakeDriverResource(self.driver)
        self.adapter = SP2150Monochromator(
            "mono",
            cast(DriverResource, self.resource),
            grating_thresholds=(400.0, 700.0),
            filter_thresholds=(500.0,),
        )
        assert_borrowed_resource(self, self.adapter, self.resource)

    def test_constructor_does_not_connect_or_write(self) -> None:
        """Construction validates installation data without I/O."""
        self.assertFalse(self.resource.connected)
        self.assertEqual(self.driver.calls, [])
        self.assertEqual(self.adapter.mode, Mode.HARDWARE)

    def test_initialization_requires_connection_and_does_not_write(self) -> None:
        """Initialization checks the shared resource but applies no settings."""
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            self.adapter.initialize()
        self.resource.connected = True
        self.adapter.initialize()
        self.assertEqual(self.driver.calls, [])

    def test_wavelength_selects_positions_then_moves(self) -> None:
        """Wavelength assignment uses thresholds before native GOTO movement."""
        self.resource.connected = True
        self.adapter.wavelength = 600.0
        self.assertEqual(
            self.driver.calls,
            [("grating", 2), ("filter", 2), ("wavelength", 600.0)],
        )
        self.assertEqual(self.adapter.wavelength, 600.0)
        self.assertEqual(self.adapter.grating, 2)
        self.assertEqual(self.adapter.filter, 2)

    def test_threshold_equality_selects_lower_position(self) -> None:
        """A request exactly at a boundary remains on the lower position."""
        self.resource.connected = True
        self.adapter.wavelength = 500.0
        self.assertEqual(
            self.driver.calls,
            [("grating", 2), ("filter", 1), ("wavelength", 500.0)],
        )

    def test_explicit_positions_forward_to_driver(self) -> None:
        """Explicit grating and filter writes pass through unchanged."""
        self.resource.connected = True
        self.adapter.grating = 3
        self.adapter.filter = 4
        self.assertEqual(self.driver.calls, [("grating", 3), ("filter", 4)])

    def test_disconnected_reads_and_writes_fail_without_cached_values(self) -> None:
        """Disconnected settings access fails and does not queue writes."""
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            self.adapter.wavelength = 550.0
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            _ = self.adapter.grating
        self.assertEqual(self.driver.calls, [])

    def test_invalid_wavelength_fails_before_driver_access(self) -> None:
        """Invalid wavelength values do not make any native changes."""
        self.resource.connected = True
        with self.assertRaises(ValueError):
            self.adapter.wavelength = -1.0
        self.assertEqual(self.driver.calls, [])

    def test_invalid_boundaries_are_rejected_at_construction(self) -> None:
        """Thresholds must be finite, nonnegative, and strictly increasing."""
        for thresholds in ((500.0, 400.0), (float("inf"),), (-1.0,)):
            with self.subTest(thresholds=thresholds):
                with self.assertRaises(ValueError):
                    SP2150Monochromator(
                        "mono",
                        cast(DriverResource, self.resource),
                        grating_thresholds=thresholds,
                    )


if __name__ == "__main__":
    unittest.main()
