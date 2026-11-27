"""Tests for the standalone EQE postprocessing example."""

import unittest

import numpy as np
from scipy.constants import c, elementary_charge, h

from examples.integrated_jsc import integrated_jsc


class IntegratedJscTests(unittest.TestCase):
    """Check physical units, integration, and input validation."""

    def test_constant_eqe_and_irradiance_use_photon_energy_and_unit_conversion(self):
        wavelengths = np.array([400.0, 500.0, 700.0, 900.0])
        eqe = 0.75
        irradiance = 2.0
        expected = (
            elementary_charge
            * eqe
            * irradiance
            / (h * c)
            * 1e-9
            * (wavelengths[-1] ** 2 - wavelengths[0] ** 2)
            / 2
            * 0.1
        )

        result = integrated_jsc(
            wavelengths,
            np.full_like(wavelengths, eqe),
            np.full_like(wavelengths, irradiance),
        )

        self.assertAlmostEqual(result, expected)

    def test_eqe_above_one_is_not_capped(self):
        wavelengths = np.array([500.0, 600.0, 700.0])
        unit_result = integrated_jsc(wavelengths, np.ones(3), np.ones(3))
        doubled_result = integrated_jsc(wavelengths, np.full(3, 2.0), np.ones(3))
        self.assertAlmostEqual(doubled_result, 2 * unit_result)

    def test_rejects_invalid_shapes_lengths_and_values(self):
        valid = np.array([500.0, 600.0, 700.0])
        with self.assertRaises(ValueError):
            integrated_jsc(valid.reshape(1, 3), np.ones(3), np.ones(3))
        with self.assertRaises(ValueError):
            integrated_jsc(valid, np.ones(2), np.ones(3))
        for wavelengths in (
            np.array([0.0, 600.0, 700.0]),
            np.array([500.0, 600.0, 600.0]),
            np.array([500.0, 700.0, 600.0]),
            np.array([500.0, np.nan, 700.0]),
        ):
            with self.subTest(wavelengths=wavelengths), self.assertRaises(ValueError):
                integrated_jsc(wavelengths, np.ones(3), np.ones(3))
        for invalid in (np.array([-1.0, 1.0, 1.0]), np.array([1.0, np.inf, 1.0])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                integrated_jsc(valid, invalid, np.ones(3))
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                integrated_jsc(valid, np.ones(3), invalid)


if __name__ == "__main__":
    unittest.main()
