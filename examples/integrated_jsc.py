"""Calculate short-circuit current density from an EQE spectrum."""

import numpy as np
from scipy.constants import c, elementary_charge, h
from scipy.integrate import simpson


def integrated_jsc(wavelength_nm, eqe, spectral_irradiance):
    """Integrate an EQE spectrum against spectral irradiance.

    EQE is a fraction (values above one are allowed), and spectral irradiance is
    in W/m²/nm. The caller must supply all three arrays on the same wavelength
    grid; this function does not interpolate or extrapolate the spectrum. The
    result is short-circuit current density in mA/cm².

    Parameters
    ----------
    wavelength_nm : array_like
        Positive, strictly increasing wavelengths in nm.
    eqe : array_like
        Finite, nonnegative fractional external quantum efficiency.
    spectral_irradiance : array_like
        Finite, nonnegative spectral irradiance in W/m²/nm.

    Returns
    -------
    float
        Integrated short-circuit current density in mA/cm².

    Raises
    ------
    ValueError
        If inputs are not one-dimensional, have different lengths, contain
        non-finite or negative values, or wavelengths are not positive and
        strictly increasing.
    """
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    eqe = np.asarray(eqe, dtype=float)
    spectral_irradiance = np.asarray(spectral_irradiance, dtype=float)

    if any(values.ndim != 1 for values in (wavelength_nm, eqe, spectral_irradiance)):
        raise ValueError("wavelengths, EQE, and irradiance must be one-dimensional")
    if not (wavelength_nm.size == eqe.size == spectral_irradiance.size):
        raise ValueError("wavelengths, EQE, and irradiance must have the same length")
    if not all(
        np.all(np.isfinite(values))
        for values in (wavelength_nm, eqe, spectral_irradiance)
    ):
        raise ValueError("inputs must contain only finite values")
    if np.any(wavelength_nm <= 0) or np.any(np.diff(wavelength_nm) <= 0):
        raise ValueError("wavelengths must be positive and strictly increasing")
    if np.any(eqe < 0) or np.any(spectral_irradiance < 0):
        raise ValueError("EQE and spectral irradiance must be nonnegative")

    photon_energy_j = h * c / (wavelength_nm * 1e-9)
    current_density_a_per_m2 = (
        elementary_charge * eqe * spectral_irradiance / photon_energy_j
    )
    return float(simpson(current_density_a_per_m2, x=wavelength_nm) * 0.1)


if __name__ == "__main__":
    wavelengths = np.linspace(400.0, 800.0, 101)
    result = integrated_jsc(
        wavelengths, np.full_like(wavelengths, 0.8), np.full_like(wavelengths, 1.0)
    )
    print(f"Illustrative integrated Jsc: {result:.6f} mA/cm²")
