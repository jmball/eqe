# Future enhancements

## PCHIP calibration interpolation

The initial EQE experiment will use linear interpolation for detector
responsivity and measured reference data. Extrapolation is forbidden. Nearest
neighbour interpolation must not be offered.

Consider adding PCHIP (piecewise cubic Hermite interpolation) as an explicit
configuration option later. It preserves monotonic sections and avoids the
overshoot that unrestricted cubic interpolation can introduce. Its first
derivative is continuous, but its second derivative need not be.

A standard-library implementation can calculate point derivatives once using
weighted harmonic means for interior points and shape-limited one-sided
derivatives at endpoints, then evaluate cubic Hermite polynomials between
points. This would avoid adding a numerical dependency to the new experiment
code. Supporting PCHIP does not require implementing SciPy's full interpolation
API.

Before adoption, test exact reproduction of input points, nonuniform spacing,
flat sections, turning points, increasing and decreasing data, the two-point
linear case, endpoint behaviour, invalid inputs, and rejection of extrapolation.
Compare representative results with SciPy's PchipInterpolator during development;
SciPy need not be a runtime dependency of this helper.

Algorithm description and references:
[SciPy PchipInterpolator documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html).

This is a deferred idea, not a requirement for the initial implementation.
