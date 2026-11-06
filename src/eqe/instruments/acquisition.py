"""Owned lock-in sample records, vector averages, and portable JSON storage."""

import json
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import atan2, degrees, fsum, hypot, isclose, isfinite, nan, remainder
from pathlib import Path
from types import MappingProxyType

from .filters import RCFilter, positive_number


@dataclass(frozen=True)
class LockInAcquisition:
    """Keep complete X/Y samples and the settings needed for offline analysis.

    Input sequences are copied into owned standard-library double arrays.
    These arrays remain mutable; modifying them changes the derived averages.
    No uncertainty estimate or correlation correction is calculated.

    Parameters
    ----------
    x, y : sequence of float
        Equally sized, nonempty in-phase and quadrature samples in volts.
    time : sequence of float
        Strictly increasing, nonnegative relative sample times in seconds.
        Hardware timestamps are preferred. Adapters may infer times from the
        actual rate and must set timestamps_inferred accordingly.
    sample_rate : float or None, optional
        Actual rate in samples/s for a timed record; None for a snapshot.
    requested_duration : float or None, optional
        Requested recording duration in seconds; None for a snapshot.
    low_pass_filter : RCFilter or None, optional
        Immutable filter configuration captured before acquisition.
    started_at : float or None, optional
        Host Unix timestamp just before starting acquisition, not a hardware
        timestamp or the exact instant of the first sample.
    timestamps_inferred : bool, optional
        True when relative times were constructed rather than measured.
    reference_frequency : float or None, optional
        Reference frequency in hertz before multiplying by the detection harmonic.
        None means unknown; do not substitute the requested chopper frequency.
    auxiliary : mapping of str to float, optional
        Adapter-defined auxiliary readings. These are not assumed to be sampled
        simultaneously with every X/Y pair. Adapters document names and units.
    settings : mapping of str to object, optional
        Additional JSON-compatible settings, including native ranging settings.
        The mapping is copied; nested values must not retain live driver state.
    detection_frequency : float or None, optional
        Actual demodulation frequency in hertz, including harmonic selection.
        Adapters may supply it directly. Otherwise the role can derive it from
        reference_frequency and a known harmonic. None leaves 2f diagnostics
        unavailable rather than assuming fundamental detection.
    """

    x: Sequence[float]
    y: Sequence[float]
    time: Sequence[float]
    sample_rate: float | None = None
    requested_duration: float | None = None
    low_pass_filter: RCFilter | None = None
    started_at: float | None = None
    timestamps_inferred: bool = False
    reference_frequency: float | None = None
    auxiliary: Mapping[str, float] = field(default_factory=dict)
    settings: Mapping[str, object] = field(default_factory=dict)
    detection_frequency: float | None = None

    def __post_init__(self) -> None:
        """Own and validate samples, timing, and metadata without instrument I/O."""
        for name in ("x", "y", "time"):
            values = array("d", getattr(self, name))
            if not all(isfinite(value) for value in values):
                raise ValueError(f"{name} samples must be finite")
            object.__setattr__(self, name, values)
        if not self.x or len(self.x) != len(self.y) or len(self.x) != len(self.time):
            raise ValueError("x, y, and time must have the same nonzero length")
        if self.time[0] < 0 or any(a >= b for a, b in zip(self.time, self.time[1:])):
            raise ValueError("Sample times must be nonnegative and strictly increasing")
        if self.sample_rate is None:
            if len(self.x) != 1 or self.requested_duration is not None:
                raise ValueError("A snapshot must contain one pair and no duration")
        else:
            rate = positive_number(self.sample_rate, "sample_rate")
            if self.requested_duration is not None:
                positive_number(self.requested_duration, "requested_duration")
            if any(
                not isclose(b - a, 1 / rate, rel_tol=1e-5, abs_tol=1e-12)
                for a, b in zip(self.time, self.time[1:])
            ):
                raise ValueError("Sample times must match the regular sampling rate")
        for name in ("reference_frequency", "detection_frequency"):
            frequency = getattr(self, name)
            if frequency is not None:
                positive_number(frequency, name)
        object.__setattr__(self, "auxiliary", MappingProxyType(dict(self.auxiliary)))
        # JSON round-trip copies nested settings and rejects nonportable values.
        settings = json.loads(json.dumps(dict(self.settings), allow_nan=False))
        object.__setattr__(self, "settings", MappingProxyType(settings))

    @property
    def mean_x(self) -> float:
        """Calculate the mean in-phase signal.

        Returns
        -------
        float
            Arithmetic mean X in volts.
        """
        return fsum(self.x) / len(self.x)

    @property
    def mean_y(self) -> float:
        """Calculate the mean quadrature signal.

        Returns
        -------
        float
            Arithmetic mean Y in volts.
        """
        return fsum(self.y) / len(self.y)

    @property
    def magnitude(self) -> float:
        """Calculate magnitude after vector averaging, not mean sample magnitude.

        Returns
        -------
        float
            Magnitude of mean X and mean Y in volts.
        """
        return hypot(self.mean_x, self.mean_y)

    @property
    def phase(self) -> float:
        """Calculate phase after vector averaging.

        Returns
        -------
        float
            Phase in degrees, or NaN when both means are zero.
        """
        x, y = self.mean_x, self.mean_y
        return degrees(atan2(y, x)) if x or y else nan

    @property
    def duration(self) -> float:
        """Calculate nominal recording time, distinct from first-to-last span.

        Returns
        -------
        float
            Sample count divided by sample rate, or zero for a snapshot.
        """
        return len(self.x) / self.sample_rate if self.sample_rate is not None else 0.0

    @property
    def equivalent_noise_bandwidth(self) -> float | None:
        """Describe white-noise bandwidth of the saved RC configuration.

        Returns
        -------
        float or None
            One-sided RC noise bandwidth in hertz, or None for an unknown filter.
            Additional filters and uncertainty of the acquired mean are excluded.
        """
        if self.low_pass_filter is None:
            return None
        return self.low_pass_filter.equivalent_noise_bandwidth

    @property
    def nyquist_frequency(self) -> float | None:
        """Calculate Nyquist frequency from the actual recording rate.

        Returns
        -------
        float or None
            Half the sample rate in hertz, or None for a snapshot.
        """
        return self.sample_rate / 2 if self.sample_rate is not None else None

    @property
    def twice_detection_alias_frequency(self) -> float | None:
        """Predict where residual twice-detection-frequency ripple would appear.

        This folds 2f into the interval from DC through Nyquist. It does not
        establish that ripple is present or predict its amplitude. A value of
        zero predicts a possible constant offset that averaging cannot remove.

        Returns
        -------
        float or None
            Apparent frequency in hertz, or None for a snapshot or unknown
            detection frequency. Calculated from the actual rate and detection
            frequency, not integer labels or the requested chopper setting.
        """
        if self.sample_rate is None or self.detection_frequency is None:
            return None
        return abs(remainder(2 * self.detection_frequency, self.sample_rate))

    @property
    def twice_detection_attenuation_db(self) -> float | None:
        """Describe RC suppression before any aliasing of the 2f component.

        Returns
        -------
        float or None
            Positive attenuation in decibels, or None when the filter or
            detection frequency is unknown. Includes only the modeled RC stages.
        """
        if self.low_pass_filter is None or self.detection_frequency is None:
            return None
        return self.low_pass_filter.attenuation(2 * self.detection_frequency)

    @property
    def nyquist_attenuation_db(self) -> float | None:
        """Describe ideal RC attenuation at Nyquist without asserting alias safety.

        Returns
        -------
        float or None
            Attenuation in decibels, or None for a snapshot or unknown filter.
        """
        if self.sample_rate is None or self.low_pass_filter is None:
            return None
        return self.low_pass_filter.attenuation(self.sample_rate / 2)

    def save(
        self, path: str | Path, *, metadata: Mapping[str, object] | None = None
    ) -> None:
        """Save all samples and metadata as JSON, refusing to overwrite a file.

        The experiment supplies wavelength, DUT, and CurrentToVoltageConverter information through
        metadata. Instrument acquisition never writes a file automatically.
        The format has a version field to support future offline readers.

        Parameters
        ----------
        path : str or pathlib.Path
            New output file. Its parent directory must already exist.
        metadata : mapping of str to object or None, optional
            JSON-compatible experiment context, separate from instrument settings.

        Raises
        ------
        FileExistsError
            If the destination already exists.
        TypeError, ValueError
            If metadata cannot be represented as finite JSON values.
        """
        low_pass = self.low_pass_filter
        data = {
            "format_version": 1,
            "units": {
                "x": "V",
                "y": "V",
                "time": "s",
                "phase": "deg",
                "sample_rate": "Hz",
                "reference_frequency": "Hz",
                "detection_frequency": "Hz",
                "equivalent_noise_bandwidth": "Hz",
                "nyquist_frequency": "Hz",
                "nyquist_attenuation_db": "dB",
                "twice_detection_alias_frequency": "Hz",
                "twice_detection_attenuation_db": "dB",
            },
            "x": list(self.x),
            "y": list(self.y),
            "time": list(self.time),
            "sample_rate": self.sample_rate,
            "requested_duration": self.requested_duration,
            "duration": self.duration,
            "started_at": self.started_at,
            "timestamps_inferred": self.timestamps_inferred,
            "low_pass_filter": None
            if low_pass is None
            else {
                "type": "rc",
                "time_constant": low_pass.time_constant,
                "order": low_pass.order,
            },
            "reference_frequency": self.reference_frequency,
            "detection_frequency": self.detection_frequency,
            "equivalent_noise_bandwidth": self.equivalent_noise_bandwidth,
            "nyquist_frequency": self.nyquist_frequency,
            "nyquist_attenuation_db": self.nyquist_attenuation_db,
            "twice_detection_alias_frequency": self.twice_detection_alias_frequency,
            "twice_detection_attenuation_db": self.twice_detection_attenuation_db,
            "auxiliary": dict(self.auxiliary),
            "settings": dict(self.settings),
            "mean_x": self.mean_x,
            "mean_y": self.mean_y,
            "magnitude": self.magnitude,
            "phase": None if not isfinite(self.phase) else self.phase,
            "metadata": dict(metadata) if metadata is not None else {},
        }
        encoded = json.dumps(data, allow_nan=False)
        with Path(path).open("x", encoding="utf-8") as output:
            output.write(encoded + "\n")
