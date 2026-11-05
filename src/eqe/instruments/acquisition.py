"""Owned lock-in sample records, vector averages, and portable JSON storage."""

import json
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import atan2, degrees, fsum, hypot, isclose, isfinite, nan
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
        Filter snapshot captured before acquisition, copied without ownership.
    started_at : float or None, optional
        Host Unix timestamp just before starting acquisition, not a hardware
        timestamp or the exact instant of the first sample.
    timestamps_inferred : bool, optional
        True when relative times were constructed rather than measured.
    reference_frequency : float or None, optional
        Detection reference frequency in hertz when supplied by the adapter.
    auxiliary : mapping of str to float, optional
        Adapter-defined auxiliary readings. These are not assumed to be sampled
        simultaneously with every X/Y pair. Adapters document names and units.
    settings : mapping of str to object, optional
        Additional JSON-compatible settings, including native ranging settings.
        The mapping is copied; nested values must not retain live driver state.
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
        if self.low_pass_filter is not None:
            object.__setattr__(self, "low_pass_filter", self.low_pass_filter.snapshot())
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

        The experiment supplies wavelength, DUT, and TIA information through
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
