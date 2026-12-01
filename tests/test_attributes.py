"""Hardware-free tests for instrument attribute metadata and validation."""

from enum import Enum

import pytest

from eqe.instruments.attributes import instrument_attribute
from eqe.instruments.base import Instrument
from eqe.instruments.config import Mode


class Coupling(str, Enum):
    """Supported coupling modes for the fake instrument."""

    AC = "ac"
    DC = "dc"


class FakeInstrument(Instrument):
    """Instrument fake with validated settings and observable attribute access."""

    def __init__(self, name="fake"):
        """Create disconnected fake state without applying settings.

        Parameters
        ----------
        name : str
            Instrument name.
        """
        self.reads = 0
        self.writes = []
        self._gain = 2.0
        self._fixed = "manual"
        self.connected = False
        super().__init__(name, Mode.VIRTUAL)

    @instrument_attribute(float, unit="V/A", minimum=0.0, maximum=10.0)
    def gain(self):
        """Read the fake instrument gain.

        Returns
        -------
        float
            Current gain in volts per ampere.
        """
        self.reads += 1
        return self._gain

    @gain.setter
    def gain(self, value):
        """Record and apply a gain setting.

        Parameters
        ----------
        value : float
            New gain value.
        """
        if not self.connected:
            raise RuntimeError("Instrument is disconnected")
        self.writes.append(("gain", value))
        self._gain = value

    @instrument_attribute(Coupling, choices=(Coupling.AC, Coupling.DC))
    def coupling(self):
        """Read the fake instrument coupling mode.

        Returns
        -------
        Coupling
            The active coupling mode.
        """
        return Coupling.AC

    @coupling.setter
    def coupling(self, value):
        """Record the selected coupling mode.

        Parameters
        ----------
        value : Coupling
            New coupling mode.
        """
        if not self.connected:
            raise RuntimeError("Instrument is disconnected")
        self.writes.append(("coupling", value))

    @instrument_attribute(str)
    def fixed(self):
        """Read the fake instrument fixed setting.

        Returns
        -------
        str
            The fixed instrument setting.
        """
        self.reads += 1
        return self._fixed

    def initialize(self):
        """Mark the fake connected without applying any settings."""
        self.connected = True

    def cleanup(self):
        """Mark the fake disconnected without retaining pending writes."""
        self.connected = False


class ChildInstrument(FakeInstrument):
    """Instrument fake that overrides and extends inherited attributes."""

    @instrument_attribute(float, minimum=1.0)
    def gain(self):
        """Read the fake instrument gain.

        Returns
        -------
        float
            Current gain in volts per ampere.
        """
        return 3.0

    @gain.setter
    def gain(self, value):
        """Apply the subclass gain setting.

        Parameters
        ----------
        value : float
            New gain value.
        """
        self._gain = value

    @instrument_attribute(str)
    def extra(self):
        """Return the subclass-only attribute value.

        Returns
        -------
        str
            The extra attribute value.
        """
        return "extra"


class AttributeTests:
    """Checks instrument attribute validation and metadata behavior."""

    def setup_method(self):
        """Create a fresh instrument with read and write counters for each test."""
        self.instrument = FakeInstrument("sample")
        self.instrument.initialize()

    def test_numeric_validation_and_no_write_on_failure(self, subtests):
        """Reject invalid gain values without writing, then accept an in-range value."""
        for value, error in (
            (True, TypeError),
            (float("nan"), ValueError),
            (11.0, ValueError),
            (-1.0, ValueError),
        ):
            with subtests.test(value=value), pytest.raises(error):
                setattr(self.instrument, "gain", value)
        assert self.instrument.writes == []
        self.instrument.gain = 10
        assert self.instrument.gain == 10
        assert self.instrument.writes == [("gain", 10)]

    def test_enum_conversion_is_explicit_before_assignment(self):
        """Require enum objects rather than implicitly parsing configuration strings."""
        with pytest.raises(TypeError):
            setattr(self.instrument, "coupling", "dc")
        assert self.instrument.writes == []
        self.instrument.coupling = Coupling("dc")
        assert self.instrument.writes == [("coupling", Coupling.DC)]

    def test_read_only_attributes_reject_all_assignments(self, subtests):
        """Keep fixed values readable but reject writes, even to the current value."""
        assert self.instrument.fixed == "manual"
        for value in ("manual", "other"):
            with (
                subtests.test(value=value),
                pytest.raises(AttributeError, match="read-only"),
            ):
                setattr(self.instrument, "fixed", value)
        assert self.instrument.writes == []

    def test_disconnected_assignment_fails_without_queuing_settings(self):
        """Require connection for hardware writes and never replay rejected values."""
        instrument = FakeInstrument()
        with pytest.raises(RuntimeError, match="disconnected"):
            instrument.gain = 5.0
        assert instrument.writes == []
        assert instrument.gain == 2.0
        assert instrument.fixed == "manual"
        instrument.initialize()
        assert instrument.gain == 2.0
        assert instrument.writes == []
        instrument.gain = 5.0
        assert instrument.writes == [("gain", 5.0)]
        instrument.cleanup()
        with pytest.raises(RuntimeError, match="disconnected"):
            instrument.gain = 3.0
        assert instrument.writes == [("gain", 5.0)]

    def test_omitted_optional_attribute_is_absent_from_metadata_and_access(self):
        """Remove an omitted optional attribute from metadata and access."""
        self.instrument.omit_attribute("coupling")
        assert "coupling" not in self.instrument.attributes
        assert not hasattr(self.instrument, "coupling")
        with pytest.raises(AttributeError, match="unsupported"):
            self.instrument.coupling = Coupling.AC

    def test_metadata_access_does_not_invoke_getters(self):
        """Read attribute metadata without invoking the instrument getter."""
        before = self.instrument.reads
        info = self.instrument.attributes["gain"]
        assert info.unit == "V/A"
        assert info.writable
        assert self.instrument.reads == before

    def test_instance_metadata_isolation_and_inheritance_overrides(self):
        """Keep metadata updates instance-local and honor subclass attribute overrides."""
        other = FakeInstrument("other")
        self.instrument.update_attribute("gain", minimum=3.0, maximum=5.0)
        assert self.instrument.attributes["gain"].minimum == 3.0
        assert other.attributes["gain"].minimum == 0.0
        with pytest.raises(ValueError):
            self.instrument.gain = 2.0
        child = ChildInstrument("child")
        assert child.attributes["gain"].dtype == float
        assert child.attributes["gain"].writable
        with pytest.raises(ValueError, match="Expected value >= 1.0"):
            setattr(child, "gain", 0.0)
        assert child.attributes["extra"].dtype == str
        assert other.attributes["gain"].dtype == float
