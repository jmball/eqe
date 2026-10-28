"""Hardware-free tests for instrument attribute metadata and validation."""

import unittest
from enum import Enum

from eqe.instruments.attributes import instrument_attribute
from eqe.instruments.base import Instrument
from eqe.instruments.config import Mode


class Coupling(str, Enum):
    """Supported coupling modes for the fake instrument."""

    AC = "ac"
    DC = "dc"


class FakeInstrument(Instrument):
    """Instrument fake with validated settings and observable attribute access."""

    def __init__(self, name="fake", *, capabilities_complete=True):
        """Create a fake with default settings and the requested capability completeness.

        Parameters
        ----------
        name : str
            Instrument name.
        capabilities_complete : bool
            Whether all supported attributes are known.
        """
        self.reads = 0
        self.writes = []
        self._gain = 2.0
        self._fixed = "manual"
        super().__init__(
            name, Mode.VIRTUAL, capabilities_complete=capabilities_complete
        )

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

    @instrument_attribute(float, requires_connection=True)
    def discovered(self):
        """Return the connection-discovered attribute value.

        Returns
        -------
        float
            The discovered numeric value.
        """
        return 4.0

    def initialize(self):
        """Leave the fake adapter unchanged during initialization."""
        pass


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


class AttributeTests(unittest.TestCase):
    """Checks instrument attribute validation and metadata behavior."""

    def setUp(self):
        """Create a fresh instrument with read and write counters for each test."""
        self.instrument = FakeInstrument("sample")

    def test_numeric_validation_and_no_write_on_failure(self):
        """Reject invalid gain values without writing, then accept an in-range value."""
        for value, error in (
            (True, TypeError),
            (float("nan"), ValueError),
            (11.0, ValueError),
            (-1.0, ValueError),
        ):
            with self.subTest(value=value), self.assertRaises(error):
                setattr(self.instrument, "gain", value)
        self.assertEqual(self.instrument.writes, [])
        self.instrument.gain = 10
        self.assertEqual(self.instrument.gain, 10)
        self.assertEqual(self.instrument.writes, [("gain", 10)])

    def test_enum_toml_conversion_and_direct_assignment(self):
        """Convert configured enum values while requiring enum instances for direct assignment."""
        validated = self.instrument.validate_settings(
            {"coupling": "dc"}, connected=True
        )
        self.assertIs(validated["coupling"], Coupling.DC)
        with self.assertRaises(TypeError):
            setattr(self.instrument, "coupling", "dc")
        self.instrument.coupling = Coupling.DC
        with self.assertRaisesRegex(ValueError, "Expected one of"):
            self.instrument.validate_settings({"coupling": "line"}, connected=True)

    def test_read_only_and_absent_attributes(self):
        """Enforce fixed values and reject unsupported attributes."""
        with self.assertRaisesRegex(AttributeError, "sample.fixed is read-only"):
            setattr(self.instrument, "fixed", "other")
        self.assertEqual(
            self.instrument.validate_settings({"fixed": "manual"}, connected=True)[
                "fixed"
            ],
            "manual",
        )
        with self.assertRaisesRegex(ValueError, "fixed value"):
            self.instrument.validate_settings({"fixed": "other"}, connected=True)
        with self.assertRaisesRegex(ValueError, "unsupported attribute"):
            self.instrument.validate_settings({"absent": 7})
        with self.assertRaisesRegex(ValueError, "unsupported attribute"):
            self.instrument.validate_settings({"absent": 7}, connected=True)

    def test_connection_dependent_validation_is_deferred(self):
        """Defer connection-dependent type checking until the value is known."""
        with self.assertRaises(TypeError):
            self.instrument.validate_settings({"discovered": "later"})
        self.assertEqual(
            self.instrument.validate_settings({"discovered": 4.0})["discovered"], 4.0
        )

    def test_omitted_optional_attribute_is_absent_from_metadata_and_access(self):
        """Remove an omitted optional attribute from metadata and access."""
        self.instrument.omit_attribute("coupling")
        self.assertNotIn("coupling", self.instrument.attributes)
        self.assertFalse(hasattr(self.instrument, "coupling"))
        with self.assertRaisesRegex(AttributeError, "unsupported"):
            self.instrument.coupling = Coupling.AC

    def test_metadata_access_does_not_invoke_getters(self):
        """Read attribute metadata without invoking the instrument getter."""
        before = self.instrument.reads
        info = self.instrument.attributes["gain"]
        self.assertEqual(info.unit, "V/A")
        self.assertTrue(info.writable)
        self.assertEqual(self.instrument.reads, before)

    def test_instance_metadata_isolation_and_inheritance_overrides(self):
        """Keep metadata updates instance-local and honor subclass attribute overrides."""
        other = FakeInstrument("other")
        self.instrument.update_attribute("gain", minimum=3.0, maximum=5.0)
        self.assertEqual(self.instrument.attributes["gain"].minimum, 3.0)
        self.assertEqual(other.attributes["gain"].minimum, 0.0)
        with self.assertRaises(ValueError):
            self.instrument.gain = 2.0
        child = ChildInstrument("child")
        self.assertEqual(child.attributes["gain"].dtype, float)
        self.assertTrue(child.attributes["gain"].writable)
        with self.assertRaisesRegex(ValueError, "Expected value >= 1.0"):
            setattr(child, "gain", 0.0)
        self.assertEqual(child.attributes["extra"].dtype, str)
        self.assertEqual(other.attributes["gain"].dtype, float)

    def test_unknown_attribute_can_be_deferred_for_incomplete_capabilities(self):
        """Allow unknown settings to be deferred when capabilities are incomplete."""
        instrument = FakeInstrument(capabilities_complete=False)
        self.assertEqual(instrument.validate_settings({"absent": 7})["absent"], 7)


if __name__ == "__main__":
    unittest.main()
