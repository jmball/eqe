"""Hardware-free tests for instrument attribute metadata and validation."""

import unittest
from enum import Enum

from eqe.instruments.attributes import instrument_attribute
from eqe.instruments.base import Instrument
from eqe.instruments.config import Mode


class Coupling(str, Enum):
    AC = "ac"
    DC = "dc"


class FakeInstrument(Instrument):
    def __init__(self, name="fake", *, capabilities_complete=True):
        self.reads = 0
        self.writes = []
        self._gain = 2.0
        self._fixed = "manual"
        super().__init__(
            name, Mode.VIRTUAL, capabilities_complete=capabilities_complete
        )

    @instrument_attribute(float, unit="V/A", minimum=0.0, maximum=10.0)
    def gain(self):
        self.reads += 1
        return self._gain

    @gain.setter
    def gain(self, value):
        self.writes.append(("gain", value))
        self._gain = value

    @instrument_attribute(Coupling, choices=(Coupling.AC, Coupling.DC))
    def coupling(self):
        return Coupling.AC

    @coupling.setter
    def coupling(self, value):
        self.writes.append(("coupling", value))

    @instrument_attribute(str)
    def fixed(self):
        self.reads += 1
        return self._fixed

    @instrument_attribute(float, requires_connection=True)
    def discovered(self):
        return 4.0

    def initialize(self):
        pass


class ChildInstrument(FakeInstrument):
    @instrument_attribute(float, minimum=1.0)
    def gain(self):
        return 3.0

    @gain.setter
    def gain(self, value):
        self._gain = value

    @instrument_attribute(str)
    def extra(self):
        return "extra"


class AttributeTests(unittest.TestCase):
    def setUp(self):
        self.instrument = FakeInstrument("sample")

    def test_numeric_validation_and_no_write_on_failure(self):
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
        with self.assertRaises(TypeError):
            self.instrument.validate_settings({"discovered": "later"})
        self.assertEqual(
            self.instrument.validate_settings({"discovered": 4.0})["discovered"], 4.0
        )

    def test_omitted_optional_attribute_is_absent_from_metadata_and_access(self):
        self.instrument.omit_attribute("coupling")
        self.assertNotIn("coupling", self.instrument.attributes)
        self.assertFalse(hasattr(self.instrument, "coupling"))
        with self.assertRaisesRegex(AttributeError, "unsupported"):
            self.instrument.coupling = Coupling.AC

    def test_metadata_access_does_not_invoke_getters(self):
        before = self.instrument.reads
        info = self.instrument.attributes["gain"]
        self.assertEqual(info.unit, "V/A")
        self.assertTrue(info.writable)
        self.assertEqual(self.instrument.reads, before)

    def test_instance_metadata_isolation_and_inheritance_overrides(self):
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
        instrument = FakeInstrument(capabilities_complete=False)
        self.assertEqual(instrument.validate_settings({"absent": 7})["absent"], 7)


if __name__ == "__main__":
    unittest.main()
