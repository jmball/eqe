"""Tests for instrument configuration parsing."""

import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

from eqe.instruments.config import Mode, load_config, parse_config, validate_fields


class ParseConfigTests(unittest.TestCase):
    """Checks configuration parsing and reference validation."""

    def test_parses_roles_resources_and_modes(self):
        """Parse instrument modes, roles, and resource properties into immutable configuration."""
        config = parse_config(
            {
                "resources": {
                    "controller": {"driver": "usb", "properties": {"port": 2}}
                },
                "instruments": {
                    "lockin_a": {
                        "driver": "sr830",
                        "mode": "hardware",
                        "resource": "controller",
                    },
                    "converter_a": {
                        "driver": "passive",
                        "mode": "virtual",
                        "defaults": {"gain": 1e6},
                    },
                },
                "roles": {
                    "lock_in_amplifier": "lockin_a",
                    "current_to_voltage_converter": "converter_a",
                },
            }
        )
        self.assertEqual(config.instruments["lockin_a"].mode, Mode.HARDWARE)
        self.assertEqual(config.instruments["converter_a"].mode, Mode.VIRTUAL)
        self.assertEqual(config.resources["controller"].properties["port"], 2)
        with self.assertRaises(TypeError):
            cast(Any, config.roles)["current_to_voltage_converter"] = "other"

    def test_requires_explicit_instrument_mode(self):
        """Require each configured instrument to specify its mode."""
        with self.assertRaisesRegex(ValueError, "mode"):
            parse_config({"instruments": {"x": {"driver": "fake"}}})

    def test_rejects_unknown_keys_and_roles(self):
        """Reject unknown configuration keys and role names."""
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            parse_config({"surprise": {}})
        with self.assertRaisesRegex(ValueError, "unknown role"):
            parse_config({"roles": {"led": "blue"}})

    def test_rejects_unknown_references(self):
        """Reject references to missing resources or instruments."""
        with self.assertRaisesRegex(ValueError, "unknown resource"):
            parse_config(
                {
                    "instruments": {
                        "x": {
                            "driver": "fake",
                            "mode": "hardware",
                            "resource": "missing",
                        }
                    }
                }
            )
        with self.assertRaisesRegex(ValueError, "unknown instrument"):
            parse_config({"roles": {"current_to_voltage_converter": "missing"}})

    def test_rejects_bad_types_and_modes(self):
        """Reject invalid field types, modes, and defaults."""
        with self.assertRaises(TypeError):
            parse_config({"instruments": {"x": {"driver": 3, "mode": "hardware"}}})
        with self.assertRaisesRegex(ValueError, "hardware, virtual, or disabled"):
            parse_config({"instruments": {"x": {"driver": "fake", "mode": "auto"}}})
        with self.assertRaises(TypeError):
            parse_config(
                {
                    "instruments": {
                        "x": {"driver": "fake", "mode": "hardware", "defaults": []}
                    }
                }
            )

    def test_loads_toml_file(self):
        """Load instrument configuration from a TOML file."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text('[instruments.x]\ndriver = "fake"\nmode = "disabled"\n')
            self.assertIs(load_config(path).instruments["x"].mode, Mode.DISABLED)


class ValidateFieldsTests(unittest.TestCase):
    """Checks required, optional, and unknown field validation."""

    def test_validates_required_optional_and_unknown_fields(self):
        """Accept valid required and optional fields and reject missing, unknown, or mistyped fields."""
        validate_fields({"name": "x", "count": 2}, {"name": str}, {"count": int})
        with self.assertRaisesRegex(ValueError, "missing fields"):
            validate_fields({}, {"name": str})
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            validate_fields({"extra": 1}, {}, {})
        with self.assertRaises(TypeError):
            validate_fields({"count": True}, {}, {"count": int})


if __name__ == "__main__":
    unittest.main()
