"""Tests for instrument configuration parsing."""

import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

from eqe.instruments.config import Mode, load_config, parse_config, validate_fields


class ParseConfigTests(unittest.TestCase):
    """Checks configuration parsing and reference validation."""

    def test_infers_roles_resources_and_modes(self):
        """Infer role names from active drivers and retain immutable properties."""
        config = parse_config(
            {
                "resources": {
                    "controller": {
                        "driver": "usb",
                        "properties": {"port": 2},
                        "reset": True,
                    }
                },
                "instruments": {
                    "lockin_a": {
                        "driver": "srs_sr830",
                        "mode": "hardware",
                        "resource": "controller",
                    },
                    "converter_a": {
                        "driver": "keithley_2400",
                        "mode": "virtual",
                    },
                },
            }
        )
        self.assertEqual(config.instruments["lockin_a"].mode, Mode.HARDWARE)
        self.assertEqual(config.instruments["converter_a"].mode, Mode.VIRTUAL)
        self.assertEqual(
            config.roles,
            {
                "lock_in_amplifier": "lockin_a",
                "current_to_voltage_converter": "converter_a",
            },
        )
        self.assertEqual(config.resources["controller"].properties["port"], 2)
        self.assertTrue(config.resources["controller"].reset)
        with self.assertRaises(TypeError):
            cast(Any, config.roles)["current_to_voltage_converter"] = "other"

    def test_requires_explicit_instrument_mode(self):
        """Require mode even when an instrument driver can be inferred."""
        with self.assertRaisesRegex(ValueError, "mode"):
            parse_config(
                {
                    "resources": {"shared": {"driver": "fake_resource"}},
                    "instruments": {"x": {"resource": "shared"}},
                }
            )

    def test_infers_driver_for_shared_resource_instruments(self):
        """Infer the resource driver for several logical instruments sharing one resource."""
        config = parse_config(
            {
                "resources": {"controller": {"driver": "rigol_dp800"}},
                "instruments": {
                    f"led_{channel}": {
                        "mode": "hardware",
                        "resource": "controller",
                        "properties": {"channel": channel},
                    }
                    for channel in (1, 2, 3)
                },
            }
        )
        self.assertEqual(
            [config.instruments[f"led_{channel}"].driver for channel in (1, 2, 3)],
            ["rigol_dp800", "rigol_dp800", "rigol_dp800"],
        )

    def test_explicit_driver_overrides_resource_driver(self):
        """Keep an explicit adapter choice when it differs from the resource driver."""
        config = parse_config(
            {
                "resources": {"controller": {"driver": "rigol_dp800"}},
                "instruments": {
                    "lockin": {
                        "driver": "srs_sr830",
                        "mode": "hardware",
                        "resource": "controller",
                    }
                },
            }
        )
        self.assertEqual(config.instruments["lockin"].driver, "srs_sr830")

    def test_driver_is_required_without_resource(self):
        """Require a driver when no resource can supply the default."""
        with self.assertRaisesRegex(ValueError, "driver.*inferred only"):
            parse_config({"instruments": {"x": {"mode": "hardware"}}})

    def test_missing_resource_fails_before_driver_inference(self):
        """Report an unknown referenced resource instead of masking it as a missing driver."""
        with self.assertRaisesRegex(ValueError, "unknown resource"):
            parse_config(
                {"instruments": {"x": {"mode": "hardware", "resource": "missing"}}}
            )

    def test_infers_led_driver_collection(self):
        """Collect every active LED driver from its implementation ID."""
        config = parse_config(
            {
                "instruments": {
                    "blue": {"driver": "rigol_dp800", "mode": "virtual"},
                    "white": {"driver": "virtual_dp800", "mode": "virtual"},
                    "inactive": {"driver": "fake", "mode": "disabled"},
                },
            }
        )
        self.assertEqual(config.led_driver_names, ("blue", "white"))
        self.assertEqual(config.roles, {})

    def test_rejects_unknown_keys_and_roles(self):
        """Reject unknown configuration keys and role names."""
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            parse_config({"surprise": {}})
        with self.assertRaisesRegex(ValueError, "unknown keys.*roles"):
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
        with self.assertRaisesRegex(ValueError, "unknown active driver"):
            parse_config({"instruments": {"x": {"driver": "fake", "mode": "hardware"}}})

    def test_rejects_ambiguous_singular_role(self):
        """Identify both instruments when two active drivers imply one role."""
        with self.assertRaisesRegex(ValueError, "first.*second"):
            parse_config(
                {
                    "instruments": {
                        "first": {"driver": "srs_sr830", "mode": "hardware"},
                        "second": {"driver": "virtual_sr830", "mode": "virtual"},
                    }
                }
            )

    def test_rejects_bad_types_and_modes(self):
        """Reject invalid field types, modes, reset values, and removed defaults."""
        with self.assertRaises(TypeError):
            parse_config({"instruments": {"x": {"driver": 3, "mode": "hardware"}}})
        with self.assertRaisesRegex(ValueError, "hardware, virtual, or disabled"):
            parse_config({"instruments": {"x": {"driver": "fake", "mode": "auto"}}})
        with self.assertRaisesRegex(ValueError, "unknown keys.*defaults"):
            parse_config(
                {
                    "instruments": {
                        "x": {"driver": "fake", "mode": "hardware", "defaults": []}
                    }
                }
            )
        with self.assertRaisesRegex(TypeError, "reset must be bool"):
            parse_config({"resources": {"r": {"driver": "fake", "reset": "yes"}}})
        config = parse_config({"resources": {"r": {"driver": "fake"}}})
        self.assertFalse(config.resources["r"].reset)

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


class InheritedInstrumentConfigurationTests(unittest.TestCase):
    """Exercise inheritance through the instrument-only public loader."""

    def test_resource_override_changes_the_inferred_adapter_without_roles(self):
        """Validate the merged data and infer its singular role without I/O."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "hardware.toml").write_text(
                '[resources.controller]\ndriver = "srs_sr830"\n'
                '[resources.controller.properties]\nresource_name = "physical"\n'
                '[instruments.detector]\nresource = "controller"\nmode = "hardware"\n'
            )
            overlay = root / "virtual.toml"
            overlay.write_text(
                'extends = "hardware.toml"\n'
                '[resources.controller]\ndriver = "virtual_sr830"\n'
                '[resources.controller.properties]\nresource_name = "virtual"\n'
                '[instruments.detector]\nmode = "virtual"\n'
            )
            config = load_config(overlay)
            self.assertEqual(config.roles, {"lock_in_amplifier": "detector"})
            self.assertEqual(config.instruments["detector"].driver, "virtual_sr830")
            self.assertIs(config.instruments["detector"].mode, Mode.VIRTUAL)
            self.assertEqual(
                config.resources["controller"].properties["resource_name"], "virtual"
            )


if __name__ == "__main__":
    unittest.main()
