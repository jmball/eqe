"""Tests for instrument configuration parsing."""

import tempfile
from pathlib import Path
from typing import Any, cast

import pytest

from eqe.instruments.config import Mode, load_config, parse_config, validate_fields


class ParseConfigTests:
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
        assert config.instruments["lockin_a"].mode == Mode.HARDWARE
        assert config.instruments["converter_a"].mode == Mode.VIRTUAL
        assert config.roles == {
            "lock_in_amplifier": "lockin_a",
            "current_to_voltage_converter": "converter_a",
        }
        assert config.resources["controller"].properties["port"] == 2
        assert config.resources["controller"].reset
        with pytest.raises(TypeError):
            cast(Any, config.roles)["current_to_voltage_converter"] = "other"

    def test_requires_explicit_instrument_mode(self):
        """Require mode even when an instrument driver can be inferred."""
        with pytest.raises(ValueError, match="mode"):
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
        assert [
            config.instruments[f"led_{channel}"].driver for channel in (1, 2, 3)
        ] == ["rigol_dp800", "rigol_dp800", "rigol_dp800"]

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
        assert config.instruments["lockin"].driver == "srs_sr830"

    def test_driver_is_required_without_resource(self):
        """Require a driver when no resource can supply the default."""
        with pytest.raises(ValueError, match="driver.*inferred only"):
            parse_config({"instruments": {"x": {"mode": "hardware"}}})

    def test_missing_resource_fails_before_driver_inference(self):
        """Report an unknown referenced resource instead of masking it as a missing driver."""
        with pytest.raises(ValueError, match="unknown resource"):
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
        assert config.led_driver_names == ("blue", "white")
        assert config.roles == {}

    def test_rejects_unknown_keys_and_roles(self):
        """Reject unknown configuration keys and role names."""
        with pytest.raises(ValueError, match="unknown keys"):
            parse_config({"surprise": {}})
        with pytest.raises(ValueError, match="unknown keys.*roles"):
            parse_config({"roles": {"led": "blue"}})

    def test_rejects_unknown_references(self):
        """Reject references to missing resources or instruments."""
        with pytest.raises(ValueError, match="unknown resource"):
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
        with pytest.raises(ValueError, match="unknown active driver"):
            parse_config({"instruments": {"x": {"driver": "fake", "mode": "hardware"}}})

    def test_rejects_ambiguous_singular_role(self):
        """Identify both instruments when two active drivers imply one role."""
        with pytest.raises(ValueError, match="first.*second"):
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
        with pytest.raises(TypeError):
            parse_config({"instruments": {"x": {"driver": 3, "mode": "hardware"}}})
        with pytest.raises(ValueError, match="hardware, virtual, or disabled"):
            parse_config({"instruments": {"x": {"driver": "fake", "mode": "auto"}}})
        with pytest.raises(ValueError, match="unknown keys.*defaults"):
            parse_config(
                {
                    "instruments": {
                        "x": {"driver": "fake", "mode": "hardware", "defaults": []}
                    }
                }
            )
        with pytest.raises(TypeError, match="reset must be bool"):
            parse_config({"resources": {"r": {"driver": "fake", "reset": "yes"}}})
        config = parse_config({"resources": {"r": {"driver": "fake"}}})
        assert not config.resources["r"].reset

    def test_loads_toml_file(self):
        """Load instrument configuration from a TOML file."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text('[instruments.x]\ndriver = "fake"\nmode = "disabled"\n')
            assert load_config(path).instruments["x"].mode is Mode.DISABLED


class ValidateFieldsTests:
    """Checks required, optional, and unknown field validation."""

    def test_validates_required_optional_and_unknown_fields(self):
        """Accept valid required and optional fields and reject missing, unknown, or mistyped fields."""
        validate_fields({"name": "x", "count": 2}, {"name": str}, {"count": int})
        with pytest.raises(ValueError, match="missing fields"):
            validate_fields({}, {"name": str})
        with pytest.raises(ValueError, match="unknown fields"):
            validate_fields({"extra": 1}, {}, {})
        with pytest.raises(TypeError):
            validate_fields({"count": True}, {}, {"count": int})


class InheritedInstrumentConfigurationTests:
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
            assert config.roles == {"lock_in_amplifier": "detector"}
            assert config.instruments["detector"].driver == "virtual_sr830"
            assert config.instruments["detector"].mode is Mode.VIRTUAL
            assert (
                config.resources["controller"].properties["resource_name"] == "virtual"
            )
