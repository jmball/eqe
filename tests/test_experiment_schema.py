"""Tests for generated field descriptions and complete form validation."""

import json
from pathlib import Path

import pytest

from eqe.experiment.config import (
    SETTING_FIELDS,
    Device,
    ScanRequest,
    check_request,
    load_experiment_config,
)
from eqe.experiment.schema import check_form, settings_schema, utilities_schema

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def config():
    """Load the hardware example without connecting.

    Returns
    -------
    ExperimentConfig
        Example configuration.
    """
    return load_experiment_config(EXAMPLES / "experiment.toml")


def form(config, **values):
    """Check a valid single-device form with the given setting overrides.

    Parameters
    ----------
    config : ExperimentConfig
        Loaded configuration.
    **values : object
        Overrides keyed by setting path with dots replaced by double
        underscores.

    Returns
    -------
    dict
        check_form result.
    """
    return check_form(
        config,
        devices=[Device("cell", 1, "A")],
        user_name="alice",
        experiment_id="run-1",
        values={key.replace("__", "."): value for key, value in values.items()},
    )


class SchemaTests:
    """Check descriptions follow configuration and validation is complete."""

    def test_settings_schema_lists_every_configured_setting(self, config) -> None:
        """Every runtime setting and LED current is described once, as JSON."""
        groups = settings_schema(config)
        json.dumps(groups)
        assert [group["name"] for group in groups] == [
            "lock_in_amplifier",
            "current_to_voltage_converter",
            "monochromator",
            "chopper",
            "led_drivers",
        ]
        fields = {field["path"]: field for group in groups for field in group["fields"]}
        expected = {
            f"{group}.{name}"
            for group, entries in SETTING_FIELDS.items()
            for name in entries
        } | {f"led_drivers.{name}.current" for name in config.led_drivers}
        assert set(fields) == expected
        assert fields["chopper.frequency"] == {
            "path": "chopper.frequency",
            "label": "Frequency",
            "unit": "Hz",
            "type": "float",
            "default": 137.0,
            "minimum": 20.0,
            "maximum": 1000.0,
            "choices": [],
        }
        assert fields["lock_in_amplifier.filter_order"]["type"] == "int"
        assert fields["lock_in_amplifier.filter_order"]["choices"] == [1, 2, 3, 4]
        assert fields["lock_in_amplifier.auto_settle"]["type"] == "bool"
        assert fields["led_drivers.bias_light_2.current"]["label"] == (
            "bias_light_2 current"
        )
        assert all(field["label"] for field in fields.values())

    def test_optional_settings_are_omitted_when_not_configured(self, tmp_path) -> None:
        """Generated groups follow the configuration, not a fixed list."""
        text = (EXAMPLES / "experiment.toml").read_text(encoding="utf-8")
        start = text.index(
            "[experiment.settings.current_to_voltage_converter.current_compliance]"
        )
        end = text.index("[experiment.settings.current_to_voltage_converter.bias]")
        text = text[:start] + text[end:]
        for name in ("bias_light", "bias_light_2", "bias_light_3"):
            start = text.index(f"[experiment.settings.led_drivers.{name}.current]")
            end = text.index("maximum = 0.02\n", start) + len("maximum = 0.02\n")
            text = text[:start] + text[end:]
        (tmp_path / "setup.toml").write_text(text, encoding="utf-8")
        for name in ("reference-si.csv", "reference-ge.csv"):
            (tmp_path / name).write_bytes((EXAMPLES / name).read_bytes())
        reduced = load_experiment_config(tmp_path / "setup.toml")
        groups = settings_schema(reduced)
        assert "led_drivers" not in [group["name"] for group in groups]
        paths = {field["path"] for group in groups for field in group["fields"]}
        assert "current_to_voltage_converter.current_compliance" not in paths

    def test_utilities_schema_follows_configuration(self, config) -> None:
        """Configured utility fields are described with limits and types."""
        utilities = utilities_schema(config)
        assert [utility["name"] for utility in utilities] == [
            "monochromator",
            "chopper",
        ]
        chopper = utilities[1]["fields"]
        assert [field["path"] for field in chopper] == ["frequency", "enabled"]
        assert chopper[1]["type"] == "bool" and chopper[1]["default"] is False
        assert chopper[1]["choices"] == []

    def test_valid_form_reports_points_and_active_fields(self, config) -> None:
        """A valid form resolves and reports the number of wavelengths."""
        result = form(config, monochromator__stop_nm=510.0, monochromator__step_nm=5)
        assert result["ok"] is True
        assert result["points"] == 3
        assert result["fields"]["lock_in_amplifier.settling_time_constants"] == {
            "active": False,
            "errors": [],
        }
        assert all(not errors for errors in result["errors"].values())

    def test_dependency_follows_automatic_settling(self, config) -> None:
        """Manual settling becomes active and validated when auto is off."""
        ignored = form(config, lock_in_amplifier__settling_time_constants=-1.0)
        assert ignored["ok"] is True
        result = form(
            config,
            lock_in_amplifier__auto_settle=False,
            lock_in_amplifier__settling_time_constants=-1.0,
        )
        field = result["fields"]["lock_in_amplifier.settling_time_constants"]
        assert field["active"] is True
        assert result["ok"] is False and field["errors"]

    def test_all_errors_are_reported_together(self, config) -> None:
        """Field, form, and name errors are collected in one check."""
        result = check_form(
            config,
            devices=[Device("cell", 9, "A")],
            user_name="a b",
            experiment_id="",
            values={
                "monochromator.start_nm": 900.0,
                "monochromator.stop_nm": 600.0,
                "chopper.frequency": 5000.0,
                "led_drivers.bias_light.current": 1.0,
                "lock_in_amplifier.duration": 262128.0,
                "nonexistent.field": 1,
            },
            record_capacity=16383,
        )
        assert result["ok"] is False and result["points"] is None
        fields = result["fields"]
        assert fields["chopper.frequency"]["errors"]
        assert fields["led_drivers.bias_light.current"]["errors"]
        assert "record limit" in " ".join(
            fields["lock_in_amplifier.duration"]["errors"]
        )
        errors = result["errors"]
        assert errors["devices"] and errors["user_name"] and errors["experiment_id"]
        assert any("start_nm <= stop_nm" in item for item in errors["request"])
        assert any("nonexistent.field" in item for item in errors["request"])

    def test_record_length_is_checked_only_with_a_capacity(self, config) -> None:
        """Without a capacity from an adapter, record length is not guessed."""
        long_record = {"lock_in_amplifier.duration": 1000.0}
        unchecked = form(config, **{"lock_in_amplifier__duration": 1000.0})
        assert unchecked["ok"] is True
        checked = check_form(
            config,
            devices=[Device("cell", 1, "A")],
            user_name="alice",
            experiment_id="run-1",
            values=long_record,
            record_capacity=1000,
        )
        errors = checked["fields"]["lock_in_amplifier.duration"]["errors"]
        assert "1000-pair record limit" in errors[0]
        assert "maximum duration is 7.8125 s" in errors[0]

    def test_check_request_collects_errors_in_order(self, config) -> None:
        """resolve_request's first error is the first collected one."""
        check = check_request(
            config,
            ScanRequest(
                (Device("cell", 1, "A"),),
                "alice",
                "run",
                {"bias": 5.0, "step_nm": 0.0},
            ),
        )
        assert [key for key, _ in check.errors] == ["bias", "step_nm"]
        assert check.resolved is None
        assert set(check.messages()) == {"bias", "step_nm"}
