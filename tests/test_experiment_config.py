"""Tests for experiment configuration and request resolution."""

import tempfile
from pathlib import Path
from typing import cast

import pytest

from eqe.experiment.config import (
    Device,
    ScanRequest,
    load_experiment_config,
    resolve_request,
)


class ExperimentConfigTests:
    """Exercise TOML parsing and runtime validation without instruments."""

    def setup_method(self) -> None:
        """Create a temporary installation TOML for each test."""
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / "setup.toml"
        self.path.write_text(
            """
[experiment]
output_directory = "out"
reference_measurement_directory = "refs"

[experiment.settings.current_to_voltage_converter.bias]
default = 0
minimum = -5
maximum = 5
[experiment.settings.monochromator.start_nm]
default = 300
minimum = 200
[experiment.settings.monochromator.stop_nm]
default = 301
maximum = 1000
[experiment.settings.monochromator.step_nm]
default = 0.3
minimum = 0.1
[experiment.settings.lock_in_amplifier.time_constant]
default = 1
[experiment.settings.lock_in_amplifier.filter_order]
default = 2
[experiment.settings.lock_in_amplifier.sample_rate]
default = 10
[experiment.settings.lock_in_amplifier.duration]
default = 0
minimum = 0
maximum = 262128
[experiment.settings.lock_in_amplifier.auto_settle]
default = true
[experiment.settings.lock_in_amplifier.settling_time_constants]
minimum = 0
[experiment.settings.chopper.frequency]
default = 100
""",
            encoding="utf-8",
        )

    def teardown_method(self) -> None:
        """Remove temporary files created by this test case."""
        self.temp.cleanup()

    def test_resolves_defaults_and_decimal_wavelengths(self) -> None:
        """Resolve configured defaults and avoid cumulative float drift."""
        config = load_experiment_config(self.path)
        resolved = resolve_request(
            config, ScanRequest((Device("device", 1, "A"),), "batch/run")
        )
        assert resolved.experiment_folder == (self.root / "out/batch/run").resolve()
        assert resolved.wavelengths == (300.0, 300.3, 300.6, 300.9)
        assert resolved.settings["bias"] == 0
        assert config.reference_measurement_directory == (self.root / "refs").resolve()

    def test_auto_settle_ignores_invalid_manual_override(self) -> None:
        """Ignore manual settling values while automatic settling is enabled."""
        config = load_experiment_config(self.path)
        resolved = resolve_request(
            config,
            ScanRequest((Device("d", 2, "B"),), "run", {"settling_time_constants": -5}),
        )
        assert resolved.settings["settling_time_constants"] is None

    def test_manual_settle_is_checked_when_auto_settle_is_disabled(self) -> None:
        """Apply nonnegative manual settling validation when requested."""
        config = load_experiment_config(self.path)
        with pytest.raises(ValueError):
            resolve_request(
                config,
                ScanRequest(
                    (Device("d", 2, "B"),),
                    "run",
                    {"auto_settle": False, "settling_time_constants": -1},
                ),
            )

    def test_manual_settle_requires_override_without_configured_table(self) -> None:
        """Require explicit settling when manual mode has no configured value."""
        content = self.path.read_text(encoding="utf-8").replace(
            "[experiment.settings.settling_time_constants]\nminimum = 0\n", ""
        )
        self.path.write_text(content, encoding="utf-8")
        config = load_experiment_config(self.path)
        with pytest.raises(ValueError, match="settling_time_constants is required"):
            resolve_request(
                config,
                ScanRequest((Device("d", 2, "B"),), "run", {"auto_settle": False}),
            )

    def test_rejects_traversal_and_unsafe_names(self, subtests) -> None:
        """Reject paths and sample names that could escape their destinations."""
        config = load_experiment_config(self.path)
        for folder, sample in (("../escape", "ok"), ("ok", "../bad")):
            with (
                subtests.test(folder=folder, sample=sample),
                pytest.raises(ValueError),
            ):
                resolve_request(config, ScanRequest((Device(sample, 1, "A"),), folder))

    def test_filters_experiment_before_system_config_parse(self) -> None:
        """Parse only instrument tables through the existing system parser."""
        config = load_experiment_config(self.path)
        assert config.system is not None

    def test_parses_canonical_reference_detector_configuration(self) -> None:
        """Parse detector identity, calibration, and interval assignments."""
        content = self.path.read_text(encoding="utf-8").replace(
            'reference_measurement_directory = "refs"\n',
            'reference_measurement_directory = "refs"\n'
            "[experiment.reference_detectors.Si]\n"
            'sample_name = "reference_sample"\n'
            "device_number = 1\n"
            'calibration_file = "si.csv"\n'
            "[[experiment.intervals]]\n"
            "start_nm = 300\n"
            "stop_nm = 1100\n"
            'reference_detector = "Si"\n',
        )
        self.path.write_text(content, encoding="utf-8")
        config = load_experiment_config(self.path)
        detector = config.reference_detectors["Si"]
        assert detector.calibration_file.name == "si.csv"
        assert (detector.sample_name, detector.device_number) == ("reference_sample", 1)
        assert config.intervals[0].reference_detector == "Si"

    def test_rejects_legacy_reference_names_and_unknown_interval_detectors(
        self,
    ) -> None:
        """Require the canonical calibration collection and interval field names."""
        base = self.path.read_text(encoding="utf-8")
        legacy = base.replace(
            'reference_measurement_directory = "refs"\n',
            'reference_measurement_directory = "refs"\n'
            "[experiment.references.Si]\n"
            'calibration_file = "si.csv"\n',
        )
        self.path.write_text(legacy, encoding="utf-8")
        with pytest.raises(ValueError, match="unknown experiment fields: references"):
            load_experiment_config(self.path)

        interval = base.replace(
            'reference_measurement_directory = "refs"\n',
            'reference_measurement_directory = "refs"\n'
            "[experiment.reference_detectors.Si]\n"
            'sample_name = "reference_sample"\n'
            "device_number = 1\n"
            'calibration_file = "si.csv"\n'
            "[[experiment.intervals]]\n"
            "start_nm = 300\n"
            "stop_nm = 1100\n"
            'detector = "Si"\n',
        )
        self.path.write_text(interval, encoding="utf-8")
        with pytest.raises(
            ValueError, match="requires start_nm, stop_nm, reference_detector"
        ):
            load_experiment_config(self.path)

        self.path.write_text(
            interval.replace('detector = "Si"', 'reference_detector = "Ge"'),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="invalid reference interval"):
            load_experiment_config(self.path)

    def test_device_requires_valid_slot_or_direct_connection(self, subtests) -> None:
        """Allow direct wiring and validate any logical selector slot."""
        config = load_experiment_config(self.path)
        resolved = resolve_request(
            config, ScanRequest((Device("direct", 1, None),), "run")
        )
        assert resolved.devices == (Device("direct", 1, None),)
        for slot in ("a", "AA", "1", cast(str, 1)):
            with subtests.test(slot=slot), pytest.raises((TypeError, ValueError)):
                resolve_request(
                    config, ScanRequest((Device("device", 1, slot),), "run")
                )

    def test_rejects_invalid_physical_coordinates(self, subtests) -> None:
        """Reject invalid slots, unsafe sample names, and invalid device numbers."""
        config = load_experiment_config(self.path)
        for device in (
            Device("device", 1, "a"),
            Device("device", 1, "AA"),
            Device("device", 1, cast(str, 1)),
            Device("device", 0, "A"),
            Device("device", False, "A"),
            Device("../escape", 1),
        ):
            with (
                subtests.test(device=device),
                pytest.raises((TypeError, ValueError)),
            ):
                resolve_request(config, ScanRequest((device,), "run"))

    def test_device_identity_and_invocation_slot_constraints(self, subtests) -> None:
        """Reject repeated device identities and inconsistent slot locations."""
        config = load_experiment_config(self.path)
        first = Device("cell", 1, "A")
        assert first.identifier == "cell_device_1"
        for devices in (
            (first, Device("cell", 1, "B")),
            (first, Device("other", 1, "A")),
            (first, Device("cell", 2, "B")),
        ):
            with subtests.test(devices=devices), pytest.raises(ValueError):
                resolve_request(config, ScanRequest(devices, "run"))

    def test_same_sample_can_scan_distinct_devices_at_one_slot(self) -> None:
        """Allow two devices on one sample when both use the same slot."""
        config = load_experiment_config(self.path)
        devices = (Device("cell", 1, "A"), Device("cell", 2, "A"))
        resolved = resolve_request(config, ScanRequest(devices, "run"))
        assert resolved.devices == devices

    def test_grouped_settings_map_to_canonical_request_keys(self) -> None:
        """Nested role settings retain the flat scan request key names."""
        config = load_experiment_config(self.path)
        assert config.limits["filter_order"].default == 2
        assert config.limits["chopper_frequency"].default == 100
        assert config.limits["start_nm"].default == 300

    def test_parses_fixed_chopper_settings(self) -> None:
        """Preserve configured chopper installation settings as strings."""
        content = self.path.read_text(encoding="utf-8").replace(
            "[experiment.settings.chopper.frequency]\ndefault = 100",
            "[experiment.settings.chopper]\n"
            'blade = "MC1F10HP"\n'
            'reference_input_mode = "internal_outer"\n'
            'reference_output_mode = "inner"\n'
            "[experiment.settings.chopper.frequency]\ndefault = 100",
        )
        self.path.write_text(content, encoding="utf-8")
        config = load_experiment_config(self.path)
        assert dict(config.chopper_settings) == {
            "blade": "MC1F10HP",
            "reference_input_mode": "internal_outer",
            "reference_output_mode": "inner",
        }

    def test_rejects_unknown_or_non_string_chopper_settings(self) -> None:
        """Reject misspelled chopper fields and invalid fixed setting values."""
        content = self.path.read_text(encoding="utf-8").replace(
            "[experiment.settings.chopper.frequency]",
            '[experiment.settings.chopper]\nblade = "MC1F10HP"\n'
            "[experiment.settings.chopper.frequency]",
        )
        self.path.write_text(
            content.replace('blade = "MC1F10HP"', 'blade_name = "MC1F10HP"'),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="unknown settings.chopper fields"):
            load_experiment_config(self.path)

        self.path.write_text(
            content.replace('blade = "MC1F10HP"', "blade = 3"),
            encoding="utf-8",
        )
        with pytest.raises(TypeError, match="blade must be a nonempty string"):
            load_experiment_config(self.path)

    def test_rejects_old_flat_setting_and_unknown_group_fields(self) -> None:
        """Reject deprecated flat keys and misspelled grouped setting names."""
        flat = self.path.read_text(encoding="utf-8").replace(
            "[experiment.settings.lock_in_amplifier.filter_order]",
            "[experiment.settings.filter_order]",
        )
        self.path.write_text(flat, encoding="utf-8")
        with pytest.raises(ValueError, match="unknown settings groups"):
            load_experiment_config(self.path)

        grouped = flat.replace(
            "[experiment.settings.filter_order]",
            "[experiment.settings.lock_in_amplifier.filter_order]",
        ).replace(
            "[experiment.settings.lock_in_amplifier.filter_order]\ndefault = 2",
            "[experiment.settings.lock_in_amplifier.filter_order]\ndefault = 2\n[experiment.settings.lock_in_amplifier]\nfilter_oder = 3",
        )
        self.path.write_text(grouped, encoding="utf-8")
        with pytest.raises(
            ValueError, match="unknown settings.lock_in_amplifier fields"
        ):
            load_experiment_config(self.path)

    def test_sr830_trigger_and_notch_setup_settings(self) -> None:
        """Retain SR830-specific setup values for explicit property assignment."""
        text = self.path.read_text()
        text += '\n[experiment.settings.lock_in_amplifier]\nreference_trigger = "TTL_RISING_EDGE"\nline_notch_filter = "BOTH"\nauto_range_mode = "custom"\n'
        self.path.write_text(text)
        config = load_experiment_config(self.path)
        assert (
            config.lock_in_amplifier_settings["reference_trigger"] == "TTL_RISING_EDGE"
        )
        assert config.lock_in_amplifier_settings["line_notch_filter"] == "BOTH"
        assert config.lock_in_amplifier_settings["auto_range_mode"] == "custom"

    def test_converter_current_range_is_an_explicit_setup_setting(self) -> None:
        """Retain a current range for assignment after the resource connects."""
        self.path.write_text(
            self.path.read_text()
            + "\n[experiment.settings.current_to_voltage_converter]\ncurrent_range = 0.01\ncurrent_compliance = 0.02\n"
        )
        config = load_experiment_config(self.path)
        assert config.current_to_voltage_converter_settings["current_range"] == 0.01
        assert "current_range" not in config.limits
        assert (
            config.current_to_voltage_converter_settings["current_compliance"] == 0.02
        )
        names = tuple(config.current_to_voltage_converter_settings)
        assert names.index("current_compliance") < names.index("current_range")

    def test_led_protection_limits_are_explicit_positive_setup_values(self) -> None:
        """Accept independent protection thresholds and reject zero trip limits."""
        base = self.path.read_text()
        settings = (
            "\n[experiment.settings.led_drivers.blue]\nvoltage_limit = 5.0\n"
            "overvoltage_limit = 5.5\novercurrent_limit = 0.025\n"
            "[experiment.settings.led_drivers.blue.current]\ndefault = 0.01\nmaximum = 0.02\n"
        )
        self.path.write_text(base + settings)
        config = load_experiment_config(self.path)
        assert config.led_drivers["blue"].overvoltage_limit == 5.5
        assert config.led_drivers["blue"].overcurrent_limit == 0.025
        self.path.write_text(
            base
            + settings.replace("overcurrent_limit = 0.025", "overcurrent_limit = 0")
        )
        with pytest.raises(ValueError, match="overcurrent_limit must be positive"):
            load_experiment_config(self.path)

    def test_reference_detector_identities_cannot_be_duplicated(self) -> None:
        """Reject ambiguous calibrations for the same sample and numbered device."""
        text = self.path.read_text()
        for name in ("one", "two"):
            text += f'\n[experiment.reference_detectors.{name}]\nsample_name = "reference_sample"\ndevice_number = 1\ncalibration_file = "calibration.csv"\n'
        self.path.write_text(text)
        with pytest.raises(ValueError, match="duplicate reference device"):
            load_experiment_config(self.path)
