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
[instruments.device_selector]
driver = "direct"
mode = "hardware"
[instruments.device_selector.properties.mapping]
A = [1, 2]
B = [1, 2]

[experiment]
output_directories = ["out"]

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
            config, ScanRequest((Device("device", 1, "A"),), "alice", "batch-1")
        )
        assert resolved.experiment_path == Path("alice", "batch-1")
        assert config.output_directories == (self.root / "out",)
        assert config.write_timeout == 10.0
        assert resolved.wavelengths == (300.0, 300.3, 300.6, 300.9)
        assert resolved.settings["bias"] == 0
        assert config.device_slots == {"A": (1, 2), "B": (1, 2)}

    def test_auto_settle_ignores_invalid_manual_override(self) -> None:
        """Ignore manual settling values while automatic settling is enabled."""
        config = load_experiment_config(self.path)
        resolved = resolve_request(
            config,
            ScanRequest(
                (Device("d", 2, "B"),), "user", "run", {"settling_time_constants": -5}
            ),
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
                    "user",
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
                ScanRequest(
                    (Device("d", 2, "B"),), "user", "run", {"auto_settle": False}
                ),
            )

    def test_rejects_traversal_and_unsafe_names(self, subtests) -> None:
        """Reject user, experiment, and sample names unsafe as path components."""
        config = load_experiment_config(self.path)
        unsafe = (
            "",
            ".",
            "..",
            ".hidden",
            "../escape",
            "a/b",
            "a\\b",
            "with space",
            "colon:name",
            "x" * 65,
            "caf\u00e9",
        )
        for field in ("user", "experiment", "sample"):
            for name in unsafe:
                user = name if field == "user" else "alice"
                experiment = name if field == "experiment" else "run"
                sample = name if field == "sample" else "cell"
                with (
                    subtests.test(field=field, name=name),
                    pytest.raises(ValueError, match="invalid"),
                ):
                    resolve_request(
                        config,
                        ScanRequest((Device(sample, 1, "A"),), user, experiment),
                    )

    def test_accepts_portable_names(self) -> None:
        """Accept letters, digits, dots, underscores, and hyphens up to 64."""
        config = load_experiment_config(self.path)
        for name in ("a", "ref_si", "Run-2.1", "x" * 64, "_tmp"):
            resolved = resolve_request(
                config, ScanRequest((Device(name, 1, "A"),), name, name)
            )
            assert resolved.experiment_path.parts == (name, name)

    def test_output_directories_are_ordered_and_distinct(self, subtests) -> None:
        """Resolve ordered locations and reject empty, repeated, or nested ones."""
        base = self.path.read_text(encoding="utf-8")
        self.path.write_text(
            base.replace(
                'output_directories = ["out"]',
                'output_directories = ["share", "local"]\nwrite_timeout = 2.5',
            ),
            encoding="utf-8",
        )
        config = load_experiment_config(self.path)
        assert config.output_directories == (self.root / "share", self.root / "local")
        assert config.write_timeout == 2.5
        for value, error in (
            ("[]", TypeError),
            ('"out"', TypeError),
            ('["out", "out"]', ValueError),
            ('["out", "out/inner"]', ValueError),
            ('["out/inner", "out"]', ValueError),
        ):
            with subtests.test(value=value), pytest.raises(error):
                self.path.write_text(base.replace('["out"]', value), encoding="utf-8")
                load_experiment_config(self.path)
        for timeout in ("0", "-1", "true"):
            with subtests.test(timeout=timeout), pytest.raises((TypeError, ValueError)):
                self.path.write_text(
                    base.replace(
                        'output_directories = ["out"]',
                        f'output_directories = ["out"]\nwrite_timeout = {timeout}',
                    ),
                    encoding="utf-8",
                )
                load_experiment_config(self.path)

    def test_requires_a_device_selector_mapping(self) -> None:
        """Reject experiment configurations without a device selector."""
        text = self.path.read_text(encoding="utf-8")
        start = text.index("[instruments.device_selector]")
        end = text.index("[experiment]")
        self.path.write_text(text[:start] + text[end:], encoding="utf-8")
        with pytest.raises(ValueError, match="device selector is required"):
            load_experiment_config(self.path)

    def test_rejects_devices_outside_the_mapping(self, subtests) -> None:
        """Reject slots and device numbers that the mapping does not list."""
        config = load_experiment_config(self.path)
        for device in (Device("cell", 3, "A"), Device("cell", 1, "C")):
            with (
                subtests.test(device=device),
                pytest.raises(ValueError, match="not in the device selector mapping"),
            ):
                resolve_request(config, ScanRequest((device,), "user", "run"))

    def test_filters_experiment_before_system_config_parse(self) -> None:
        """Parse only instrument tables through the existing system parser."""
        config = load_experiment_config(self.path)
        assert config.system is not None

    def test_parses_canonical_reference_detector_configuration(self) -> None:
        """Parse detector identity, calibration, and interval assignments."""
        content = self.path.read_text(encoding="utf-8").replace(
            'output_directories = ["out"]\n',
            'output_directories = ["out"]\n'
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
            'output_directories = ["out"]\n',
            'output_directories = ["out"]\n'
            "[experiment.references.Si]\n"
            'calibration_file = "si.csv"\n',
        )
        self.path.write_text(legacy, encoding="utf-8")
        with pytest.raises(ValueError, match="unknown experiment fields: references"):
            load_experiment_config(self.path)

        interval = base.replace(
            'output_directories = ["out"]\n',
            'output_directories = ["out"]\n'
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

    def test_device_requires_valid_slot(self, subtests) -> None:
        """Require an uppercase mounting slot for every device."""
        config = load_experiment_config(self.path)
        for slot in ("a", "AA", "1", cast(str, 1), cast(str, None)):
            with subtests.test(slot=slot), pytest.raises((TypeError, ValueError)):
                resolve_request(
                    config, ScanRequest((Device("device", 1, slot),), "user", "run")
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
            Device("../escape", 1, "A"),
        ):
            with (
                subtests.test(device=device),
                pytest.raises((TypeError, ValueError)),
            ):
                resolve_request(config, ScanRequest((device,), "user", "run"))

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
                resolve_request(config, ScanRequest(devices, "user", "run"))

    def test_same_sample_can_scan_distinct_devices_at_one_slot(self) -> None:
        """Allow two devices on one sample when both use the same slot."""
        config = load_experiment_config(self.path)
        devices = (Device("cell", 1, "A"), Device("cell", 2, "A"))
        resolved = resolve_request(config, ScanRequest(devices, "user", "run"))
        assert resolved.devices == devices

    def test_grouped_settings_map_to_canonical_request_keys(self) -> None:
        """Nested role settings retain the flat scan request key names."""
        config = load_experiment_config(self.path)
        assert config.limits["filter_order"].default == 2
        assert config.limits["chopper_frequency"].default == 100
        assert config.limits["start_nm"].default == 300

    def test_fixed_settings_belong_to_instruments(self) -> None:
        """Instrument settings keep their configured order and reach the role."""
        self.path.write_text(
            self.path.read_text(encoding="utf-8")
            + """
[resources.chopper]
driver = "thorlabs_mc2000b"
[resources.chopper.properties]
resource_name = "ASRL1::INSTR"
[instruments.chopper]
mode = "hardware"
resource = "chopper"
[instruments.chopper.settings]
blade = "MC1F10HP"
reference_input_mode = "internal_outer"
reference_output_mode = "inner"
""",
            encoding="utf-8",
        )
        config = load_experiment_config(self.path)
        assert list(config.instrument_settings("chopper").items()) == [
            ("blade", "MC1F10HP"),
            ("reference_input_mode", "internal_outer"),
            ("reference_output_mode", "inner"),
        ]
        assert dict(config.instrument_settings("lock_in_amplifier")) == {}

    def test_instrument_settings_must_be_scalars(self) -> None:
        """Reject tables or arrays as fixed instrument settings."""
        self.path.write_text(
            self.path.read_text(encoding="utf-8")
            + """
[resources.chopper]
driver = "thorlabs_mc2000b"
[instruments.chopper]
mode = "hardware"
resource = "chopper"
[instruments.chopper.settings]
blade = [1]
""",
            encoding="utf-8",
        )
        with pytest.raises(TypeError, match="blade must be a string"):
            load_experiment_config(self.path)

    @pytest.mark.parametrize(
        ("group", "line"),
        [
            ("chopper", 'blade = "MC1F10HP"'),
            ("lock_in_amplifier", 'reference_trigger = "TTL_RISING_EDGE"'),
            ("current_to_voltage_converter", "remote_sense = true"),
            ("current_to_voltage_converter", "current_range = 0.01"),
            ("monochromator", "default_wavelength = 550.0"),
        ],
    )
    def test_fixed_values_under_experiment_point_to_instruments(
        self, group, line
    ) -> None:
        """Fixed values in experiment.settings fail with guidance to move them."""
        self.path.write_text(
            self.path.read_text(encoding="utf-8")
            + f"\n[experiment.settings.{group}]\n{line}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="instruments.NAME.settings"):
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

    def test_converter_compliance_is_a_runtime_setting(self) -> None:
        """Compliance resolves like other runtime settings, within its limits."""
        self.path.write_text(
            self.path.read_text()
            + "\n[experiment.settings.current_to_voltage_converter.current_compliance]\n"
            + "default = 0.01\nminimum = 0.00000001\nmaximum = 1.05\n"
        )
        config = load_experiment_config(self.path)
        assert config.limits["current_compliance"].maximum == 1.05
        device = (Device("cell", 1, "A"),)
        resolved = resolve_request(config, ScanRequest(device, "user", "run"))
        assert resolved.settings["current_compliance"] == 0.01
        overridden = resolve_request(
            config, ScanRequest(device, "user", "run", {"current_compliance": 0.05})
        )
        assert overridden.settings["current_compliance"] == 0.05
        with pytest.raises(ValueError, match="current_compliance"):
            resolve_request(
                config, ScanRequest(device, "user", "run", {"current_compliance": 2.0})
            )

    def test_led_experiment_settings_hold_only_current(self) -> None:
        """LED currents are runtime values; fixed limits belong to the instrument."""
        base = self.path.read_text()
        current = (
            "\n[experiment.settings.led_drivers.blue.current]\n"
            "default = 0.01\nmaximum = 0.02\n"
        )
        self.path.write_text(base + current)
        config = load_experiment_config(self.path)
        assert config.led_drivers["blue"].current.default == 0.01
        self.path.write_text(
            base
            + "\n[experiment.settings.led_drivers.blue]\nvoltage_limit = 5.0\n"
            + current.replace(
                "\n[experiment.settings.led_drivers.blue.current]",
                "[experiment.settings.led_drivers.blue.current]",
            )
        )
        with pytest.raises(ValueError, match="instruments.blue.settings"):
            load_experiment_config(self.path)

    def test_reference_detector_identities_cannot_be_duplicated(self) -> None:
        """Reject ambiguous calibrations for the same sample and numbered device."""
        text = self.path.read_text()
        for name in ("one", "two"):
            text += f'\n[experiment.reference_detectors.{name}]\nsample_name = "reference_sample"\ndevice_number = 1\ncalibration_file = "calibration.csv"\n'
        self.path.write_text(text)
        with pytest.raises(ValueError, match="duplicate reference device"):
            load_experiment_config(self.path)
