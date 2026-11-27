"""Tests for experiment configuration and request resolution."""

import tempfile
import unittest
from pathlib import Path
from typing import cast

from eqe.experiment.config import (
    ScanRequest,
    ScanTarget,
    load_experiment_config,
    resolve_request,
)


class ExperimentConfigTests(unittest.TestCase):
    """Exercise TOML parsing and runtime validation without instruments."""

    def setUp(self) -> None:
        """Create a temporary installation TOML for each test."""
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / "setup.toml"
        self.path.write_text(
            """
[experiment]
output_directory = "out"
reference_measurement_directory = "refs"

[experiment.settings.converter.bias]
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
[experiment.settings.lock_in.time_constant]
default = 1
[experiment.settings.lock_in.filter_order]
default = 2
[experiment.settings.lock_in.sample_rate]
default = 10
[experiment.settings.lock_in.duration]
default = 0
minimum = 0
maximum = 262128
[experiment.settings.lock_in.auto_settle]
default = true
[experiment.settings.lock_in.settling_time_constants]
minimum = 0
[experiment.settings.chopper.frequency]
default = 100
""",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        """Remove temporary files created by this test case."""
        self.temp.cleanup()

    def test_resolves_defaults_and_decimal_wavelengths(self) -> None:
        """Resolve configured defaults and avoid cumulative float drift."""
        config = load_experiment_config(self.path)
        resolved = resolve_request(
            config, ScanRequest((ScanTarget("device", "A", 1),), "batch/run")
        )
        self.assertEqual(
            resolved.experiment_folder, (self.root / "out/batch/run").resolve()
        )
        self.assertEqual(resolved.wavelengths, (300.0, 300.3, 300.6, 300.9))
        self.assertEqual(resolved.settings["bias"], 0)
        self.assertEqual(
            config.reference_measurement_directory, (self.root / "refs").resolve()
        )

    def test_auto_settle_ignores_invalid_manual_override(self) -> None:
        """Ignore manual settling values while automatic settling is enabled."""
        config = load_experiment_config(self.path)
        resolved = resolve_request(
            config,
            ScanRequest(
                (ScanTarget("d", "B", 2),), "run", {"settling_time_constants": -5}
            ),
        )
        self.assertIsNone(resolved.settings["settling_time_constants"])

    def test_manual_settle_is_checked_when_auto_settle_is_disabled(self) -> None:
        """Apply nonnegative manual settling validation when requested."""
        config = load_experiment_config(self.path)
        with self.assertRaises(ValueError):
            resolve_request(
                config,
                ScanRequest(
                    (ScanTarget("d", "B", 2),),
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
        with self.assertRaisesRegex(ValueError, "settling_time_constants is required"):
            resolve_request(
                config,
                ScanRequest((ScanTarget("d", "B", 2),), "run", {"auto_settle": False}),
            )

    def test_rejects_traversal_and_unsafe_names(self) -> None:
        """Reject paths and sample names that could escape their destinations."""
        config = load_experiment_config(self.path)
        for folder, sample in (("../escape", "ok"), ("ok", "../bad")):
            with (
                self.subTest(folder=folder, sample=sample),
                self.assertRaises(ValueError),
            ):
                resolve_request(
                    config, ScanRequest((ScanTarget(sample, "A", 1),), folder)
                )

    def test_filters_experiment_before_system_config_parse(self) -> None:
        """Parse only instrument tables through the existing system parser."""
        config = load_experiment_config(self.path)
        self.assertIsNotNone(config.system)

    def test_accepts_unselected_target_and_requires_coordinate_pair(self) -> None:
        """Allow direct targets and require selector coordinates as a pair."""
        config = load_experiment_config(self.path)
        resolved = resolve_request(config, ScanRequest((ScanTarget("direct"),), "run"))
        self.assertEqual(resolved.samples, (ScanTarget("direct"),))
        for sample in (
            ScanTarget("device", "A"),
            ScanTarget("device", None, 1),
        ):
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                resolve_request(config, ScanRequest((sample,), "run"))

    def test_rejects_invalid_physical_coordinates(self) -> None:
        """Reject invalid sample letters and nonpositive or boolean devices."""
        config = load_experiment_config(self.path)
        for sample in (
            ScanTarget("device", "a", 1),
            ScanTarget("device", "AA", 1),
            ScanTarget("device", cast(str, 1), 1),
            ScanTarget("device", "A", 0),
            ScanTarget("device", "A", False),
        ):
            with (
                self.subTest(sample=sample),
                self.assertRaises((TypeError, ValueError)),
            ):
                resolve_request(config, ScanRequest((sample,), "run"))

    def test_grouped_settings_map_to_canonical_request_keys(self) -> None:
        """Nested role settings retain the flat scan request key names."""
        config = load_experiment_config(self.path)
        self.assertEqual(config.limits["filter_order"].default, 2)
        self.assertEqual(config.limits["chopper_frequency"].default, 100)
        self.assertEqual(config.limits["start_nm"].default, 300)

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
        self.assertEqual(
            dict(config.chopper_settings),
            {
                "blade": "MC1F10HP",
                "reference_input_mode": "internal_outer",
                "reference_output_mode": "inner",
            },
        )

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
        with self.assertRaisesRegex(ValueError, "unknown settings.chopper fields"):
            load_experiment_config(self.path)

        self.path.write_text(
            content.replace('blade = "MC1F10HP"', "blade = 3"),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(TypeError, "blade must be a nonempty string"):
            load_experiment_config(self.path)

    def test_rejects_old_flat_setting_and_unknown_group_fields(self) -> None:
        """Reject deprecated flat keys and misspelled grouped setting names."""
        flat = self.path.read_text(encoding="utf-8").replace(
            "[experiment.settings.lock_in.filter_order]",
            "[experiment.settings.filter_order]",
        )
        self.path.write_text(flat, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unknown settings groups"):
            load_experiment_config(self.path)

        grouped = flat.replace(
            "[experiment.settings.filter_order]",
            "[experiment.settings.lock_in.filter_order]",
        ).replace(
            "[experiment.settings.lock_in.filter_order]\ndefault = 2",
            "[experiment.settings.lock_in.filter_order]\ndefault = 2\n[experiment.settings.lock_in]\nfilter_oder = 3",
        )
        self.path.write_text(grouped, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unknown settings.lock_in fields"):
            load_experiment_config(self.path)


if __name__ == "__main__":
    unittest.main()

    def test_sr830_trigger_and_notch_setup_settings(self) -> None:
        """Retain SR830-specific setup values for explicit property assignment."""
        text = self.path.read_text()
        text += '\n[experiment.settings.lock_in]\nreference_trigger = "TTL_RISING_EDGE"\nline_notch_filter = "BOTH"\nauto_range_mode = "custom"\n'
        self.path.write_text(text)
        config = load_experiment_config(self.path)
        self.assertEqual(
            config.lock_in_settings["reference_trigger"], "TTL_RISING_EDGE"
        )
        self.assertEqual(config.lock_in_settings["line_notch_filter"], "BOTH")
        self.assertEqual(config.lock_in_settings["auto_range_mode"], "custom")
