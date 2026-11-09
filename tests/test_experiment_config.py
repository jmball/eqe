"""Tests for experiment configuration and request resolution."""

import tempfile
import unittest
from pathlib import Path

from eqe.experiment.config import (
    Sample,
    ScanRequest,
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

[experiment.slots]
left = "A"
right = "B"

[experiment.settings.bias]
default = 0
minimum = -5
maximum = 5
[experiment.settings.start_nm]
default = 300
minimum = 200
[experiment.settings.stop_nm]
default = 301
maximum = 1000
[experiment.settings.step_nm]
default = 0.3
minimum = 0.1
[experiment.settings.time_constant]
default = 1
[experiment.settings.filter_order]
default = 2
[experiment.settings.sample_rate]
default = 10
[experiment.settings.duration]
default = 0
minimum = 0
maximum = 262128
[experiment.settings.auto_settle]
default = true
[experiment.settings.settling_time_constants]
minimum = 0
[experiment.settings.chopper_frequency]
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
            config, ScanRequest((Sample("device", "left"),), "batch/run")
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
                (Sample("d", "right"),), "run", {"settling_time_constants": -5}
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
                    (Sample("d", "right"),),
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
                ScanRequest((Sample("d", "right"),), "run", {"auto_settle": False}),
            )

    def test_rejects_traversal_and_unsafe_names(self) -> None:
        """Reject paths and sample names that could escape their destinations."""
        config = load_experiment_config(self.path)
        for folder, sample in (("../escape", "ok"), ("ok", "../bad")):
            with (
                self.subTest(folder=folder, sample=sample),
                self.assertRaises(ValueError),
            ):
                resolve_request(config, ScanRequest((Sample(sample, "left"),), folder))

    def test_filters_experiment_before_system_config_parse(self) -> None:
        """Parse only instrument tables through the existing system parser."""
        config = load_experiment_config(self.path)
        self.assertIsNotNone(config.system)


if __name__ == "__main__":
    unittest.main()
