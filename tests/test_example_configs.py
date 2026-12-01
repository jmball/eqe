"""Keep the hardware and virtual experiment templates aligned."""

import copy
import tomllib
import unittest
from pathlib import Path

from eqe.configuration import load_toml
from eqe.experiment import load_experiment_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ExampleConfigurationTests(unittest.TestCase):
    """Check that virtual execution exercises the hardware template's settings."""

    def test_templates_differ_only_in_resources_modes_and_output_paths(self) -> None:
        """Retain the same role selection, construction parameters, and scan policy."""
        hardware = load_toml(EXAMPLES / "experiment.toml").data
        virtual = load_toml(EXAMPLES / "virtual-experiment.toml").data
        self.assertNotIn("roles", hardware)
        self.assertNotIn("roles", virtual)
        with (EXAMPLES / "virtual-experiment.toml").open("rb") as stream:
            overrides = tomllib.load(stream)
        self.assertEqual(overrides["extends"], "experiment.toml")
        self.assertNotIn("settings", overrides["experiment"])
        self.assertEqual(set(hardware["resources"]), set(virtual["resources"]))
        for resource in virtual["resources"].values():
            self.assertTrue(resource["driver"].startswith("virtual_"))
        for resource in hardware["resources"].values():
            self.assertFalse(resource["driver"].startswith("virtual_"))
        instruments = copy.deepcopy(hardware["instruments"])
        for name, instrument in instruments.items():
            self.assertEqual(instrument.pop("mode"), "hardware")
            virtual_instrument = dict(virtual["instruments"][name])
            self.assertEqual(virtual_instrument.pop("mode"), "virtual")
            self.assertEqual(instrument, virtual_instrument)
        experiment = dict(hardware["experiment"])
        virtual_experiment = dict(virtual["experiment"])
        for name in ("output_directory", "reference_measurement_directory"):
            self.assertNotEqual(experiment.pop(name), virtual_experiment.pop(name))
        self.assertEqual(experiment, virtual_experiment)

    def test_both_templates_load_without_hardware(self) -> None:
        """Validate example schemas and referenced calibration files without connecting."""
        for name in ("experiment.toml", "virtual-experiment.toml"):
            with self.subTest(name=name):
                config = load_experiment_config(EXAMPLES / name)
                self.assertEqual(len(config.led_drivers), 3)
                self.assertEqual(set(config.reference_detectors), {"ref_si", "ref_ge"})
                self.assertEqual(
                    {
                        (reference.sample_name, reference.device_number)
                        for reference in config.reference_detectors.values()
                    },
                    {("reference_sample", 1), ("reference_sample", 2)},
                )
                for reference in config.reference_detectors.values():
                    self.assertTrue(reference.calibration_file.is_file())
