"""Keep the hardware and virtual experiment templates aligned."""

import copy
import tomllib
from pathlib import Path

from eqe.configuration import load_toml
from eqe.experiment import load_experiment_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ExampleConfigurationTests:
    """Check that virtual execution exercises the hardware template's settings."""

    def test_templates_differ_only_in_resources_modes_and_output_paths(self) -> None:
        """Retain the same role selection, construction parameters, and scan policy."""
        hardware = load_toml(EXAMPLES / "experiment.toml").data
        virtual = load_toml(EXAMPLES / "virtual-experiment.toml").data
        assert "roles" not in hardware
        assert "roles" not in virtual
        with (EXAMPLES / "virtual-experiment.toml").open("rb") as stream:
            overrides = tomllib.load(stream)
        assert overrides["extends"] == "experiment.toml"
        assert "settings" not in overrides["experiment"]
        assert set(hardware["resources"]) == set(virtual["resources"])
        for resource in virtual["resources"].values():
            assert resource["driver"].startswith("virtual_")
        for resource in hardware["resources"].values():
            assert not resource["driver"].startswith("virtual_")
        instruments = copy.deepcopy(hardware["instruments"])
        for name, instrument in instruments.items():
            assert instrument.pop("mode") == "hardware"
            virtual_instrument = dict(virtual["instruments"][name])
            assert virtual_instrument.pop("mode") == "virtual"
            assert instrument == virtual_instrument
        experiment = dict(hardware["experiment"])
        virtual_experiment = dict(virtual["experiment"])
        assert experiment.pop("output_directories") != virtual_experiment.pop(
            "output_directories"
        )
        assert experiment == virtual_experiment

    def test_both_templates_load_without_hardware(self, subtests) -> None:
        """Validate example schemas and referenced calibration files without connecting."""
        for name in ("experiment.toml", "virtual-experiment.toml"):
            with subtests.test(name=name):
                config = load_experiment_config(EXAMPLES / name)
                assert len(config.led_drivers) == 3
                assert set(config.reference_detectors) == {"ref_si", "ref_ge"}
                assert {
                    (reference.sample_name, reference.device_number)
                    for reference in config.reference_detectors.values()
                } == {("ref_si", 1), ("ref_ge", 1)}
                assert config.device_slots == {"A": (1, 2, 3, 4, 5, 6)}
                for reference in config.reference_detectors.values():
                    assert reference.calibration_file.is_file()
