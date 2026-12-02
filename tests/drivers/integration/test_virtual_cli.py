"""Run the public CLI with production virtual instruments and inspect its files.

These are application integration tests, not fixtures borrowed from driver
repositories. The hardware extra supplies the public virtual implementations.
"""

import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from eqe.experiment import load_experiment_config
from eqe.instruments.config import Mode

ROOT = Path(__file__).resolve().parents[3]


class VirtualCLITests:
    """Exercise factory dispatch, sessions, acquisition, calibration, and storage."""

    @pytest.fixture(autouse=True)
    def prepare(self, tmp_path: Path) -> None:
        """Copy the all-virtual setup into a temporary, isolated output tree.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Per-test directory supplied by pytest.
        """
        self.directory = tmp_path
        self.config_path = self.directory / "setup.toml"
        shutil.copy2(ROOT / "examples/virtual-experiment.toml", self.config_path)
        shutil.copy2(
            ROOT / "examples/experiment.toml", self.directory / "experiment.toml"
        )
        shutil.copy2(
            ROOT / "examples/reference-si.csv",
            self.directory / "reference-si.csv",
        )
        shutil.copy2(
            ROOT / "examples/reference-ge.csv",
            self.directory / "reference-ge.csv",
        )
        self.config = load_experiment_config(self.config_path)
        assert len(self.config.system.roles) == 5
        assert set(self.config.led_drivers) == {
            "bias_light",
            "bias_light_2",
            "bias_light_3",
        }
        for instrument in self.config.system.instruments.values():
            assert instrument.mode == Mode.VIRTUAL
            assert instrument.driver.startswith("virtual_")
        for resource in self.config.system.resources.values():
            assert resource.driver.startswith("virtual_")

    def _run(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Execute the real example entry point without mocks or live resources.

        Parameters
        ----------
        *arguments : str
            Subcommand and arguments after the configuration override.

        Returns
        -------
        subprocess.CompletedProcess
            The successful process with captured text output.
        """
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "examples/experiment_cli.py"),
                "--config",
                str(self.config_path),
                *arguments,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result

    def _check_scan(self, duration: float) -> None:
        """Check raw records and transparent EQE calculation for two sample scans.

        Parameters
        ----------
        duration : float
            Seconds of buffered acquisition; zero requests a single pair.
        """
        # One slot holds one sample per run, so the reference and DUT are
        # measured in consecutive runs of the same experiment.
        for device in ("ref_si:1:A", "sample:1:A"):
            self._run(
                "scan",
                "--user-name",
                "operator",
                "--experiment-id",
                "smoke",
                "--device",
                device,
                "--duration",
                str(duration),
                "--bias",
                "0.1",
                "--led-bias_light-current",
                "0.01",
                "--led-bias_light_2-current",
                "0.005",
                "--led-bias_light_3-current",
                "0.015",
            )
        parent = self.config.output_directories[0] / "operator" / "smoke"
        reference = next(parent.glob("*_ref_si_device_1"))
        dut = next(parent.glob("*_sample_device_1"))
        expected_count = max(1, math.ceil(duration * 128))
        for directory, suffix in ((reference, "ref"), (dut, "eqe")):
            metadata = json.loads((directory / "metadata.json").read_text())
            assert metadata["status"] == "complete"
            assert metadata["format_version"] == 3
            assert metadata["user_name"] == "operator"
            assert metadata["experiment_id"] == "smoke"
            # The compliance default selects the Keithley's 10 mA range.
            assert math.isclose(metadata["converter_current_range_a"], 0.0105)
            assert metadata["instrument_settings"]["chopper"]["blade"] == "MC1F10HP"
            assert "sample_name" in metadata
            assert "device_number" in metadata
            assert "slot" in metadata
            assert "sample" not in metadata
            identity = ("ref_si", 1, "A") if suffix == "ref" else ("sample", 1, "A")
            assert (
                metadata["sample_name"],
                metadata["device_number"],
                metadata["slot"],
            ) == identity
            for point in metadata["points"]:
                assert set(point["auxiliary"]) == {"aux1", "aux2", "aux3", "aux4"}
            assert metadata["contains_simulation"]
            assert set(metadata["instrument_modes"].values()) == {"virtual"}
            assert len(metadata["instrument_modes"]) == len(
                self.config.system.roles
            ) + len(self.config.led_drivers)
            assert metadata["led_currents_a"] == {
                "bias_light": 0.01,
                "bias_light_2": 0.005,
                "bias_light_3": 0.015,
            }
            with next(directory.glob(f"*.{suffix}.tsv")).open(newline="") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            assert [float(row["wavelength_nm"]) for row in rows] == [500, 501]
            for row, point in zip(rows, metadata["points"], strict=True):
                with (directory / point["samples_file"]).open(newline="") as stream:
                    samples = list(csv.DictReader(stream, delimiter="\t"))
                assert len(samples) == expected_count
                x = math.fsum(float(sample["x_v"]) for sample in samples) / len(samples)
                y = math.fsum(float(sample["y_v"]) for sample in samples) / len(samples)
                assert float(row["x_v"]) == pytest.approx(x)
                assert float(row["y_v"]) == pytest.approx(y)
                assert float(row["r_v"]) == pytest.approx(math.hypot(x, y))
                assert float(row["current_a"]) == pytest.approx(
                    float(row["r_v"]) / 1000
                )
                if suffix == "eqe":
                    expected = (
                        float(row["reference_eqe"])
                        * float(row["current_a"])
                        / float(row["reference_current_a"])
                    )
                    assert math.isfinite(float(row["eqe"]))
                    assert float(row["eqe"]) == pytest.approx(expected)
                else:
                    assert "eqe" not in row
            assert (directory / "configuration.toml").is_file()
            sources = directory / "configuration-sources"
            assert {path.name for path in sources.iterdir()} == {
                "experiment.toml",
                "setup.toml",
            }
            assert (
                sources / "setup.toml"
            ).read_bytes() == self.config_path.read_bytes()
            resolved = json.loads(
                (directory / "configuration.resolved.json").read_text()
            )
            assert "extends" not in resolved
            assert (
                resolved["experiment"]["settings"]["current_to_voltage_converter"][
                    "current_compliance"
                ]["default"]
                == 0.01
            )
            assert "roles" not in resolved
            assert resolved["resources"]["lock_in"]["driver"] == "virtual_sr830"
            assert (
                resolved["instruments"]["lock_in"]["settings"]["auto_range_mode"]
                == "custom"
            )
        copied_reference = dut / "references" / reference.name
        assert (copied_reference / "detector_eqe.csv").is_file()
        assert len(list((copied_reference / "samples").glob("*.tsv"))) == 2

    def test_buffered_reference_and_dut(self) -> None:
        """The configured CLI saves full timed records and calibrated DUT results."""
        self._check_scan(0.02)

    def test_snapshot_reference_and_dut(self) -> None:
        """The same CLI configuration supports duration-zero one-shot acquisition."""
        self._check_scan(0)

    def test_unavailable_save_location_warns_once_and_saves_elsewhere(self) -> None:
        """A missing primary location gives one CLI warning; the copy is local."""
        text = self.config_path.read_text(encoding="utf-8")
        self.config_path.write_text(
            text.replace(
                'output_directories = ["virtual-measurements"]',
                'output_directories = ["share", "local"]',
            ),
            encoding="utf-8",
        )
        (self.directory / "share").write_text("unmounted share")
        result = self._run(
            "scan",
            "--user-name",
            "operator",
            "--experiment-id",
            "fallback",
            "--device",
            "ref_si:1:A",
            "--duration",
            "0",
        )
        warnings = [
            line for line in result.stderr.splitlines() if line.startswith("warning:")
        ]
        assert len(warnings) == 1
        assert "share" in warnings[0]
        (metadata,) = (self.directory / "local").rglob("metadata.json")
        saved = json.loads(metadata.read_text())
        assert saved["status"] == "complete"
        assert list(saved["unavailable_save_locations"]) == [
            str(self.directory / "share")
        ]

    def test_utility_commands(self) -> None:
        """Utility commands connect only the requested virtual roles."""
        started = self._run("utility", "chopper", "--frequency", "173", "--enabled")
        assert "chopper: {'frequency': 173.0, 'enabled': True}" in started.stdout
        moved = self._run("utility", "monochromator", "--wavelength", "600")
        assert "monochromator: {'wavelength': 600.0}" in moved.stdout
        stopped = self._run("utility", "chopper")
        assert "chopper: {'frequency': 280.0, 'enabled': False}" in stopped.stdout
        assert not self.config.output_directories[0].exists()

    def test_silicon_and_germanium_reference_boundary(self) -> None:
        """The configured Si and Ge references calibrate their wavelength ranges."""
        self._run(
            "scan",
            "--user-name",
            "operator",
            "--experiment-id",
            "si-ge",
            "--device",
            "ref_si:1:A",
            "--start-nm",
            "1099",
            "--stop-nm",
            "1100",
            "--duration",
            "0",
        )
        self._run(
            "scan",
            "--user-name",
            "operator",
            "--experiment-id",
            "si-ge",
            "--device",
            "ref_ge:1:A",
            "--start-nm",
            "1100",
            "--stop-nm",
            "1101",
            "--duration",
            "0",
        )
        self._run(
            "scan",
            "--user-name",
            "operator",
            "--experiment-id",
            "si-ge",
            "--device",
            "boundary_sample:3:A",
            "--start-nm",
            "1099",
            "--stop-nm",
            "1101",
            "--duration",
            "0",
        )

        parent = self.config.output_directories[0] / "operator" / "si-ge"
        dut = next(parent.glob("*_boundary_sample_device_3"))
        reference_samples = {
            json.loads((path / "metadata.json").read_text())["sample_name"]
            for path in parent.glob("*_ref_*_device_1")
        }
        assert reference_samples == {"ref_si", "ref_ge"}
        metadata = json.loads((dut / "metadata.json").read_text())
        assert set(metadata["references"]) == {"ref_si", "ref_ge"}
        with next(dut.glob("*.eqe.tsv")).open(newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        assert [float(row["wavelength_nm"]) for row in rows] == [1099, 1100, 1101]
        assert [row["reference_detector"] for row in rows] == [
            "ref_si",
            "ref_si",
            "ref_ge",
        ]
        for row in rows:
            assert math.isfinite(float(row["eqe"]))
            assert float(row["eqe"]) >= 0.0
