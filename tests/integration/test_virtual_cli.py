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
import tempfile
import unittest
from pathlib import Path

from eqe.experiment import load_experiment_config
from eqe.instruments.config import Mode

ROOT = Path(__file__).resolve().parents[2]


class VirtualCLITests(unittest.TestCase):
    """Exercise factory dispatch, sessions, acquisition, calibration, and storage."""

    def setUp(self) -> None:
        """Copy the all-virtual setup into a temporary, isolated output tree."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.config_path = self.directory / "setup.toml"
        shutil.copy2(ROOT / "examples/virtual-experiment.toml", self.config_path)
        shutil.copy2(
            ROOT / "examples/reference-si.csv",
            self.directory / "reference-si.csv",
        )
        shutil.copy2(
            ROOT / "examples/reference-ge.csv",
            self.directory / "reference-ge.csv",
        )
        self.config = load_experiment_config(self.config_path)
        self.assertEqual(len(self.config.system.roles), 5)
        self.assertEqual(
            set(self.config.leds), {"bias_light", "bias_light_2", "bias_light_3"}
        )
        for instrument in self.config.system.instruments.values():
            self.assertEqual(instrument.mode, Mode.VIRTUAL)
            self.assertTrue(instrument.driver.startswith("virtual_"))
        for resource in self.config.system.resources.values():
            self.assertTrue(resource.driver.startswith("virtual_"))

    def _run(self, *arguments: str) -> None:
        """Execute the real example entry point without mocks or live resources.

        Parameters
        ----------
        *arguments : str
            Subcommand and arguments after the configuration override.
        """
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "examples/run_eqe.py"),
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
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def _check_scan(self, duration: float) -> None:
        """Check raw records and transparent EQE calculation for two sample scans.

        Parameters
        ----------
        duration : float
            Seconds of buffered acquisition; zero requests a single pair.
        """
        self._run(
            "scan",
            "--experiment-folder",
            "operator/smoke",
            "--dut",
            "ref_si:A:1",
            "--dut",
            "sample:A:2",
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
        parent = self.config.output_directory / "operator/smoke"
        reference = next(parent.glob("*_ref_si"))
        dut = next(parent.glob("*_sample"))
        expected_count = max(1, math.ceil(duration * 128))
        for directory, suffix in ((reference, "ref"), (dut, "eqe")):
            metadata = json.loads((directory / "metadata.json").read_text())
            self.assertEqual(metadata["status"], "complete")
            for point in metadata["points"]:
                self.assertEqual(
                    set(point["auxiliary"]), {"aux1", "aux2", "aux3", "aux4"}
                )
            self.assertTrue(metadata["contains_simulation"])
            self.assertEqual(set(metadata["instrument_modes"].values()), {"virtual"})
            self.assertEqual(
                len(metadata["instrument_modes"]),
                len(self.config.system.roles) + len(self.config.leds),
            )
            self.assertEqual(
                metadata["led_currents_a"],
                {"bias_light": 0.01, "bias_light_2": 0.005, "bias_light_3": 0.015},
            )
            with next(directory.glob(f"*.{suffix}.tsv")).open(newline="") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual([float(row["wavelength_nm"]) for row in rows], [500, 501])
            for row, point in zip(rows, metadata["points"], strict=True):
                with (directory / point["samples_file"]).open(newline="") as stream:
                    samples = list(csv.DictReader(stream, delimiter="\t"))
                self.assertEqual(len(samples), expected_count)
                x = math.fsum(float(sample["x_v"]) for sample in samples) / len(samples)
                y = math.fsum(float(sample["y_v"]) for sample in samples) / len(samples)
                self.assertAlmostEqual(float(row["x_v"]), x)
                self.assertAlmostEqual(float(row["y_v"]), y)
                self.assertAlmostEqual(float(row["r_v"]), math.hypot(x, y))
                self.assertAlmostEqual(
                    float(row["current_a"]), float(row["r_v"]) / 1000
                )
                if suffix == "eqe":
                    expected = (
                        float(row["reference_eqe"])
                        * float(row["current_a"])
                        / float(row["reference_current_a"])
                    )
                    self.assertTrue(math.isfinite(float(row["eqe"])))
                    self.assertAlmostEqual(float(row["eqe"]), expected)
                else:
                    self.assertNotIn("eqe", row)
            self.assertTrue((directory / "configuration.toml").is_file())
        copied_reference = dut / "references" / reference.name
        self.assertTrue((copied_reference / "detector_eqe.csv").is_file())
        self.assertEqual(len(list((copied_reference / "samples").glob("*.tsv"))), 2)

    def test_buffered_reference_and_dut(self) -> None:
        """The configured CLI saves full timed records and calibrated DUT results."""
        self._check_scan(0.02)

    def test_snapshot_reference_and_dut(self) -> None:
        """The same CLI configuration supports duration-zero one-shot acquisition."""
        self._check_scan(0)

    def test_alignment_commands(self) -> None:
        """Separate alignment commands connect only the requested virtual roles."""
        self._run("chopper", "start", "--frequency", "173")
        self._run("monochromator", "--wavelength", "550")
        self._run("chopper", "stop")
        self.assertFalse(self.config.output_directory.exists())

    def test_silicon_and_germanium_reference_boundary(self) -> None:
        """The configured Si and Ge references calibrate their wavelength ranges."""
        self._run(
            "scan",
            "--experiment-folder",
            "operator/si-ge",
            "--dut",
            "ref_si:A:1",
            "--start-nm",
            "1099",
            "--stop-nm",
            "1100",
            "--duration",
            "0",
        )
        self._run(
            "scan",
            "--experiment-folder",
            "operator/si-ge",
            "--dut",
            "ref_ge:A:1",
            "--start-nm",
            "1100",
            "--stop-nm",
            "1101",
            "--duration",
            "0",
        )
        self._run(
            "scan",
            "--experiment-folder",
            "operator/si-ge",
            "--dut",
            "boundary_sample:A:3",
            "--start-nm",
            "1099",
            "--stop-nm",
            "1101",
            "--duration",
            "0",
        )

        parent = self.config.output_directory / "operator/si-ge"
        dut = next(parent.glob("*_boundary_sample"))
        metadata = json.loads((dut / "metadata.json").read_text())
        self.assertEqual(set(metadata["references"]), {"ref_si", "ref_ge"})
        with next(dut.glob("*.eqe.tsv")).open(newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual(
            [float(row["wavelength_nm"]) for row in rows], [1099, 1100, 1101]
        )
        self.assertEqual(
            [row["reference_detector"] for row in rows],
            ["ref_si", "ref_si", "ref_ge"],
        )
        for row in rows:
            self.assertTrue(math.isfinite(float(row["eqe"])))
            self.assertGreaterEqual(float(row["eqe"]), 0.0)
