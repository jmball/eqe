"""Tests for reference calibration and selection."""

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from eqe.experiment.config import ExperimentConfig
from eqe.experiment.reference import (
    Curve,
    load_reference_detector_eqe,
    reference_detector_assignments,
    select_references,
)


class ReferenceTests:
    """Exercise interpolation and recorded reference discovery."""

    def test_curve_interpolates_and_accepts_singleton(self) -> None:
        """Interpolation is linear and singleton scans cover only their point."""
        assert Curve((1.0, 3.0), (2.0, 6.0))(2.0) == 4.0
        assert Curve((4.0,), (9.0,))(4.0) == 9.0
        with pytest.raises(ValueError):
            Curve((4.0,), (9.0,))(4.1)
        x = [1.0, 3.0]
        y = [2.0, 6.0]
        curve = Curve(cast(tuple[float, ...], x), cast(tuple[float, ...], y))
        x[0] = 0.0
        y[0] = -2.0
        assert curve.x == (1.0, 3.0)
        assert curve.y == (2.0, 6.0)

    def test_assignment_full_span_and_inclusive_overlap(self) -> None:
        """A full-span interval wins; otherwise configured order resolves overlaps."""
        intervals = (
            SimpleNamespace(start_nm=300.0, stop_nm=1100.0, reference_detector="A"),
            SimpleNamespace(start_nm=1100.0, stop_nm=1500.0, reference_detector="B"),
        )
        config = cast(ExperimentConfig, SimpleNamespace(intervals=intervals))
        assert reference_detector_assignments(config, (300.0, 1100.0)) == ("A", "A")
        assert reference_detector_assignments(config, (1100.0, 1500.0)) == ("B", "B")
        assert reference_detector_assignments(config, (300.0, 1100.0, 1500.0)) == (
            "A",
            "A",
            "B",
        )

    def test_calibration_csv_allows_eqe_above_one(self) -> None:
        """EQE is a nonnegative fraction without an artificial upper limit."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "detector_eqe.csv"
            path.write_text("wavelength_nm,eqe\n400,1.2\n500,0.8\n", encoding="utf-8")
            assert load_reference_detector_eqe(path)(450.0) == 1.0

    def test_incomplete_references_are_ignored(self, subtests) -> None:
        """Newer interrupted, running, or unmarked scans never replace complete ones."""
        for status in ("interrupted", "running", None):
            with subtests.test(status=status), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                old = root / "old"
                self._write_scan(old, "2026-01-01T00:00:00+00:00", 1.0)
                self._write_scan(
                    root / "new", "2026-02-01T00:00:00+00:00", 0.0, status=status
                )
                selected = select_references(self._config(), (450.0,), root)
                assert selected["A"].directory == old

    def test_newest_complete_reference_is_used_without_fallback(self) -> None:
        """The newest complete scan is used even when an older one would cover."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._write_scan(root / "old", "2026-01-01T00:00:00+00:00", 1.0)
            self._write_scan(root / "new", "2026-02-01T00:00:00+00:00", 0.0)
            with pytest.raises(ValueError, match="positive current"):
                select_references(self._config(), (450.0,), root)

    def test_only_the_experiment_directory_is_searched(self) -> None:
        """References from other experiments or users are never selected."""
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            mine = output / "alice" / "run-1"
            self._write_scan(mine / "scan", "2026-01-01T00:00:00+00:00", 2.0)
            for other in (output / "alice" / "run-2", output / "bob" / "run-1"):
                self._write_scan(other / "scan", "2026-03-01T00:00:00+00:00", 9.0)
            selected = select_references(self._config(), (450.0,), mine)
            assert selected["A"].directory == mine / "scan"
            with pytest.raises(ValueError, match="no completed reference scan"):
                select_references(self._config(), (450.0,), output / "carol" / "x")

    def test_selection_uses_started_at_and_ignores_copied_references(self) -> None:
        """Metadata time wins over mtime, and copied scans are not candidates."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            older = root / "old"
            newer = root / "new"
            self._write_scan(older, "2026-01-01T00:00:00+00:00", 2.0)
            self._write_scan(newer, "2026-02-01T00:00:00+00:00", 4.0)
            # Force an mtime order opposite to the metadata order.
            older_meta = older / "metadata.json"
            newer_meta = newer / "metadata.json"
            os.utime(older_meta, ns=(2_000_000_000, 2_000_000_000))
            os.utime(newer_meta, ns=(1_000_000_000, 1_000_000_000))
            (root / "dut" / "references").mkdir(parents=True)
            (root / "dut" / "metadata.json").write_text(
                '{"kind": "eqe"}', encoding="utf-8"
            )
            copied = root / "dut" / "references" / "copied"
            self._write_scan(
                copied, "2099-01-01T00:00:00+00:00", 0.0, status="interrupted"
            )
            config = self._config()
            result = select_references(config, (450.0,), root)
            assert result["A"].directory == newer
            assert result["A"].current(450.0) == 4.0

    def test_runtime_folder_may_be_named_references(self) -> None:
        """Discover original scans in a caller's references experiment folder."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scan = root / "references" / "scan"
            self._write_scan(scan, "2026-02-01T00:00:00+00:00", 2.0)
            selected = select_references(self._config(), (450.0,), root)
            assert selected["A"].directory == scan

    def test_reference_detector_id_maps_to_sample_device_identity(self) -> None:
        """Select scans by configured sample/device identity rather than detector ID."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scan = root / "reference-device"
            self._write_scan(
                scan,
                "2026-02-01T00:00:00+00:00",
                2.0,
                sample_name="reference_sample",
                device_number=1,
            )
            config = cast(
                ExperimentConfig,
                SimpleNamespace(
                    reference_detectors={
                        "ref_si": SimpleNamespace(
                            sample_name="reference_sample", device_number=1
                        )
                    },
                    intervals=(
                        SimpleNamespace(
                            start_nm=400.0,
                            stop_nm=500.0,
                            reference_detector="ref_si",
                        ),
                    ),
                ),
            )
            self._write_scan(
                root / "newer-different-device",
                "2026-03-01T00:00:00+00:00",
                9.0,
                sample_name="reference_sample",
                device_number=2,
            )
            selected = select_references(config, (450.0,), root)
            assert selected["ref_si"].directory == scan

    def test_current_and_eqe_are_interpolated_separately(self) -> None:
        """Current and calibration curves independently interpolate to target wavelength."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scan = root / "scan"
            self._write_scan(scan, "2026-02-01T00:00:00+00:00", 2.0)
            (scan / "scan.ref.tsv").write_text(
                "wavelength_nm\tcurrent_a\n400\t2\n500\t4\n", encoding="utf-8"
            )
            (scan / "detector_eqe.csv").write_text(
                "wavelength_nm,eqe\n400,0.2\n500,0.8\n", encoding="utf-8"
            )
            selected = select_references(self._config(), (450.0,), root)["A"]
            assert selected.current(450.0) == 3.0
            assert selected.reference_detector_eqe(450.0) == 0.5

    def test_invalid_latest_metadata_fails_clearly(self) -> None:
        """Malformed newest reference metadata does not trigger fallback."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._write_scan(root / "old", "2026-01-01T00:00:00+00:00", 2.0)
            latest = root / "latest"
            latest.mkdir()
            (latest / "metadata.json").write_text(
                json.dumps(
                    {
                        "kind": "reference",
                        "status": "complete",
                        "sample_name": "reference_sample",
                    }
                ),
                encoding="utf-8",
            )
            with pytest.raises(ValueError, match="malformed reference metadata"):
                select_references(self._config(), (450.0,), root)

    @staticmethod
    def _config() -> ExperimentConfig:
        """Create a minimal reference-selection configuration.

        Returns
        -------
        ExperimentConfig
            Minimal configuration for detector A.
        """
        return cast(
            ExperimentConfig,
            SimpleNamespace(
                reference_detectors={
                    "A": SimpleNamespace(
                        sample_name="reference_sample", device_number=1
                    )
                },
                intervals=(
                    SimpleNamespace(
                        start_nm=400.0,
                        stop_nm=500.0,
                        reference_detector="A",
                    ),
                ),
            ),
        )

    @staticmethod
    def _write_scan(
        directory: Path,
        started_at: str,
        current: float,
        *,
        status: str | None = "complete",
        sample_name: str = "reference_sample",
        device_number: int = 1,
    ) -> None:
        """Write a small reference record used by discovery tests.

        Parameters
        ----------
        directory : pathlib.Path
            Directory to create for the scan record.
        started_at : str
            Timezone-aware ISO timestamp stored in metadata.
        current : float
            Current in amperes written at 450 nm.
        status : str or None, optional
            Scan status stored in metadata; default "complete". None omits it.
        sample_name : str, optional
            Sample identity stored in metadata.
        device_number : int, optional
            One-based device identity stored in metadata.
        """
        directory.mkdir(parents=True)
        metadata = {
            "kind": "reference",
            "sample_name": sample_name,
            "device_number": device_number,
            "slot": "A",
            "started_at": started_at,
            "summary_file": "scan.ref.tsv",
            "calibration_file": "detector_eqe.csv",
        }
        if status is not None:
            metadata["status"] = status
        (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        (directory / "scan.ref.tsv").write_text(
            f"wavelength_nm\tcurrent_a\n450\t{current}\n", encoding="utf-8"
        )
        (directory / "detector_eqe.csv").write_text(
            "wavelength_nm,eqe\n450,0.5\n", encoding="utf-8"
        )
