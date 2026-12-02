"""Hardware-free regression tests for the experiment runner."""

from __future__ import annotations

import csv
import json
import threading
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import patch

import pytest

from eqe.experiment.config import Device, ScanRequest, load_experiment_config
from eqe.experiment.run import run_experiment
from eqe.instruments import (
    Chopper,
    CurrentToVoltageConverter,
    DeviceSelector,
    Instruments,
    LEDDriver,
    MeasurementStopped,
    Mode,
    Monochromator,
    cleanup_failures,
    instrument_attribute,
)
from tests.support.lockin import FakeLockInAmplifier

CONFIG = """
[instruments.lamp]
driver = "virtual_dp800"
mode = "virtual"
[instruments.lamp.settings]
voltage_limit = 5

[instruments.mux]
driver = "direct"
mode = "hardware"
[instruments.mux.properties.mapping]
A = [1, 2]
B = [1, 2]

[experiment]
output_directories = ["out"]

[experiment.settings.current_to_voltage_converter.bias]
default = 0
minimum = -1
maximum = 1
[experiment.settings.monochromator.start_nm]
default = 500
minimum = 500
maximum = 600
[experiment.settings.monochromator.stop_nm]
default = 500
minimum = 500
maximum = 600
[experiment.settings.monochromator.step_nm]
default = 1
minimum = 1
maximum = 100
[experiment.settings.lock_in_amplifier.time_constant]
default = 0.1
choices = [0.01, 0.1, 0.3]
[experiment.settings.lock_in_amplifier.filter_order]
default = 4
minimum = 1
maximum = 4
[experiment.settings.lock_in_amplifier.sample_rate]
default = 16
choices = [1, 16, 128, 512]
[experiment.settings.lock_in_amplifier.duration]
default = 0.25
minimum = 0
maximum = 2
[experiment.settings.lock_in_amplifier.auto_settle]
default = true
[experiment.settings.lock_in_amplifier.settling_time_constants]
default = 0
minimum = 0
maximum = 10
[experiment.settings.chopper.frequency]
default = 80
minimum = 1
maximum = 200

[experiment.settings.led_drivers.lamp.current]
default = 0
minimum = 0
maximum = 0.02

[experiment.reference_detectors.ref_a]
sample_name = "reference_sample"
device_number = 1
calibration_file = "calibration.csv"
[[experiment.intervals]]
start_nm = 500
stop_nm = 600
reference_detector = "ref_a"
"""


class FakeMonochromator(Monochromator):
    """Record requested wavelengths without optical hardware."""

    def __init__(self) -> None:
        """Initialize empty fake optical-position state."""
        super().__init__("mono", Mode.VIRTUAL)
        self.positions: list[float] = []
        self._wavelength = 550.0

    @instrument_attribute(float, unit="nm")
    def wavelength(self) -> float:
        """Return the last fake wavelength.

        Returns
        -------
        float
            Selected fake wavelength in nm.
        """
        return self._wavelength

    @wavelength.setter
    def wavelength(self, value: float) -> None:
        """Record a fake wavelength move.

        Parameters
        ----------
        value : float
            Wavelength to select, in nm.
        """
        self._wavelength = value
        self.positions.append(value)

    def initialize(self) -> None:
        """Initialize the fake adapter without connecting hardware."""


class FakeConverter(CurrentToVoltageConverter):
    """Provide a fixed transimpedance gain and record bias operations."""

    def __init__(self) -> None:
        """Initialize fake converter state and event recording."""
        super().__init__("tia", Mode.VIRTUAL)
        self._bias = 0.0
        self._bias_enabled = False
        self.events: list[tuple[str, object]] = []
        self.fail_nonzero_bias = False

    @instrument_attribute(float, unit="V/A", minimum=1)
    def gain(self) -> float:
        """Return fake conversion gain.

        Returns
        -------
        float
            Fixed gain in V/A.
        """
        return 1000.0

    @instrument_attribute(float, unit="V")
    def bias(self) -> float:
        """Return the fake bias.

        Returns
        -------
        float
            Applied fake bias in V.
        """
        return self._bias

    @bias.setter
    def bias(self, value: float) -> None:
        """Record bias assignment, optionally simulating a write failure.

        Parameters
        ----------
        value : float
            Requested fake bias in V.
        """
        if self.fail_nonzero_bias and value != 0:
            raise RuntimeError("bias assignment failed")
        self._bias = value
        self.events.append(("bias", value))

    @instrument_attribute(bool)
    def bias_enabled(self) -> bool:
        """Return whether fake bias is connected.

        Returns
        -------
        bool
            Whether the fake bias output is enabled.
        """
        return self._bias_enabled

    @bias_enabled.setter
    def bias_enabled(self, value: bool) -> None:
        """Record bias output state.

        Parameters
        ----------
        value : bool
            Whether to connect the fake bias output.
        """
        self._bias_enabled = value
        self.events.append(("bias_enabled", value))

    def initialize(self) -> None:
        """Initialize the fake adapter without connecting hardware."""


class FakeLED(LEDDriver):
    """Track LED output state and current without enabling real hardware."""

    def __init__(self) -> None:
        """Initialize fake LED state and event recording."""
        super().__init__("lamp", Mode.VIRTUAL)
        self._current = 0.0
        self._voltage_limit = 0.0
        self._enabled = False
        self.events: list[tuple[str, object]] = []

    @instrument_attribute(float, unit="A", minimum=0)
    def current(self) -> float:
        """Return fake LED current.

        Returns
        -------
        float
            LED current in A.
        """
        return self._current

    @current.setter
    def current(self, value: float) -> None:
        """Record fake LED current.

        Parameters
        ----------
        value : float
            Requested current in A.
        """
        self._current = value
        self.events.append(("current", value))

    @instrument_attribute(float, unit="V", minimum=0)
    def voltage_limit(self) -> float:
        """Return fake LED voltage limit.

        Returns
        -------
        float
            Fixed voltage limit in V.
        """
        return self._voltage_limit

    @voltage_limit.setter
    def voltage_limit(self, value: float) -> None:
        """Record fake LED voltage limit.

        Parameters
        ----------
        value : float
            Requested voltage limit in V.
        """
        self._voltage_limit = value
        self.events.append(("voltage_limit", value))

    @instrument_attribute(bool)
    def enabled(self) -> bool:
        """Return fake LED output state.

        Returns
        -------
        bool
            Whether the fake output is enabled.
        """
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        """Record fake LED output state.

        Parameters
        ----------
        value : bool
            Whether to enable the fake output.
        """
        self._enabled = value
        self.events.append(("enabled", value))

    def initialize(self) -> None:
        """Initialize the fake adapter without connecting hardware."""


class FakeDeviceSelector(DeviceSelector):
    """Record route selection for a fake device under test."""

    def __init__(self) -> None:
        """Initialize fake physical selection state and event recording."""
        super().__init__("mux", Mode.VIRTUAL)
        self._selection: tuple[str, int] | None = None
        self.events: list[tuple[str, object]] = []

    @instrument_attribute(tuple)
    def selection(self) -> tuple[str, int]:
        """Return the currently selected fake physical address.

        Returns
        -------
        tuple of int and int
            Selected physical slot and pixel.
        """
        if self._selection is None:
            raise RuntimeError("No fake physical selection is known")
        return self._selection

    @selection.setter
    def selection(self, value: tuple[str, int]) -> None:
        """Select a fake physical address.

        Parameters
        ----------
        value : tuple of int and int
            Physical slot letter and pixel number to select.
        """
        self._selection = value
        self.events.append(("selection", value))

    def initialize(self) -> None:
        """Initialize the fake adapter without connecting hardware."""


class FakeChopper(Chopper):
    """Model a chopper whose frequency range depends on the selected blade."""

    MAXIMUM_HZ = {"fast": 200.0, "slow": 50.0}

    def __init__(self) -> None:
        """Start with the fast blade, a stopped motor, and no recorded writes."""
        super().__init__("chopper", Mode.VIRTUAL)
        self._blade = "fast"
        self._frequency = 80.0
        self._enabled = False
        self.writes: list[tuple[str, object]] = []

    @instrument_attribute(str)
    def blade(self) -> str:
        """Return the selected fake blade.

        Returns
        -------
        str
            Blade name, fast or slow.
        """
        return self._blade

    @blade.setter
    def blade(self, value: str) -> None:
        """Record a blade change.

        Parameters
        ----------
        value : str
            Blade name, fast or slow.
        """
        self._blade = value
        self.writes.append(("blade", value))

    @instrument_attribute(float, unit="Hz", minimum=0)
    def frequency(self) -> float:
        """Return the fake modulation frequency.

        Returns
        -------
        float
            Frequency in hertz.
        """
        return self._frequency

    @frequency.setter
    def frequency(self, value: float) -> None:
        """Record a frequency write, rejecting values beyond the current blade.

        Parameters
        ----------
        value : float
            Frequency in hertz.
        """
        if value > self.MAXIMUM_HZ[self._blade]:
            raise ValueError("frequency exceeds the current blade")
        self._frequency = value
        self.writes.append(("frequency", value))

    @instrument_attribute(bool)
    def enabled(self) -> bool:
        """Return whether the fake motor runs.

        Returns
        -------
        bool
            Motor state.
        """
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        """Record a motor start or stop.

        Parameters
        ----------
        value : bool
            Whether the motor should run.
        """
        self._enabled = value
        self.writes.append(("enabled", value))

    def validate_frequency(
        self, frequency: object, settings: Mapping[str, object] | None = None
    ) -> float:
        """Check frequency against the blade that settings will select.

        Parameters
        ----------
        frequency : object
            Requested frequency in hertz.
        settings : mapping or None, optional
            Setup settings, possibly selecting a blade.

        Returns
        -------
        float
            The validated frequency in hertz.
        """
        value = super().validate_frequency(frequency, settings)
        blade = str((settings or {}).get("blade", self._blade))
        if value > self.MAXIMUM_HZ[blade]:
            raise ValueError(f"{value:g} Hz exceeds the {blade} blade")
        return value

    def initialize(self) -> None:
        """Initialize the fake adapter without connecting hardware."""


class ExperimentRunnerTests:
    """Exercise scan calculations, persistence, and output cleanup."""

    @pytest.fixture(autouse=True)
    def prepare(self, tmp_path: Path) -> None:
        """Create isolated configuration and virtual instruments for each test.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Per-test directory supplied by pytest.
        """
        self.root = tmp_path
        self.config_path = self.root / "experiment.toml"
        self.config_path.write_text(CONFIG, encoding="utf-8")
        (self.root / "calibration.csv").write_text(
            "wavelength_nm,eqe\n500,0.5\n501,0.5\n502,0.5\n",
            encoding="utf-8",
        )
        self.config = load_experiment_config(self.config_path)
        self.lockin = FakeLockInAmplifier()
        self.mono = FakeMonochromator()
        self.converter = FakeConverter()
        self.led = FakeLED()
        self.mux = FakeDeviceSelector()
        self.events: list[tuple[str, object]] = []
        self.converter.events = self.events
        self.led.events = self.events
        self.mux.events = self.events
        adapters = {
            "lockin": self.lockin,
            "mono": self.mono,
            "tia": self.converter,
            "mux": self.mux,
        }
        self.instruments = Instruments(
            adapters,
            {},
            {
                "lock_in_amplifier": "lockin",
                "monochromator": "mono",
                "current_to_voltage_converter": "tia",
                "device_selector": "mux",
            },
            {"lamp": self.led},
        )

    def request(
        self,
        *devices: Device,
        settings: Mapping[str, object] | None = None,
        led_currents: Mapping[str, float] | None = None,
    ) -> ScanRequest:
        """Build one runtime request with a stable output folder.

        Parameters
        ----------
        *devices : Device
            Ordered device identities and configured slots for the invocation.
        settings : mapping of str to object or None, optional
            Runtime settings overrides.
        led_currents : mapping of str to float or None, optional
            LED current overrides in amperes.

        Returns
        -------
        ScanRequest
            Request for user "tester" and experiment "run".
        """
        return ScanRequest(
            tuple(devices),
            "tester",
            "run",
            settings={} if settings is None else settings,
            led_currents={} if led_currents is None else led_currents,
        )

    def seed_reference(self) -> None:
        """Create a completed reference scan covering the DUT test wavelengths."""
        self.config.reference_detectors["ref_a"].calibration_file.write_text(
            "wavelength_nm,eqe\n500,0.5\n501,0.5\n502,0.5\n",
            encoding="utf-8",
        )
        run_experiment(
            self.instruments,
            self.config,
            self.request(
                Device("reference_sample", 1, "A"),
                settings={"start_nm": 500, "stop_nm": 501, "step_nm": 1},
            ),
        )

    def test_reference_then_dut_calculates_eqe_and_saves_full_record(self) -> None:
        """Measure a reference and use it immediately for the following DUT."""
        self.config.reference_detectors["ref_a"].calibration_file.write_text(
            "wavelength_nm,eqe\n500,0.5\n", encoding="utf-8"
        )
        results = run_experiment(
            self.instruments,
            self.config,
            self.request(Device("reference_sample", 1, "A"), Device("device", 1, "B")),
        )
        assert len(results) == 2
        reference, dut = results
        assert reference.summary_file.name[-8:] == ".ref.tsv"
        assert dut.summary_file.name[-8:] == ".eqe.tsv"
        assert reference.rows[0]["x_v"] == 3.0
        assert reference.rows[0]["y_v"] == 4.0
        assert reference.rows[0]["r_v"] == 5.0
        assert reference.rows[0]["gain_v_per_a"] == 1000.0
        assert reference.rows[0]["current_a"] == 0.005
        assert dut.rows[0]["reference_detector"] == "ref_a"
        assert dut.rows[0]["reference_current_a"] == 0.005
        assert dut.rows[0]["reference_eqe"] == 0.5
        assert dut.rows[0]["eqe"] == 0.5
        copied_references = tuple((dut.directory / "references").rglob("metadata.json"))
        assert len(copied_references) == 1
        assert copied_references[0].parent.name == reference.directory.name
        sample_files = tuple((dut.directory / "samples").glob("*.tsv"))
        assert len(sample_files) == 1
        with sample_files[0].open(encoding="utf-8", newline="") as stream:
            raw = tuple(csv.DictReader(stream, delimiter="\t"))
        assert len(raw) == 4
        assert all(row["x_v"] == "3.0" and row["y_v"] == "4.0" for row in raw)

    def test_buffer_overflow_is_rejected_before_outputs_enable(self) -> None:
        """Reject an oversized acquisition before turning bias or LED on."""
        self.lockin = FakeLockInAmplifier(hardware_buffer_capacity=2)
        self.instruments = Instruments(
            {
                "lockin": self.lockin,
                "mono": self.mono,
                "tia": self.converter,
                "mux": self.mux,
            },
            {},
            {
                "lock_in_amplifier": "lockin",
                "monochromator": "mono",
                "current_to_voltage_converter": "tia",
                "device_selector": "mux",
            },
            {"lamp": self.led},
        )
        request = self.request(
            Device("device", 1, "A"),
            settings={"duration": 1.0},
            led_currents={"lamp": 0.01},
        )
        with pytest.raises((ValueError, OverflowError)):
            run_experiment(self.instruments, self.config, request)
        assert ("bias_enabled", True) not in self.converter.events
        assert ("enabled", True) not in self.led.events

    def test_callback_failure_keeps_partial_scan_and_shuts_outputs_down(self) -> None:
        """Preserve a saved point and attempt bias, LED, and monochromator cleanup."""

        def fail_after_saved_point(*_args: object) -> None:
            """Fail the callback after the runner has saved a point.

            Parameters
            ----------
            *_args : object
                Callback values supplied by the experiment runner.
            """
            raise RuntimeError("callback failed")

        request = self.request(
            Device("device", 1, "A"),
            settings={"bias": 0.2, "start_nm": 500, "stop_nm": 501, "step_nm": 1},
            led_currents={"lamp": 0.01},
        )
        self.seed_reference()
        with pytest.raises(RuntimeError, match="callback failed"):
            run_experiment(
                self.instruments, self.config, request, on_point=fail_after_saved_point
            )
        assert self.converter.bias == 0.0
        assert not self.converter.bias_enabled
        assert not self.led.enabled
        assert self.mono.wavelength == 550.0
        assert self.lockin.ranges == 3
        partial = tuple(self.config.output_directories[0].rglob("*.eqe.tsv"))
        assert len(partial) == 1
        with partial[0].open(encoding="utf-8", newline="") as stream:
            assert len(tuple(csv.DictReader(stream, delimiter="\t"))) == 1

    def test_auto_settle_uses_adapter_recommendation_and_manual_zero_is_honored(
        self,
    ) -> None:
        """Check automatic settling and the explicit manual zero-wait override."""
        base = self.request(
            Device("reference_sample", 1, "A"),
            settings={"auto_settle": True, "settling_time_constants": 7},
        )
        run_experiment(self.instruments, self.config, base)
        assert self.lockin.settling_requests == [None]
        self.lockin.settling_requests.clear()
        run_experiment(
            self.instruments,
            self.config,
            self.request(
                Device("reference_sample", 1, "A"),
                settings={"auto_settle": False, "settling_time_constants": 0},
            ),
        )
        assert self.lockin.settling_requests == []

    def test_auto_range_runs_at_each_wavelength_and_zero_duration_is_snapshot(
        self,
    ) -> None:
        """Autorange every point and retain a one-pair snapshot at zero duration."""
        request = self.request(
            Device("reference_sample", 1, "A"),
            settings={"start_nm": 500, "stop_nm": 502, "step_nm": 1, "duration": 0},
        )
        (result,) = run_experiment(self.instruments, self.config, request)
        assert self.lockin.ranges == 3
        assert self.lockin.acquisitions == 3
        assert tuple(row["wavelength_nm"] for row in result.rows) == (
            500.0,
            501.0,
            502.0,
        )

    def test_outputs_are_off_before_each_device_selector_selection(self) -> None:
        """Keep bias at zero and every LED disabled at route changes."""
        self.seed_reference()
        self.events.clear()
        run_experiment(
            self.instruments,
            self.config,
            self.request(Device("device-one", 1, "A"), Device("device-two", 1, "B")),
        )
        bias = 0.0
        bias_enabled = False
        led_enabled = False
        selections = 0
        for name, value in self.events:
            if name == "bias":
                bias = value
            elif name == "bias_enabled":
                bias_enabled = value
            elif name == "enabled":
                led_enabled = value
            elif name == "selection":
                assert bias == 0.0
                assert not bias_enabled
                assert not led_enabled
                selections += 1
        assert selections == 2

    def test_missing_device_selector_fails_before_storage(
        self,
    ) -> None:
        """Require a device selector adapter, even for direct wiring."""
        instruments = Instruments(
            {"lockin": self.lockin, "mono": self.mono, "tia": self.converter},
            {},
            {
                "lock_in_amplifier": "lockin",
                "monochromator": "mono",
                "current_to_voltage_converter": "tia",
            },
            {"lamp": self.led},
        )
        with pytest.raises(ValueError, match="requires a device selector"):
            run_experiment(
                instruments, self.config, self.request(Device("device", 1, "A"))
            )
        assert not self.config.output_directories[0].exists()

    def use_locations(self, *names: str, write_timeout: float = 5.0) -> None:
        """Reload the configuration with several save locations.

        Parameters
        ----------
        *names : str
            Location directories relative to the test root, primary first.
        write_timeout : float, optional
            Seconds allowed per location operation.
        """
        listed = ", ".join(f'"{name}"' for name in names)
        self.config_path.write_text(
            CONFIG.replace(
                'output_directories = ["out"]',
                f"output_directories = [{listed}]\nwrite_timeout = {write_timeout}",
            ),
            encoding="utf-8",
        )
        self.config = load_experiment_config(self.config_path)

    def scan(
        self, device: Device, warnings: list[str] | None = None, stop_nm: int = 501
    ):
        """Run one device scan from 500 nm, collecting warnings.

        Parameters
        ----------
        device : Device
            Device to scan.
        warnings : list of str or None, optional
            Receives storage warnings.
        stop_nm : int, optional
            Last wavelength in nm.

        Returns
        -------
        ScanResult
            The single scan result.
        """
        (result,) = run_experiment(
            self.instruments,
            self.config,
            self.request(
                device, settings={"start_nm": 500, "stop_nm": stop_nm, "step_nm": 1}
            ),
            on_warning=None if warnings is None else warnings.append,
        )
        return result

    def test_scans_are_mirrored_to_every_location(self) -> None:
        """Reference and DUT scans, with archived references, exist everywhere."""
        self.use_locations("share", "local")
        reference = self.scan(Device("reference_sample", 1, "A"))
        dut = self.scan(Device("device", 1, "B"))
        roots = (self.root / "share", self.root / "local")
        for result in (reference, dut):
            assert tuple(result.copies) == roots
            assert result.directory == result.copies[roots[0]]
            relative = {
                path.relative_to(result.copies[roots[0]])
                for path in result.copies[roots[0]].rglob("*")
            }
            assert relative == {
                path.relative_to(result.copies[roots[1]])
                for path in result.copies[roots[1]].rglob("*")
            }
            metadata = json.loads((result.directory / "metadata.json").read_text())
            assert metadata["save_locations"] == [str(root) for root in roots]
            assert metadata["unavailable_save_locations"] == {}
            assert metadata["status"] == "complete"
        for root in roots:
            archived = dut.copies[root] / "references" / reference.directory.name
            assert (archived / "metadata.json").is_file()
            assert (archived / reference.summary_file.name).is_file()

    def test_unreachable_primary_saves_locally_with_one_warning(self) -> None:
        """A probe failure warns once and records the missing location."""
        self.use_locations("share", "local")
        (self.root / "share").write_text("unmounted")
        warnings: list[str] = []
        result = self.scan(Device("reference_sample", 1, "A"), warnings, stop_nm=502)
        assert len(warnings) == 1 and str(self.root / "share") in warnings[0]
        assert tuple(result.copies) == (self.root / "local",)
        metadata = json.loads((result.directory / "metadata.json").read_text())
        assert list(metadata["unavailable_save_locations"]) == [
            str(self.root / "share")
        ]

    def test_location_failing_mid_scan_warns_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Later failed saves to a dropped location are not attempted or warned."""
        from eqe.experiment import storage

        self.use_locations("share", "local")
        share = self.root / "share"
        original = storage._write_files
        calls = {"share": 0}

        def write(directory: Path, files: Mapping[str, bytes], *, exclusive: bool):
            """Fail share writes after scan creation.

            Parameters
            ----------
            directory : pathlib.Path
                Scan directory at one location.
            files : mapping
                Relative paths and contents.
            exclusive : bool
                Whether existing files are refused.
            """
            if directory.is_relative_to(share):
                calls["share"] += 1
                if calls["share"] > 1:
                    raise OSError("share disconnected")
            original(directory, files, exclusive=exclusive)

        monkeypatch.setattr(storage, "_write_files", write)
        warnings: list[str] = []
        result = self.scan(Device("reference_sample", 1, "A"), warnings, stop_nm=502)
        assert len(result.rows) == 3
        assert len(warnings) == 1 and "share disconnected" in warnings[0]
        assert tuple(result.copies) == (self.root / "local",)
        partial = json.loads(
            (share / result.directory.relative_to(self.root / "local"))
            .joinpath("metadata.json")
            .read_text()
        )
        assert partial["status"] == "running"

    def test_no_reachable_location_fails_before_outputs(self) -> None:
        """Without any save location the scan never touches the instruments."""
        from eqe.experiment.storage import StorageError

        self.use_locations("share", "local")
        for name in ("share", "local"):
            (self.root / name).write_text("unmounted")
        warnings: list[str] = []
        with pytest.raises(StorageError, match="No save location is reachable"):
            self.scan(Device("reference_sample", 1, "A"), warnings)
        assert len(warnings) == 2
        assert self.events == []
        assert self.mono.positions == []

    def test_reference_saved_only_locally_is_used_and_archived_everywhere(
        self,
    ) -> None:
        """A reference missing from the share is still found for the DUT."""
        self.use_locations("share", "local")
        share = self.root / "share"
        share.write_text("unmounted")
        reference = self.scan(Device("reference_sample", 1, "A"), [])
        share.unlink()
        warnings: list[str] = []
        dut = self.scan(Device("device", 1, "B"), warnings)
        assert warnings == []
        assert tuple(dut.copies) == (share, self.root / "local")
        assert dut.rows[0]["eqe"] == 0.5
        assert (
            dut.copies[share]
            / "references"
            / reference.directory.name
            / "metadata.json"
        ).is_file()

    def test_dut_uses_only_references_from_its_experiment(self) -> None:
        """A reference measured for one experiment is not used by another."""
        self.seed_reference()
        other = ScanRequest(
            (Device("device", 1, "B"),),
            "tester",
            "other-run",
            settings={"start_nm": 500, "stop_nm": 501, "step_nm": 1},
        )
        with pytest.raises(ValueError, match="no completed reference scan"):
            run_experiment(self.instruments, self.config, other)
        (result,) = run_experiment(
            self.instruments,
            self.config,
            self.request(
                Device("device", 1, "B"),
                settings={"start_nm": 500, "stop_nm": 501, "step_nm": 1},
            ),
        )
        assert result.rows[0]["eqe"] == 0.5

    def test_interrupted_reference_is_not_used(self) -> None:
        """A reference scan stopped partway is never selected for a DUT."""

        def stop(row: Mapping[str, object], directory: Path, samples: Path) -> None:
            """Interrupt the reference scan after its first saved point.

            Parameters
            ----------
            row : mapping
                Saved summary row.
            directory, samples : pathlib.Path
                Scan directory and raw sample file.
            """
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            run_experiment(
                self.instruments,
                self.config,
                self.request(
                    Device("reference_sample", 1, "A"),
                    settings={"start_nm": 500, "stop_nm": 501, "step_nm": 1},
                ),
                on_point=stop,
            )
        (metadata,) = (self.root / "out").rglob("metadata.json")
        assert json.loads(metadata.read_text())["status"] == "interrupted"
        with pytest.raises(ValueError, match="no completed reference scan"):
            run_experiment(
                self.instruments,
                self.config,
                self.request(
                    Device("device", 1, "B"),
                    settings={"start_nm": 500, "stop_nm": 500, "step_nm": 1},
                ),
            )

    def test_stop_before_start_touches_nothing(self) -> None:
        """A stop requested before the run neither writes files nor uses outputs."""
        stop = threading.Event()
        stop.set()
        with pytest.raises(MeasurementStopped):
            run_experiment(
                self.instruments,
                self.config,
                self.request(Device("reference_sample", 1, "A")),
                stop=stop,
            )
        assert self.events == []
        assert not self.config.output_directories[0].exists()

    def test_stop_mid_scan_cleans_up_and_skips_remaining_devices(self) -> None:
        """Stopping keeps saved points, restores outputs, and skips later devices."""
        stop = threading.Event()
        points: list[Mapping[str, object]] = []

        def request_stop(
            row: Mapping[str, object], directory: Path, samples: Path
        ) -> None:
            """Request a stop after the first saved point, as a GUI would.

            Parameters
            ----------
            row : mapping
                Saved summary row.
            directory, samples : pathlib.Path
                Scan directory and raw sample file.
            """
            points.append(row)
            stop.set()

        with pytest.raises(MeasurementStopped):
            run_experiment(
                self.instruments,
                self.config,
                self.request(
                    Device("reference_sample", 1, "A"),
                    Device("device", 1, "B"),
                    settings={"start_nm": 500, "stop_nm": 502, "step_nm": 1},
                    led_currents={"lamp": 0.01},
                ),
                on_point=request_stop,
                stop=stop,
            )
        assert len(points) == 1
        (metadata_path,) = self.config.output_directories[0].rglob("metadata.json")
        metadata = json.loads(metadata_path.read_text())
        assert metadata["status"] == "interrupted"
        assert metadata["stopped"] is True
        assert len(metadata["points"]) == 1
        assert self.lockin.acquisitions == 1
        assert not self.led.enabled
        assert not self.converter.bias_enabled
        assert self.mono.wavelength == 550.0

    def test_stop_during_lock_in_wait_ends_the_scan(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stop set while the lock-in settles ends the scan before recording."""
        stop = threading.Event()
        original = self.lockin._wait_to_settle

        def settle(time_constants=None, stop=None) -> None:
            """Simulate a stop pressed during settling.

            Parameters
            ----------
            time_constants : float or None, optional
                Requested multiplier.
            stop : threading.Event or None, optional
                Stop request passed by acquire.
            """
            assert stop is not None
            stop.set()
            original(time_constants, stop=stop)

        monkeypatch.setattr(self.lockin, "_wait_to_settle", settle)
        with pytest.raises(MeasurementStopped):
            run_experiment(
                self.instruments,
                self.config,
                self.request(Device("reference_sample", 1, "A")),
                stop=stop,
            )
        assert self.lockin.acquisitions == 0
        (metadata_path,) = self.config.output_directories[0].rglob("metadata.json")
        assert json.loads(metadata_path.read_text())["stopped"] is True

    def test_status_reports_each_step(self) -> None:
        """Callers see each step, ending with cleanup."""
        steps: list[str] = []
        run_experiment(
            self.instruments,
            self.config,
            self.request(
                Device("reference_sample", 1, "A"),
                settings={"start_nm": 500, "stop_nm": 501, "step_nm": 1},
            ),
            on_status=steps.append,
        )
        assert steps[0].startswith("Checking save locations")
        assert steps[1] == "Selecting slot A device 1"
        assert "Moving monochromator to 501 nm (2 of 2)" in steps
        assert "Settling and acquiring at 500 nm (1 of 2)" in steps
        assert steps[-1] == "Switching outputs off and restoring the rest state"

    def test_cleanup_failures_are_identifiable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failure while restoring the rest state is marked as cleanup."""
        import eqe.experiment.run as run_module

        calls = {"count": 0}
        original = run_module.rest_wavelength

        def rest(config) -> float:
            """Answer validation, then fail during cleanup.

            Parameters
            ----------
            config : ExperimentConfig
                Configuration.

            Returns
            -------
            float
                Rest wavelength in nm.
            """
            calls["count"] += 1
            if calls["count"] > 1:
                raise RuntimeError("monochromator did not answer")
            return original(config)

        monkeypatch.setattr(run_module, "rest_wavelength", rest)
        with pytest.raises(RuntimeError) as caught:
            run_experiment(
                self.instruments,
                self.config,
                self.request(Device("reference_sample", 1, "A")),
            )
        (failure,) = cleanup_failures(caught.value)
        assert "did not answer" in str(failure)
        assert cleanup_failures(RuntimeError("ordinary failure")) == []
        assert not self.led.enabled

    def test_unmapped_device_fails_before_storage(self) -> None:
        """Reject devices outside the configured mapping before any switching."""
        with pytest.raises(ValueError, match="not in the device selector mapping"):
            run_experiment(
                self.instruments, self.config, self.request(Device("device", 3, "A"))
            )
        assert self.mux.events == []
        assert not self.config.output_directories[0].exists()

    def _chopper_setup(self) -> FakeChopper:
        """Configure the slow blade and add a blade-dependent fake chopper.

        Returns
        -------
        FakeChopper
            Chopper assembled into self.instruments, initially on the fast blade.
        """
        self.config_path.write_text(
            CONFIG.replace(
                "[experiment]\n",
                '[instruments.chopper]\ndriver = "virtual_thorlabs_mc2000b"\n'
                'mode = "virtual"\n[instruments.chopper.settings]\nblade = "slow"\n\n'
                "[experiment]\n",
            ),
            encoding="utf-8",
        )
        self.config = load_experiment_config(self.config_path)
        chopper = FakeChopper()
        self.instruments = Instruments(
            {
                "lockin": self.lockin,
                "mono": self.mono,
                "tia": self.converter,
                "mux": self.mux,
                "chopper": chopper,
            },
            {},
            {
                "lock_in_amplifier": "lockin",
                "monochromator": "mono",
                "current_to_voltage_converter": "tia",
                "device_selector": "mux",
                "chopper": "chopper",
            },
            {"lamp": self.led},
        )
        return chopper

    def test_chopper_frequency_checked_for_configured_blade_before_storage(
        self,
    ) -> None:
        """Reject a frequency the configured blade cannot run before any writes."""
        chopper = self._chopper_setup()
        request = self.request(
            Device("reference_sample", 1, "A"), led_currents={"lamp": 0.01}
        )
        with pytest.raises(ValueError, match="exceeds the slow blade"):
            run_experiment(self.instruments, self.config, request)
        assert chopper.writes == []
        assert self.mux.events == []
        assert ("enabled", True) not in self.led.events
        assert not self.config.output_directories[0].exists()

    def test_chopper_blade_is_applied_before_valid_frequency(self) -> None:
        """Stop, select the blade, then set an allowed frequency and start."""
        chopper = self._chopper_setup()
        run_experiment(
            self.instruments,
            self.config,
            self.request(
                Device("reference_sample", 1, "A"),
                settings={"chopper_frequency": 40},
            ),
        )
        assert chopper.writes == [
            ("enabled", False),
            ("blade", "slow"),
            ("frequency", 40),
            ("enabled", True),
            # Without utilities, cleanup stops the motor and keeps the frequency.
            ("enabled", False),
            ("blade", "slow"),
        ]
        assert self.mono.wavelength == 550.0

    def _with_utilities(self, utilities: str) -> FakeChopper:
        """Add a chopper and utility tables to the configuration.

        Parameters
        ----------
        utilities : str
            TOML utility tables appended to the configuration.

        Returns
        -------
        FakeChopper
            Chopper assembled into self.instruments.
        """
        chopper = self._chopper_setup()
        self.config_path.write_text(
            self.config_path.read_text(encoding="utf-8")
            + '\n[instruments.mono]\ndriver = "virtual_sp2150"\nmode = "virtual"\n'
            + utilities,
            encoding="utf-8",
        )
        self.config = load_experiment_config(self.config_path)
        return chopper

    def test_cleanup_restores_utility_defaults(self) -> None:
        """After a scan the monochromator and chopper rest at utility defaults."""
        chopper = self._with_utilities(
            "\n[utilities.monochromator.wavelength]\ndefault = 600\n"
            "[utilities.chopper.frequency]\ndefault = 30\n"
            "[utilities.chopper.enabled]\ndefault = true\n"
        )
        run_experiment(
            self.instruments,
            self.config,
            self.request(
                Device("reference_sample", 1, "A"), settings={"chopper_frequency": 40}
            ),
        )
        assert self.mono.positions[-1] == 600
        assert chopper.writes[-4:] == [
            ("enabled", False),
            ("blade", "slow"),
            ("frequency", 30),
            ("enabled", True),
        ]

    def test_cleanup_restores_utility_defaults_after_failure(self) -> None:
        """A failed scan still stops the chopper and moves to the rest wavelength."""
        chopper = self._with_utilities(
            "\n[utilities.monochromator.wavelength]\ndefault = 600\n"
            "[utilities.chopper.frequency]\ndefault = 30\n"
        )
        self.converter.fail_nonzero_bias = True
        with pytest.raises(RuntimeError, match="bias assignment failed"):
            run_experiment(
                self.instruments,
                self.config,
                self.request(
                    Device("reference_sample", 1, "A"),
                    settings={"bias": 0.2, "chopper_frequency": 40},
                ),
            )
        assert self.mono.wavelength == 600
        assert chopper.writes[-3:] == [
            ("enabled", False),
            ("blade", "slow"),
            ("frequency", 30),
        ]

    def test_rest_frequency_is_checked_for_the_blade_before_storage(self) -> None:
        """An unusable rest frequency fails before any output or file."""
        chopper = self._with_utilities(
            "\n[utilities.chopper.frequency]\ndefault = 100\n"
        )
        with pytest.raises(ValueError, match="slow blade"):
            self.seed_reference()
        assert chopper.writes == []
        assert not self.config.output_directories[0].exists()

    def test_unsupported_instrument_setting_fails_before_storage(self) -> None:
        """Every fixed instrument setting is validated before any output or file."""
        self.config_path.write_text(
            CONFIG.replace(
                "voltage_limit = 5\n", "voltage_limit = 5\nbrightness = 1\n"
            ),
            encoding="utf-8",
        )
        config = load_experiment_config(self.config_path)
        with pytest.raises(ValueError, match="does not support brightness"):
            run_experiment(
                self.instruments, config, self.request(Device("device", 1, "A"))
            )
        assert not config.output_directories[0].exists()
        assert self.led.events == []

    def test_lit_led_requires_a_configured_voltage_limit(self) -> None:
        """A nonzero LED current needs instruments.NAME.settings.voltage_limit."""
        self.config_path.write_text(
            CONFIG.replace("voltage_limit = 5\n", ""), encoding="utf-8"
        )
        config = load_experiment_config(self.config_path)
        request = self.request(Device("device", 1, "A"), led_currents={"lamp": 0.01})
        with pytest.raises(ValueError, match="instruments.lamp.settings"):
            run_experiment(self.instruments, config, request)
        assert not config.output_directories[0].exists()

    def test_missing_physical_pixel_fails_before_selection_or_storage(self) -> None:
        """Reject an incomplete physical address before creating scan data."""
        with pytest.raises(ValueError):
            run_experiment(
                self.instruments, self.config, self.request(Device("device", 0, "A"))
            )
        assert self.mux.events == []
        assert not self.config.output_directories[0].exists()

    def test_missing_reference_coverage_fails_before_output_enable(self) -> None:
        """Reject a reference without requested wavelength coverage safely."""
        self.config.reference_detectors["ref_a"].calibration_file.write_text(
            "wavelength_nm,eqe\n500,0.5\n501,0.5\n",
            encoding="utf-8",
        )
        run_experiment(
            self.instruments,
            self.config,
            self.request(Device("reference_sample", 1, "A")),
        )
        self.events.clear()
        with pytest.raises(ValueError, match="does not cover 501 nm"):
            run_experiment(
                self.instruments,
                self.config,
                self.request(
                    Device("device", 1, "A"),
                    settings={"start_nm": 501, "stop_nm": 501},
                    led_currents={"lamp": 0.01},
                ),
            )
        assert ("bias_enabled", True) not in self.events
        assert ("enabled", True) not in self.events

    def test_bias_write_failure_still_disables_led_and_parks_monochromator(
        self,
    ) -> None:
        """Attempt the remaining cleanup after bias application fails."""
        self.seed_reference()
        self.events.clear()
        self.converter.fail_nonzero_bias = True
        with pytest.raises(RuntimeError, match="bias assignment failed"):
            run_experiment(
                self.instruments,
                self.config,
                self.request(
                    Device("device", 1, "A"),
                    settings={"bias": 0.2},
                    led_currents={"lamp": 0.01},
                ),
            )
        assert not self.led.enabled
        assert not self.converter.bias_enabled
        assert self.converter.bias == 0.0
        assert self.mono.wavelength == 550.0
        assert ("enabled", False) in self.events

    def test_inherited_configuration_provenance_uses_load_time_snapshots(self) -> None:
        """Save resolved settings and exact source text even if inputs change later."""
        base = self.root / "base.toml"
        base.write_text(CONFIG, encoding="utf-8")
        override = 'extends = "base.toml"\n[experiment.settings.current_to_voltage_converter.bias]\ndefault = 0.1\n'
        self.config_path.write_text(override, encoding="utf-8")
        self.config = load_experiment_config(self.config_path)
        base.write_text("# changed after loading\n", encoding="utf-8")
        self.config_path.write_text("# changed after loading\n", encoding="utf-8")
        (result,) = run_experiment(
            self.instruments,
            self.config,
            self.request(Device("reference_sample", 1, "A")),
        )
        originals = result.directory / "configuration-sources"
        assert (originals / "base.toml").read_text() == CONFIG
        assert (originals / "experiment.toml").read_text() == override
        assert (result.directory / "configuration.toml").read_text() == override
        saved = json.loads(
            (result.directory / "configuration.resolved.json").read_text()
        )
        assert "extends" not in saved
        assert (
            saved["experiment"]["settings"]["current_to_voltage_converter"]["bias"][
                "default"
            ]
            == 0.1
        )

    def test_two_devices_on_one_sample_have_distinct_scan_records(self) -> None:
        """Keep device identities separate even when sample name and timestamp match."""
        with patch(
            "eqe.experiment.run.timestamp", return_value="20260101T000000000000Z"
        ):
            reference, first, second = run_experiment(
                self.instruments,
                self.config,
                self.request(
                    Device("reference_sample", 1, "A"),
                    Device("sample", 1, "B"),
                    Device("sample", 2, "B"),
                ),
            )
        assert first.directory != second.directory
        assert reference.directory.name.endswith("_reference_sample_device_1")
        for number, result in ((1, first), (2, second)):
            assert result.directory.name.endswith(f"_sample_device_{number}")
            metadata = json.loads((result.directory / "metadata.json").read_text())
            assert metadata["sample_name"] == "sample"
            assert metadata["device_number"] == number
            assert metadata["slot"] == "B"
            assert metadata["format_version"] == 3
            assert metadata["user_name"] == "tester"
            assert metadata["experiment_id"] == "run"
            assert result.directory.parent == self.root / "out" / "tester" / "run"
