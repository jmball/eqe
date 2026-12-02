"""Configuration-specific CLI help and validation without hardware access."""

import contextlib
import io
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from eqe.instruments.attributes import AttributeInfo
from examples.experiment_cli import device_argument, main, parse_arguments


class ExperimentCLITests:
    """Exercise two-stage parsing against a different installation file."""

    @pytest.fixture(autouse=True)
    def prepare(self, tmp_path: Path) -> None:
        """Create an installation with distinctive defaults, limits, and LED name.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Per-test directory supplied by pytest.
        """
        self.path = tmp_path / "custom.toml"
        text = Path("examples/experiment.toml").read_text(encoding="utf-8")
        text = text.replace("bias_light", "probe")
        text = text.replace("maximum = 1.0\n", "maximum = 0.2\n")
        text = text.replace("default = 137.0", "default = 173.0")
        self.path.write_text(text, encoding="utf-8")

    def test_help_uses_selected_configuration_before_and_after_command(self) -> None:
        """An override controls help even when placed after the subcommand."""
        for arguments in (
            ["--config", str(self.path), "scan", "--help"],
            ["scan", "--config", str(self.path), "--help"],
        ):
            output = io.StringIO()
            with (
                contextlib.redirect_stdout(output),
                pytest.raises(SystemExit) as caught,
            ):
                parse_arguments(arguments)
            assert caught.value.code == 0
            assert "--led-probe-current" in output.getvalue()
            assert "--led-bias_light-current" not in output.getvalue()
            assert "maximum: 0.2" in output.getvalue()
            assert "default: 173.0" in output.getvalue()

    def test_global_help_accepts_configuration_override(self) -> None:
        """Top-level help loads the selected installation without requiring a command."""
        with (
            contextlib.redirect_stdout(io.StringIO()),
            pytest.raises(SystemExit) as caught,
        ):
            parse_arguments(["--config", str(self.path), "--help"])
        assert caught.value.code == 0

    def test_scan_values_preserve_override_provenance(self) -> None:
        """Configured settings supply defaults without appearing as caller overrides."""
        args, config = parse_arguments(
            [
                "--config",
                str(self.path),
                "scan",
                "--device",
                "cell:1:A",
                "--user-name",
                "alice",
                "--experiment-id",
                "run-1",
                "--bias",
                "0.1",
                "--led-probe-current",
                "0.01",
            ]
        )
        assert config.source == self.path
        assert (args.user_name, args.experiment_id) == ("alice", "run-1")
        assert args.bias == 0.1
        assert vars(args)["led_current:probe"] == 0.01
        assert "duration" not in vars(args)
        assert "auto_settle" not in vars(args)

    def test_limits_choices_and_integer_settings_are_enforced(self) -> None:
        """Invalid configured numbers are rejected during parsing without connections."""
        for option, value in (
            ("--bias", "0.3"),
            ("--sample-rate", "3"),
            ("--filter-order", "2.5"),
            ("--led-probe-current", "0.03"),
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                pytest.raises(SystemExit) as caught,
            ):
                parse_arguments(
                    [
                        "--config",
                        str(self.path),
                        "scan",
                        "--device",
                        "cell:1:A",
                        "--user-name",
                        "alice",
                        "--experiment-id",
                        "run-1",
                        option,
                        value,
                    ]
                )
            assert caught.value.code == 2

    def test_chopper_uses_selected_frequency_default(self) -> None:
        """Alignment command defaults are loaded from the overridden installation."""
        args, _ = parse_arguments(["--config", str(self.path), "chopper", "start"])
        assert args.frequency == 173

    def test_alignment_excludes_declared_led_roles(self) -> None:
        """An alignment command assembles only its role despite configured LEDs."""
        with (
            patch(
                "sys.argv",
                ["experiment_cli.py", "--config", str(self.path), "chopper", "stop"],
            ),
            patch("examples.experiment_cli.build_instruments") as build,
            patch("examples.experiment_cli.InstrumentSession"),
        ):
            build.return_value.chopper.attributes = {
                "enabled": SimpleNamespace(writable=True)
            }
            main()
        selected = build.call_args.args[0]
        assert selected.roles == {"chopper": "chopper"}
        assert selected.led_driver_names == ()

    def test_chopper_start_applies_setup_before_frequency_and_enable(self) -> None:
        """Apply caller settings with the motor stopped before starting alignment."""
        events: list[tuple[str, object]] = []

        class RecordingChopper:
            """Record runtime writes while exposing permissive test metadata."""

            attributes = {
                name: AttributeInfo(
                    bool if name == "enabled" else object, writable=True
                )
                for name in (
                    "enabled",
                    "blade",
                    "reference_input_mode",
                    "reference_output_mode",
                    "frequency",
                )
            }

            def validate_frequency(
                self,
                frequency: object,
                settings: Mapping[str, object] | None = None,
            ) -> object:
                """Record the pre-write frequency check.

                Parameters
                ----------
                frequency : object
                    Requested frequency in hertz.
                settings : mapping or None, optional
                    Setup settings the check must account for.

                Returns
                -------
                object
                    The unchanged frequency.
                """
                events.append(("validate_frequency", (frequency, dict(settings or {}))))
                return frequency

            def __setattr__(self, name: str, value: object) -> None:
                """Record a requested property assignment.

                Parameters
                ----------
                name : str
                    Property being written.
                value : object
                    Requested setting.
                """
                events.append((name, value))
                object.__setattr__(self, name, value)

        with (
            patch(
                "sys.argv",
                ["experiment_cli.py", "--config", str(self.path), "chopper", "start"],
            ),
            patch("examples.experiment_cli.build_instruments") as build,
            patch("examples.experiment_cli.InstrumentSession"),
        ):
            build.return_value.chopper = RecordingChopper()
            main()
        assert events == [
            (
                "validate_frequency",
                (
                    173.0,
                    {
                        "blade": "MC1F10HP",
                        "reference_input_mode": "internal_outer",
                        "reference_output_mode": "inner",
                    },
                ),
            ),
            ("enabled", False),
            ("blade", "MC1F10HP"),
            ("reference_input_mode", "internal_outer"),
            ("reference_output_mode", "inner"),
            ("frequency", 173.0),
            ("enabled", True),
        ]

    def _parse_scan_device(
        self,
        path: Path,
        device: str,
        user_name: str = "alice",
        experiment_id: str = "run-1",
    ) -> tuple[int, str]:
        """Parse one scan --device value and capture the exit status and stderr.

        Parameters
        ----------
        path : pathlib.Path
            Configuration file to parse against.
        device : str
            Command-line --device value.
        user_name, experiment_id : str, optional
            Command-line name values; defaults are valid.

        Returns
        -------
        tuple of int and str
            Exit status (0 when parsing succeeds) and captured error output.
        """
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            try:
                parse_arguments(
                    [
                        "--config",
                        str(path),
                        "scan",
                        "--device",
                        device,
                        "--user-name",
                        user_name,
                        "--experiment-id",
                        experiment_id,
                    ]
                )
            except SystemExit as caught:
                return int(caught.code or 0), errors.getvalue()
        return 0, errors.getvalue()

    def test_device_requires_slot_and_help_lists_mapping(self) -> None:
        """SLOT is always required, and help lists the configured devices."""
        status, errors = self._parse_scan_device(self.path, "cell:1")
        assert status == 2
        assert "SAMPLE_NAME:DEVICE_NUMBER:SLOT" in errors
        assert self._parse_scan_device(self.path, "cell:6:A")[0] == 0
        output = io.StringIO()
        with contextlib.redirect_stdout(output), pytest.raises(SystemExit):
            parse_arguments(["--config", str(self.path), "scan", "--help"])
        help_text = " ".join(output.getvalue().split())
        assert "SAMPLE_NAME:DEVICE_NUMBER:SLOT" in help_text
        assert "slot A: devices 1, 2, 3, 4, 5, 6" in help_text
        assert "--user-name" in help_text
        assert "--experiment-id" in help_text

    def test_direct_selector_lists_mapping_without_hardware(self) -> None:
        """A direct selector supplies slots and devices for unswitched wiring."""
        lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
        kept = []
        skipping = False
        for line in lines:
            if line.startswith("["):
                skipping = line.startswith(
                    ("[resources.device_selector", "[instruments.device_selector")
                )
            if not skipping:
                kept.append(line)
        kept.append(
            '\n[instruments.device_selector]\ndriver = "direct"\nmode = "hardware"\n'
            "[instruments.device_selector.properties.mapping]\nB = [1, 2]\n"
        )
        direct = self.path.with_name("direct.toml")
        direct.write_text("".join(kept), encoding="utf-8")
        assert self._parse_scan_device(direct, "cell:1:B")[0] == 0
        output = io.StringIO()
        with contextlib.redirect_stdout(output), pytest.raises(SystemExit):
            parse_arguments(["--config", str(direct), "scan", "--help"])
        assert "slot B: devices 1, 2" in " ".join(output.getvalue().split())

    def test_selector_is_required(self) -> None:
        """Configurations without any device selector are rejected."""
        lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
        kept = []
        skipping = False
        for line in lines:
            if line.startswith("["):
                skipping = line.startswith(
                    ("[resources.device_selector", "[instruments.device_selector")
                )
            if not skipping:
                kept.append(line)
        missing = self.path.with_name("missing.toml")
        missing.write_text("".join(kept), encoding="utf-8")
        status, errors = self._parse_scan_device(missing, "cell:1:A")
        assert status == 2
        assert "device selector is required" in errors

    def test_user_and_experiment_names_are_validated(self, subtests) -> None:
        """Unsafe user names and experiment IDs fail during parsing."""
        for user_name, experiment_id in (
            ("a b", "run"),
            ("alice", "../run"),
            (".hidden", "run"),
            ("alice", "x" * 65),
        ):
            with subtests.test(user_name=user_name, experiment_id=experiment_id):
                status, errors = self._parse_scan_device(
                    self.path, "cell:1:A", user_name, experiment_id
                )
                assert status == 2
                assert "invalid" in errors

    def test_device_argument_uses_name_and_one_based_number(self, subtests) -> None:
        """Accept named devices with slots; reject invalid coordinates."""
        import argparse

        device = device_argument("cell_1:2:A")
        assert (device.sample_name, device.slot, device.device_number) == (
            "cell_1",
            "A",
            2,
        )
        for value in (
            "cell_1:2",
            "cell:left",
            "cell:0",
            "cell:a:A",
            "cell:1:a",
            "cell:1:AA",
            "cell:1:no:extra",
        ):
            with (
                subtests.test(value=value),
                pytest.raises(argparse.ArgumentTypeError),
            ):
                device_argument(value)
