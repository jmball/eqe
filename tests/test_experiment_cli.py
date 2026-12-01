"""Configuration-specific CLI help and validation without hardware access."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from examples.experiment_cli import device_argument, main, parse_arguments


class ExperimentCLITests(unittest.TestCase):
    """Exercise two-stage parsing against a different installation file."""

    def setUp(self) -> None:
        """Create an installation with distinctive defaults, limits, and LED name."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "custom.toml"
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
                self.assertRaises(SystemExit) as caught,
            ):
                parse_arguments(arguments)
            self.assertEqual(caught.exception.code, 0)
            self.assertIn("--led-probe-current", output.getvalue())
            self.assertNotIn("--led-bias_light-current", output.getvalue())
            self.assertIn("maximum: 0.2", output.getvalue())
            self.assertIn("default: 173.0", output.getvalue())

    def test_global_help_accepts_configuration_override(self) -> None:
        """Top-level help loads the selected installation without requiring a command."""
        with (
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit) as caught,
        ):
            parse_arguments(["--config", str(self.path), "--help"])
        self.assertEqual(caught.exception.code, 0)

    def test_scan_values_preserve_override_provenance(self) -> None:
        """Configured settings supply defaults without appearing as caller overrides."""
        args, config = parse_arguments(
            [
                "--config",
                str(self.path),
                "scan",
                "--device",
                "cell:1:A",
                "--bias",
                "0.1",
                "--led-probe-current",
                "0.01",
            ]
        )
        self.assertEqual(config.source, self.path)
        self.assertEqual(args.bias, 0.1)
        self.assertEqual(vars(args)["led_current:probe"], 0.01)
        self.assertNotIn("duration", vars(args))
        self.assertNotIn("auto_settle", vars(args))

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
                self.assertRaises(SystemExit) as caught,
            ):
                parse_arguments(
                    [
                        "--config",
                        str(self.path),
                        "scan",
                        "--device",
                        "cell:1:A",
                        option,
                        value,
                    ]
                )
            self.assertEqual(caught.exception.code, 2)

    def test_chopper_uses_selected_frequency_default(self) -> None:
        """Alignment command defaults are loaded from the overridden installation."""
        args, _ = parse_arguments(["--config", str(self.path), "chopper", "start"])
        self.assertEqual(args.frequency, 173)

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
        self.assertEqual(selected.roles, {"chopper": "chopper"})
        self.assertEqual(selected.led_driver_names, ())

    def test_chopper_start_applies_setup_before_frequency_and_enable(self) -> None:
        """Apply caller settings with the motor stopped before starting alignment."""
        events: list[tuple[str, object]] = []

        class RecordingChopper:
            """Record runtime writes while exposing permissive test metadata."""

            attributes = {
                name: SimpleNamespace(writable=True, validate=lambda value: None)
                for name in (
                    "enabled",
                    "blade",
                    "reference_input_mode",
                    "reference_output_mode",
                    "frequency",
                )
            }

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
        self.assertEqual(
            events,
            [
                ("enabled", False),
                ("blade", "MC1F10HP"),
                ("reference_input_mode", "internal_outer"),
                ("reference_output_mode", "inner"),
                ("frequency", 173.0),
                ("enabled", True),
            ],
        )

    def test_device_argument_uses_name_and_one_based_number(self) -> None:
        """Accept named devices with optional slots; reject invalid coordinates."""
        import argparse

        device = device_argument("cell_1:2:A")
        self.assertEqual(
            (device.sample_name, device.slot, device.device_number), ("cell_1", "A", 2)
        )
        self.assertIsNone(device_argument("cell_1:2").slot)
        for value in (
            "cell:left",
            "cell:0",
            "cell:a:A",
            "cell:1:a",
            "cell:1:AA",
            "cell:1:no:extra",
        ):
            with (
                self.subTest(value=value),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                device_argument(value)
