"""Run configured EQE scans or explicit alignment actions.

The default experiment.toml connects to physical instruments and can enable
outputs. Use --config examples/virtual-experiment.toml for a hardware-free run with the
same experiment settings. Review installation settings before measurement;
--help inspects arguments without connecting.
"""

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from math import isfinite
from pathlib import Path

from eqe.experiment import (
    Device,
    ScanRequest,
    load_experiment_config,
    run_experiment,
)
from eqe.experiment.config import (
    ExperimentConfig,
    Setting,
    resolve_request,
    validate_name,
)
from eqe.instruments import InstrumentSession, build_instruments
from eqe.instruments.settings import apply_settings, validate_settings


def device_argument(text: str) -> Device:
    """Parse a device identity and its mounting slot.

    Parameters
    ----------
    text : str
        SAMPLE_NAME:DEVICE_NUMBER:SLOT. Device numbers start at one; slot letters
        are A..Z. Every installation has a device selector mapping (directly
        wired installations use the direct selector), so the slot is required.

    Returns
    -------
    Device
        One numbered device on a named sample, with its mounting slot.
    """
    parts = text.split(":")
    if len(parts) == 3 and parts[0]:
        try:
            device_number = int(parts[1])
        except ValueError:
            pass
        else:
            slot = parts[2]
            if device_number > 0 and len(slot) == 1 and "A" <= slot <= "Z":
                return Device(parts[0], device_number, slot)
    raise argparse.ArgumentTypeError(
        "expected SAMPLE_NAME:DEVICE_NUMBER:SLOT (e.g. sample_1:2:A)"
    )


def name_argument(field_name: str) -> Callable[[str], str]:
    """Create a converter for a name used as a saved path component.

    Parameters
    ----------
    field_name : str
        Field label used in error messages.

    Returns
    -------
    callable
        Converter raising argparse.ArgumentTypeError for invalid names.
    """

    def convert(text: str) -> str:
        """Validate one name argument.

        Parameters
        ----------
        text : str
            Command-line value.

        Returns
        -------
        str
            Validated name.
        """
        try:
            return validate_name(text, field_name)
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from error

    return convert


def numeric_argument(
    setting: Setting, *, integer: bool = False
) -> Callable[[str], float | int]:
    """Create CLI numeric conversion with installation limits.

    Parameters
    ----------
    setting : Setting
        Inclusive bounds and choices from TOML.
    integer : bool, optional
        Require an integer instead of a floating-point value.

    Returns
    -------
    callable
        Argument converter raising argparse.ArgumentTypeError on invalid input.
    """

    def convert(text: str) -> float | int:
        """Convert and validate one numeric argument.

        Parameters
        ----------
        text : str
            Command-line value.

        Returns
        -------
        float or int
            Finite value within configured limits.
        """
        try:
            value = int(text) if integer else float(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError("expected a number") from error
        if not isfinite(value):
            raise argparse.ArgumentTypeError("expected a finite number")
        if setting.minimum is not None and value < setting.minimum:
            raise argparse.ArgumentTypeError(f"minimum is {setting.minimum:g}")
        if setting.maximum is not None and value > setting.maximum:
            raise argparse.ArgumentTypeError(f"maximum is {setting.maximum:g}")
        if setting.choices and value not in setting.choices:
            raise argparse.ArgumentTypeError(f"allowed values: {setting.choices}")
        return value

    return convert


def setting_help(setting: Setting) -> str:
    """Describe a configured setting's effective default and limits.

    Parameters
    ----------
    setting : Setting
        Default and constraints loaded from TOML.

    Returns
    -------
    str
        Help text independent of argument-parser defaults.
    """
    parts = [f"default: {setting.default}"]
    if setting.minimum is not None:
        parts.append(f"minimum: {setting.minimum:g}")
    if setting.maximum is not None:
        parts.append(f"maximum: {setting.maximum:g}")
    if setting.choices:
        parts.append(f"choices: {', '.join(map(str, setting.choices))}")
    return "; ".join(parts)


def parser(config: ExperimentConfig) -> argparse.ArgumentParser:
    """Build commands and measurement options from a loaded configuration.

    Parameters
    ----------
    config : ExperimentConfig
        Setting defaults, limits, choices, and available LEDs.

    Returns
    -------
    argparse.ArgumentParser
        Parser without hardware I/O. Omitted overrides remain absent so the
        experiment resolves TOML defaults and records only caller overrides.
    """
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path, default=config.source)
    commands = result.add_subparsers(dest="command", required=True)
    scan = commands.add_parser(
        "scan",
        help="Scan numbered devices on named samples, including reference devices",
    )
    available = "; ".join(
        f"slot {slot}: devices {', '.join(map(str, numbers))}"
        for slot, numbers in config.device_slots.items()
    )
    scan.add_argument(
        "--device",
        dest="devices",
        action="append",
        required=True,
        type=device_argument,
        metavar="SAMPLE_NAME:DEVICE_NUMBER:SLOT",
        help=(
            "Device to scan, in order; repeat for more devices. SLOT is the "
            f"mounting slot A..Z. Configured: {available}."
        ),
    )
    scan.add_argument(
        "--user-name",
        required=True,
        type=name_argument("user_name"),
        help=(
            "Operator name; scans are mirrored to LOCATION/USER_NAME/EXPERIMENT_ID "
            "at every reachable output directory"
        ),
    )
    scan.add_argument(
        "--experiment-id",
        required=True,
        type=name_argument("experiment_id"),
        help=(
            "Experiment identifier; EQE scans use references measured in the "
            "same user/experiment directory"
        ),
    )
    for name, setting in config.limits.items():
        option = "--" + name.replace("_", "-")
        if isinstance(setting.default, bool):
            scan.add_argument(
                option,
                action=argparse.BooleanOptionalAction,
                default=argparse.SUPPRESS,
                help=setting_help(setting),
            )
        else:
            # Manual settling is ignored in automatic mode. Validate its limits
            # during request resolution only when manual mode is selected.
            converter = (
                float
                if name == "settling_time_constants"
                else numeric_argument(setting, integer=isinstance(setting.default, int))
            )
            scan.add_argument(
                option,
                type=converter,
                default=argparse.SUPPRESS,
                help=setting_help(setting),
            )
    for name, led in config.led_drivers.items():
        scan.add_argument(
            f"--led-{name}-current",
            dest=f"led_current:{name}",
            metavar="CURRENT_A",
            type=numeric_argument(led.current),
            default=argparse.SUPPRESS,
            help=f"{name} current (A); {setting_help(led.current)}",
        )
    scan.add_argument(
        "--led",
        action="append",
        default=[],
        metavar="NAME:CURRENT_A",
        help="LED current override; configured LEDs: " + ", ".join(config.led_drivers),
    )
    chopper = commands.add_parser("chopper", help="Start or stop only the chopper")
    chopper.add_argument("action", choices=("start", "stop"))
    setting = config.limits["chopper_frequency"]
    chopper.add_argument(
        "--frequency",
        type=numeric_argument(setting),
        default=setting.default,
        help=setting_help(setting),
    )
    mono = commands.add_parser(
        "monochromator", help="Set only the alignment wavelength"
    )
    mono_name = config.system.roles.get("monochromator")
    configured = (
        None
        if mono_name is None
        else config.system.instruments[mono_name].properties.get("alignment_wavelength")
    )
    mono.add_argument(
        "--wavelength",
        type=float,
        default=None,
        help="Wavelength (nm); default: the monochromator's alignment_wavelength"
        + ("" if configured is None else f" ({configured:g})"),
    )
    return result


def parse_arguments(
    argv: Sequence[str] | None = None,
) -> tuple[argparse.Namespace, ExperimentConfig]:
    """Read --config first, then parse configuration-specific options and help.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments excluding the executable; None reads the process arguments.

    Returns
    -------
    tuple
        Parsed arguments and their installation configuration. Help exits before
        constructing or connecting any instrument adapters.
    """
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("experiment.toml")
    )
    initial, remaining = bootstrap.parse_known_args(argv)
    try:
        config = load_experiment_config(initial.config)
    except (OSError, ValueError, TypeError) as error:
        bootstrap.error(str(error))
    return parser(config).parse_args(remaining), config


def report_point(
    row: Mapping[str, object], directory: Path, samples_file: Path
) -> None:
    """Print saved point summaries without retaining raw records.

    Parameters
    ----------
    row : mapping
        Wavelength summary received after saving.
    directory, samples_file : pathlib.Path
        Saved scan folder and raw sample file.
    """
    print(f"{directory.name}: {row}; samples={samples_file.name}")


def report_warning(message: str) -> None:
    """Print a save-location warning to standard error.

    Parameters
    ----------
    message : str
        Warning issued at most once per save location per scan.
    """
    print(f"warning: {message}", file=sys.stderr)


def main() -> None:
    """Parse caller settings, connect selected instruments, and run one command."""
    args, config = parse_arguments()
    argument_parser = parser(config)
    if args.command == "scan":
        devices = args.devices
        settings = {
            key: value
            for key, value in vars(args).items()
            if key in config.limits and value is not None
        }
        currents = {
            key.removeprefix("led_current:"): value
            for key, value in vars(args).items()
            if key.startswith("led_current:")
        }
        for value in args.led:
            name, separator, current = value.partition(":")
            if not separator or name in currents:
                argument_parser.error("Each --led must be a unique NAME:CURRENT_A")
            if name not in config.led_drivers:
                argument_parser.error(f"Unknown LED {name!r}")
            try:
                currents[name] = numeric_argument(config.led_drivers[name].current)(
                    current
                )
            except argparse.ArgumentTypeError as error:
                argument_parser.error(str(error))
        request = ScanRequest(
            tuple(devices), args.user_name, args.experiment_id, settings, currents
        )
        try:
            resolve_request(config, request)
        except (TypeError, ValueError) as error:
            argument_parser.error(str(error))
        instruments = build_instruments(
            config.system, led_driver_names=config.led_drivers
        )
        with InstrumentSession(instruments):
            results = run_experiment(
                instruments,
                config,
                request,
                on_point=report_point,
                on_warning=report_warning,
            )
        for result in results:
            print(result.summary_file)
        return

    role = "chopper" if args.command == "chopper" else "monochromator"
    if role not in config.system.roles:
        argument_parser.error(f"No {role} role is configured")
    system = replace(
        config.system,
        roles={role: config.system.roles[role]},
        led_driver_names=(),
    )
    instruments = build_instruments(system)
    with InstrumentSession(instruments):
        if args.command == "chopper":
            chopper = instruments.chopper
            assert chopper is not None
            if (
                "enabled" not in chopper.attributes
                or not chopper.attributes["enabled"].writable
            ):
                raise ValueError("This chopper does not support start/stop")
            if args.action == "start":
                setting = config.limits["chopper_frequency"]
                assert setting.default is not None
                frequency = (
                    args.frequency
                    if args.frequency is not None
                    else float(setting.default)
                )
                if (
                    not isfinite(frequency)
                    or frequency <= 0
                    or (setting.minimum is not None and frequency < setting.minimum)
                    or (setting.maximum is not None and frequency > setting.maximum)
                    or (setting.choices and frequency not in setting.choices)
                ):
                    raise ValueError("Chopper frequency violates configured limits")
                fixed = config.instrument_settings("chopper")
                validate_settings(chopper, fixed)
                # Check the frequency against the configured blade before writing.
                chopper.validate_frequency(frequency, fixed)
                if fixed:
                    # Blade and reference modes change only while stopped.
                    chopper.enabled = False
                    apply_settings(chopper, fixed)
                if chopper.attributes["frequency"].writable:
                    chopper.frequency = frequency
            chopper.enabled = args.action == "start"
        else:
            mono = instruments.monochromator
            assert mono is not None
            apply_settings(mono, config.instrument_settings("monochromator"))
            wavelength = (
                mono.alignment_wavelength
                if args.wavelength is None
                else args.wavelength
            )
            for name in ("start_nm", "stop_nm"):
                setting = config.limits[name]
                if (
                    not isfinite(wavelength)
                    or (setting.minimum is not None and wavelength < setting.minimum)
                    or (setting.maximum is not None and wavelength > setting.maximum)
                ):
                    raise ValueError("Alignment wavelength violates configured limits")
            mono.wavelength = wavelength


if __name__ == "__main__":
    main()
