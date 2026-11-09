"""Run configured scans or explicit alignment actions on real instruments.

Unlike the hardware-free demonstrations, this example connects to hardware and
can enable electrical outputs. Review the TOML installation settings first.
Use --help to inspect arguments without connecting.
"""

import argparse
from collections.abc import Mapping
from dataclasses import replace
from math import isfinite
from pathlib import Path

from eqe.experiment import Sample, ScanRequest, load_experiment_config, run_experiment
from eqe.experiment.storage import timestamp
from eqe.instruments import InstrumentSession, build_instruments


def parser() -> argparse.ArgumentParser:
    """Build the example's scan and alignment command parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser without hardware or file I/O.
    """
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("experiment.toml")
    )
    commands = result.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("scan", help="Measure ordered DUTs or named references")
    scan.add_argument("--dut", action="append", required=True, metavar="NAME:SLOT")
    scan.add_argument("--experiment-folder", default=None)
    for name in (
        "bias",
        "start-nm",
        "stop-nm",
        "step-nm",
        "time-constant",
        "sample-rate",
        "duration",
        "settling-time-constants",
        "chopper-frequency",
    ):
        scan.add_argument(f"--{name}", type=float)
    scan.add_argument("--filter-order", type=int)
    scan.add_argument(
        "--auto-settle", action=argparse.BooleanOptionalAction, default=None
    )
    scan.add_argument("--led", action="append", default=[], metavar="NAME:CURRENT_A")
    chopper = commands.add_parser("chopper", help="Start or stop only the chopper")
    chopper.add_argument("action", choices=("start", "stop"))
    chopper.add_argument("--frequency", type=float)
    mono = commands.add_parser(
        "monochromator", help="Set only the alignment wavelength"
    )
    mono.add_argument("--wavelength", type=float)
    return result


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


def main() -> None:
    """Parse caller settings, connect selected instruments, and run one command."""
    argument_parser = parser()
    args = argument_parser.parse_args()
    config = load_experiment_config(args.config)
    if args.command == "scan":
        samples = []
        for value in args.dut:
            name, _, slot = value.partition(":")
            samples.append(Sample(name, slot))
        settings = {
            key: value
            for key, value in vars(args).items()
            if key in config.limits and value is not None
        }
        currents = {}
        for value in args.led:
            name, separator, current = value.partition(":")
            if not separator or name in currents:
                argument_parser.error("Each --led must be a unique NAME:CURRENT_A")
            currents[name] = float(current)
        request = ScanRequest(
            tuple(samples), args.experiment_folder or timestamp(), settings, currents
        )
        instruments = build_instruments(config.system, led_driver_names=config.leds)
        with InstrumentSession(instruments):
            results = run_experiment(
                instruments, config, request, on_point=report_point
            )
        for result in results:
            print(result.summary_file)
        return

    role = "chopper" if args.command == "chopper" else "monochromator"
    if role not in config.system.roles:
        argument_parser.error(f"No {role} role is configured")
    system = replace(config.system, roles={role: config.system.roles[role]})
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
                info = chopper.attributes.get("frequency")
                if info is None:
                    raise ValueError("Chopper does not expose frequency")
                info.validate(frequency)
                if info.writable:
                    chopper.frequency = frequency
                elif chopper.frequency != frequency:
                    raise ValueError(
                        "Requested frequency differs from fixed chopper frequency"
                    )
            chopper.enabled = args.action == "start"
        else:
            mono = instruments.monochromator
            assert mono is not None
            wavelength = (
                config.default_wavelength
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
