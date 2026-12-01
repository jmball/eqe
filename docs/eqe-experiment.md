# Running an EQE experiment

This guide explains how an EQE experiment is organized: devices and slots,
scan sequencing, reference selection, and saved data. It does not repeat
configuration values. The example files are the reference for individual
settings, and each field is explained by the comment next to it:

- [examples/experiment.toml](../examples/experiment.toml): the physical
  installation template.
- [examples/virtual-experiment.toml](../examples/virtual-experiment.toml): a
  hardware-free overlay of that template.
- [examples/experiment_cli.py](../examples/experiment_cli.py): the command-line
  program. Its `--help` lists the options, defaults, and limits of the selected
  configuration without connecting to hardware.

Concrete adapter behavior, such as SR830 auto-ranging, is described in
[concrete-adapters.md](concrete-adapters.md). Measurement trade-offs, such as
settling and aliasing, are in
[experiment-configuration.md](experiment-configuration.md).

## Safety

The hardware template connects to instruments and enables outputs during
scans. Before using it, replace addresses, check wiring and limits, and replace
the illustrative `reference-si.csv` and `reference-ge.csv` with real detector
calibrations. The `chopper` and `monochromator` alignment commands also move
hardware. Install the native drivers with the `hardware` extra.

The virtual configuration runs all six roles with native virtual drivers, so
every command is safe to run with it. Its simulations are uncoupled: spectra are
not physically realistic and the readings do not validate instrument behavior.

## Configuration

A configuration file has three parts:

- `resources`: how to reach each physical or virtual controller (address,
  connection options). A resource is reset at session start only when it sets
  `reset = true`. Several instruments may share one.
- `instruments`: what is installed, one adapter each. The role is inferred from
  the driver; several enabled instruments for one singular role are an error,
  and all enabled LED drivers are collected. Each instrument has two tables:
  - `properties`: constructor inputs, such as an LED channel, the shunt
    resistance, filter-wheel thresholds, or the monochromator's
    `alignment_wavelength`.
  - `settings`: fixed values describing the installation, such as input and
    reference wiring, the fitted chopper blade, or an LED's voltage and
    protection limits. They are written after connecting, in the order listed,
    for scans and for the alignment commands.
- `experiment`: the procedure: output folders, reference detectors, wavelength
  intervals, and `experiment.settings`.

`experiment.settings` holds only runtime settings, grouped by role. Each is a
table with a `default` and `minimum`, `maximum`, or `choices`, and callers may
override it within those limits. To decide where a value goes: if it would
change when the setup moves to another lab with the same instruments, it
describes the installation and belongs on the instrument; if you would change
it between two measurements on the same setup, it is a runtime setting.
Hardware capabilities are also enforced, so configuration cannot add
unsupported settings. Omitted settings are left as the instrument currently has
them. Paths are relative to the leaf configuration file.

### Inheritance

A file may name one base file with `extends`, in the same directory. Tables
merge recursively, while scalars and arrays in the leaf replace inherited
values. A value cannot change between a table and a scalar, and cycles are
rejected. Inherited values are explicit settings of the base file, not library
fallbacks. `eqe.configuration.load_toml(path)` returns the merged mapping, and
`load_experiment_config(path)` validates it.

The virtual example uses this to override only resource drivers and addresses,
instrument modes, and output folders. Everything else comes from the hardware
template.

## Samples, devices, and slots

A `Device` has three parts:

- `sample_name`: the physical specimen. It names the output and is independent
  of wiring.
- `device_number`: a one-based numbered unit on that specimen.
- `slot`: the mounting slot (an uppercase letter A..Z) where the specimen sits.

**The slot is required exactly when a device selector is configured, and
rejected otherwise.** A device selector, such as the Snaith multiplexer, maps
`(slot, device_number)` to a physical connection through its configured
`mapping`. Without one, the device is wired directly and has no slot. There is
no default slot. `Device.check_slot()` implements this rule, and both the
experiment and the CLI use it.

Within one run, a sample occupies one slot and a slot holds one sample.

## Running scans from the command line

The CLI reads `--config` first, then builds its options from that file. With no
`--config`, it loads `experiment.toml` beside the script. Help works without
hardware:

```sh
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml --help
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml scan --help
```

A virtual scan of a reference and then a DUT:

```sh
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml scan --experiment-folder demo --device reference_sample:1:A --device sample:2:B
```

This writes results beneath `examples/virtual-measurements/demo/`. Alignment
commands connect only the role they control:

```sh
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml chopper start --frequency 137
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml monochromator --wavelength 550
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml scan --experiment-folder demo/custom --device reference_sample:1:A --device sample:2:B --start-nm 500 --stop-nm 510 --step-nm 5 --duration 0 --led-bias_light-current 0.01
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml chopper stop
```

For a physical setup, use your adapted configuration in place of
`examples/virtual-experiment.toml`. Every command in this section runs as a test
against the virtual configuration, so it stays valid.

`--device` takes `SAMPLE_NAME:DEVICE_NUMBER:SLOT` when a device selector is
configured, and `SAMPLE_NAME:DEVICE_NUMBER` otherwise. Each runtime setting has
an option such as `--start-nm`, and each LED has `--led-NAME-current`
(`--led NAME:CURRENT_A` also works). Omitted options use the configuration
defaults. Only options you pass are recorded as overrides. Use `--duration 0`
for one X/Y pair. Use `--no-auto-settle --settling-time-constants 0` to skip
settling. Omit `--experiment-folder` to use a UTC timestamp. The folder must be
relative and stay inside the output directory.

## Python callers

```python
from eqe.experiment import (
    Device,
    ScanRequest,
    load_experiment_config,
    run_experiment,
)
from eqe.instruments import InstrumentSession, build_instruments

config = load_experiment_config("setup.toml")
instruments = build_instruments(config.system, led_driver_names=config.led_drivers)
request = ScanRequest(
    devices=(Device("reference_sample", 1, "A"), Device("cell_a", 3, "B")),
    experiment_folder="alice/experiment_a",
    settings={"start_nm": 400, "stop_nm": 700, "step_nm": 10, "duration": 2},
    led_currents={"bias_light": 0.01},
)
with InstrumentSession(instruments):
    results = run_experiment(instruments, config, request)
```

The caller owns connections. An optional `on_point` callback receives
`(summary_row, scan_directory, samples_file)` after each point is saved. Its
exceptions stop the run and trigger cleanup. Don't use the instruments from the
callback.

## Scan sequence and cleanup

Before enabling any output, the experiment validates every requested setting
against the configuration limits and the connected adapters. This includes
wavelengths, record capacity, LED and bias values, device slots and selections,
and the chopper frequency for the configured blade.

For each device, in order, the experiment:

1. turns LEDs off and zeros and opens bias, then selects the device;
2. applies every instrument's fixed settings, stopping the chopper first;
3. applies the converter's current compliance, which also fixes its range, and
   the lock-in filter and sample rate;
4. sets and starts the chopper, then applies LED currents and bias;
5. enables bias and the requested LEDs;
6. at each wavelength, moves the monochromator, auto-ranges, settles, acquires,
   and saves the point.

On success or failure, the experiment attempts electrical shutdown and returns
the monochromator to its `alignment_wavelength`. The chopper keeps running, including
after the session closes, so stop it explicitly. Any failure stops the
invocation, and completed points remain saved. If several steps fail, all the
errors are raised together.

Wavelengths run from start to stop in positive steps. Stop is included only when
reached exactly. Every device in an invocation uses the same settings. For
per-sample conditions, run separate invocations into the same experiment folder.

## References and calibration

`experiment.reference_detectors` names each detector by the sample and device
that hold it, together with its calibration CSV. Each `experiment.intervals`
entry assigns a wavelength range to one detector. A scanned device that matches
a detector produces a raw reference scan. Any other device produces an EQE
measurement and needs references.

Calibration CSVs have `wavelength_nm` and fractional `eqe` columns.
Wavelengths must strictly increase. EQE is finite and nonnegative, with no
upper bound of one. A reference scan saves a snapshot of the CSV and must stay
within its coverage.

Before each DUT scan:

- **Detector choice:** if one interval covers the whole scan, its detector is
  used throughout. Otherwise each point uses the first matching inclusive
  interval.
- **Reference choice:** for each required detector, the newest reference scan
  under `reference_measurement_directory` is used, by start time. Incomplete
  scans are eligible, but there is no fallback to older scans and partial scans
  are not combined. Missing coverage fails before outputs are enabled. Copied
  `references/` folders are not searched.
- **Earlier references:** a reference measured earlier in the same invocation is
  available to later DUTs when it is saved under the search directory.

Reference current and detector EQE are interpolated linearly, without
extrapolation, and must be positive:

```text
current_a = raw_R_v / gain_v_per_a
DUT_EQE = detector_EQE * DUT_current_a / reference_current_a
```

X and Y are averaged before deriving R and phase. No dark correction or
uncertainty calculation is applied. `examples/integrated_jsc.py` shows how to
compute short-circuit current density from saved EQE.

## Saved data

Each scan creates a new folder,
`OUTPUT/EXPERIMENT_FOLDER/TIMESTAMP_SAMPLE_device_N/`, containing:

- `TIMESTAMP_SAMPLE_device_N.ref.tsv` or `.eqe.tsv`: wavelength, mean X/Y, raw
  R, phase in degrees, gain, and current. DUT files also have the detector name,
  reference current, reference EQE, and EQE.
- `samples/`: one `time_s`/`x_v`/`y_v` TSV per wavelength.
- `metadata.json` (format version 2): resolved and requested settings,
  instrument modes, the device and slot, references, per-point acquisition
  settings, timestamps, and status or error.
- `configuration.toml` (the leaf file), `configuration-sources/` (every source
  file in the inheritance chain), and `configuration.resolved.json`.
- `references/`: complete copies of the selected reference scans (DUT scans).
- `detector_eqe.csv`: the calibration snapshot (reference scans).

Sample files are written first. Metadata and the summary are then replaced
atomically after each point. This protects completed points from ordinary
interruptions, but not from storage hardware failure.
