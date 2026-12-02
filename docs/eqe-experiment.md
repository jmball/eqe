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
- The [experiment-control server](server.md) and [GUI](gui.md): the same
  scans and utilities from a browser, with live plots and a Stop button,
  for several viewers at once. Check a new installation with the
  [hardware acceptance checklist](hardware-acceptance.md).

Concrete adapter behavior, such as SR830 auto-ranging, is described in
[concrete-adapters.md](concrete-adapters.md). Measurement trade-offs, such as
settling and aliasing, are in
[experiment-configuration.md](experiment-configuration.md).

## Safety

The hardware template connects to instruments and enables outputs during
scans. Before using it, replace addresses, check wiring and limits, and replace
the illustrative `reference-si.csv` and `reference-ge.csv` with real detector
calibrations. The `utility` commands, such as chopper and monochromator
alignment, also move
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
    resistance, or filter-wheel thresholds.
  - `settings`: fixed values describing the installation, such as input and
    reference wiring, the fitted chopper blade, or an LED's voltage and
    protection limits. They are written after connecting, in the order listed,
    for scans and for utilities.
- `utilities` (optional): inputs for stand-alone setup actions, such as the
  alignment wavelength and chopper frequency. Their defaults are also the rest
  state restored after every scan. See [Utilities](#utilities).
- `experiment`: the procedure: save locations, reference detectors,
  wavelength intervals, and `experiment.settings`.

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

**Every configuration has a device selector, and every device names its slot.**
The selector's `mapping` lists the slots and the device numbers available in
each; `ExperimentConfig.device_slots` exposes them, and devices outside the
mapping are rejected before any instrument is used. A switching selector, such
as the Snaith multiplexer, maps each `(slot, device_number)` to a physical
connection. For directly wired devices without a multiplexer, use the
resource-free `direct` selector. It only checks selections against its mapping,
which lists device numbers per slot:

```toml
[instruments.device_selector]
driver = "direct"
mode = "hardware"
[instruments.device_selector.properties.mapping]
A = [1, 2, 3, 4, 5, 6]
```

Within one run, a sample occupies one slot and a slot holds one sample. With
the single-slot example mapping, a reference and a DUT are therefore measured in
separate runs with the same user name and experiment ID.

Sample names, user names, and experiment IDs become folder and file names. Each
must be 1 to 64 characters from `A-Z`, `a-z`, `0-9`, `.`, `_`, and `-`, and must
not start with `.`. `eqe.experiment.config.validate_name()` applies this rule.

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
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml scan --user-name demo --experiment-id first --device ref_si:1:A
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml scan --user-name demo --experiment-id first --device sample:2:A
```

This writes results beneath `examples/virtual-measurements/demo/first/`. The
DUT scan uses the reference measured just before it in the same experiment.
Utility commands connect only the role they control. Omitted options use the
utility defaults:

```sh
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml utility chopper --enabled
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml utility monochromator --wavelength 600
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml scan --user-name demo --experiment-id custom --device ref_si:1:A --start-nm 500 --stop-nm 510 --step-nm 5 --duration 0
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml scan --user-name demo --experiment-id custom --device sample:2:A --start-nm 500 --stop-nm 510 --step-nm 5 --duration 0 --led-bias_light-current 0.01
uv run python examples/experiment_cli.py --config examples/virtual-experiment.toml utility chopper
```

For a physical setup, use your adapted configuration in place of
`examples/virtual-experiment.toml`. Every command in this section runs as a test
against the virtual configuration, so it stays valid.

`--device` takes `SAMPLE_NAME:DEVICE_NUMBER:SLOT`; `scan --help` lists the
configured slots and devices. `--user-name` and `--experiment-id` are required
and choose the folder `LOCATION/USER_NAME/EXPERIMENT_ID/` at every save
location. Save-location warnings are printed to standard error. Each runtime
setting has an option such as `--start-nm`, and each LED has
`--led-NAME-current` (`--led NAME:CURRENT_A` also works). Omitted options use
the configuration defaults. Only options you pass are recorded as overrides. Use
`--duration 0` for one X/Y pair. Use `--no-auto-settle
--settling-time-constants 0` to skip settling.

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
    devices=(Device("ref_si", 1, "A"), Device("cell_a", 3, "A")),
    user_name="alice",
    experiment_id="experiment_a",
    settings={"start_nm": 400, "stop_nm": 700, "step_nm": 10, "duration": 2},
    led_currents={"bias_light": 0.01},
)
with InstrumentSession(instruments):
    results = run_experiment(instruments, config, request)
```

The caller owns connections. Hold the instrument lock while using hardware,
as the CLI and server do: `config.lock("my-script")` returns an
`InstrumentLock` (or None for an all-virtual configuration) to use as a context
manager; see [the server guide](server.md#one-program-on-the-instruments-at-a-time).
The CLI refuses a command, with exit status 2, while another program holds it.
An optional `on_point` callback receives
`(summary_row, scan_directory, samples_file)` after each point is saved. Its
exceptions stop the run and trigger cleanup. Don't use the instruments from the
callback.

### Validating requests and building forms

`check_request(config, request)` validates a request without touching
instruments or files and reports every problem, not just the first: each error
is keyed by its setting's request key (such as `start_nm`), `led_currents.NAME`,
`devices`, `user_name`, `experiment_id`, or `request` for problems involving
several fields. It also lists settings that the other values make inactive,
such as `settling_time_constants` while `auto_settle` is true.
`resolve_request()` raises the first error. Pass `record_capacity` to also
check record length: use the `buffer_capacity` of a constructed lock-in
adapter, which is the smaller of the hardware capacity reported by its driver
and any configured `max_record_samples` (required only for streaming
instruments). Construction needs no connection. Without it, record length is
checked against the connected adapter before outputs are enabled.

`eqe.experiment.schema` describes the configured settings and utilities for
user interfaces: `settings_schema()` and `utilities_schema()` return groups of
fields with path, label, unit, type, default, limits, and choices, and
`check_form()` validates form values keyed by setting path (such as
`chopper.frequency` or `led_drivers.bias_light.current`) with
`check_request()`. Field labels, units, and types come from the library's
`SETTING_FIELDS` and `UTILITY_FIELDS` tables, which also define what the
configuration parser accepts.

### Stopping a run

Pass a `threading.Event` as `run_experiment(..., stop=event)` and call
`event.set()` from another thread to stop. The run checks it before each device
and each step, and lock-in settling, ranging, and record waits end as soon as it
is set. A single instrument command already in progress, such as a
monochromator move or a native auto-ranging command, completes first, so the
worst-case delay is the remainder of that command. The run then cleans up as
for any failure (outputs off, rest state restored), skips the remaining
devices, and raises `eqe.instruments.MeasurementStopped`. The stopped scan keeps
its saved points; its metadata has status `interrupted` and `stopped: true`, so
a stopped reference is never used. Processes are never killed to stop faster,
because that would skip cleanup and leave outputs on. On the command line,
Ctrl-C interrupts the run and also triggers cleanup.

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

On success or failure, the experiment attempts electrical shutdown and then
restores the rest state given by the utility defaults: the monochromator
wavelength, the chopper frequency, and the chopper motor state. Without
utilities, the monochromator returns to 550 nm, the chopper stops, and its
frequency is left unchanged. Closing a session does not change the chopper's
motor state. Any failure stops the invocation, and completed points remain
saved. If several steps fail, all the errors are raised together.

## Utilities

Utilities are stand-alone actions for setting up an experiment. The optional
top-level `utilities` table configures their inputs, one table per field, each
with a `default` plus `minimum`, `maximum`, or `choices` (booleans take only a
`default`):

| Utility | Field | Unit | Action |
|---|---|---|---|
| `monochromator` | `wavelength` | nm | Apply fixed settings, move, and check the read-back position |
| `chopper` | `frequency` | Hz | Set the frequency, checked against the configured blade first |
| `chopper` | `enabled` | | Start: stop, apply fixed settings, set frequency, start. Stop: stop, apply fixed settings, set frequency |

Each run applies every configured field of one utility; omitted values use the
defaults. A field that is not configured offers no input. Starting a running
chopper briefly stops it, because its blade and reference modes are written
only while stopped. Utility defaults are also the rest state after every scan,
so a utility table describes both the alignment state and the post-scan state.
`eqe.experiment.utilities.run_utility()` runs a utility on connected
instruments; the CLI `utility NAME` command and the GUI use it.

Wavelengths run from start to stop in positive steps. Stop is included only when
reached exactly. Every device in an invocation uses the same settings. For
per-sample conditions, run separate invocations with the same user name and
experiment ID.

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
- **Reference choice:** for each required detector, the newest completed
  reference scan in the same experiment directory
  (`USER_NAME/EXPERIMENT_ID/` at any reachable save location) is used, by start
  time. Copies of one scan at several locations count as one scan. References from
  other experiments or users are never used, so measure references for each
  experiment. Scans whose status is not `complete` (interrupted, or left
  `running` by a crashed process) are ignored. There is no fallback to older
  complete scans when the newest lacks coverage, and partial scans are not
  combined. Missing coverage fails before outputs are enabled. Copied
  `references/` folders are not searched.
- **Earlier references:** a reference measured earlier in the same experiment,
  including earlier in the same invocation, is available to later DUTs.

Reference current and detector EQE are interpolated linearly, without
extrapolation, and must be positive:

```text
current_a = raw_R_v / gain_v_per_a
DUT_EQE = detector_EQE * DUT_current_a / reference_current_a
```

X and Y are averaged before deriving R and phase. No dark correction or
uncertainty calculation is applied. `examples/integrated_jsc.py` shows how to
compute short-circuit current density from saved EQE.

## Save locations

`experiment.output_directories` lists one or more save locations, primary
first, for example a backed-up network share followed by a local disk. Every
scan is mirrored to each location that works; a scan fails only when no
location can save it.

- **Before each scan**, before any output is enabled, every location is probed
  in parallel: the experiment directory is created, a probe file is written and
  removed, and completed references there are listed. A location that fails or
  does not answer within `experiment.write_timeout` (default 10 s) is left out of
  that whole scan. If none answers, the scan fails.
- **During a scan**, each location has its own background writer, so a stalled
  share delays neither measurement nor cleanup. A point counts as saved once one
  location confirms it, and only then is `on_point` called. A location whose
  write fails, or does not finish within `write_timeout`, is dropped for the
  rest of the scan and may keep a partial copy with status `running`. If the
  last location fails, the scan stops and cleans up.
- **Warnings** are issued at most once per location per scan, whether the
  location failed the probe or failed mid-scan. They name the scan folder that
  is missing or incomplete there, go to the `eqe.experiment.run` logger and the
  `on_warning` callback, and are printed by the CLI. Each scan's metadata lists
  the configured locations and those that did not receive it.
- **Nothing is synchronized automatically.** Copy scans saved while a location
  was unavailable to it by hand.
- A location with a filesystem operation still blocked from an earlier scan is
  skipped until that operation finishes, because Python cannot interrupt it.

`ScanResult.copies` maps each location that holds a complete copy to its scan
folder; `ScanResult.directory` is the first of them in configured order.

## Saved data

Each scan creates a new folder at every save location,
`LOCATION/USER_NAME/EXPERIMENT_ID/TIMESTAMP_SAMPLE_device_N/`, containing:

- `TIMESTAMP_SAMPLE_device_N.ref.tsv` or `.eqe.tsv`: wavelength, mean X/Y, raw
  R, phase in degrees, gain, and current. DUT files also have the detector name,
  reference current, reference EQE, and EQE.
- `samples/`: one `time_s`/`x_v`/`y_v` TSV per wavelength.
- `metadata.json` (format version 3): the user name and experiment ID, resolved
  and requested settings, instrument modes, the device and slot, references,
  per-point acquisition settings, timestamps, the configured and unavailable
  save locations, and status (`running`, `complete`, or `interrupted`) or error.
- `configuration.toml` (the leaf file), `configuration-sources/` (every source
  file in the inheritance chain), and `configuration.resolved.json`.
- `references/`: complete copies of the selected reference scans (DUT scans).
- `detector_eqe.csv`: the calibration snapshot (reference scans).

Sample files are written first. Metadata and the summary are then replaced
atomically after each point. This protects completed points from ordinary
interruptions, and mirroring to a second location protects against one
location failing.
